"""Feed an audited RPT100 liquid fraction into one MJ1 7D M cycle."""

from __future__ import annotations

import argparse
import cloudpickle
from dataclasses import asdict
import json
import os
from pathlib import Path
import traceback

import numpy as np

from degradation.joule_mj1_ageing_observation import load_cell_1_capacity_observations
from degradation.joule_mj1_dryout_bridge import (
    DryoutBoundary,
    advance_dryout_boundary,
)
from degradation.joule_mj1_dryout_observables import extract_joule_mj1_dryout_observables
from scripts.joule_mj1_7d_continue import _cache_serialized_state_variables
from scripts.template.joule_mj1_7d_pilot import _candidate, _record, _save_solution, _sha256


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _inside_project(relative: str) -> Path:
    path = (PROJECT_ROOT / relative).resolve()
    if not path.is_relative_to(PROJECT_ROOT):
        raise ValueError("dry-out pilot source paths must stay inside the project")
    return path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    output_dir = args.output_dir.resolve()
    if not output_dir.is_dir():
        raise FileNotFoundError(f"output directory and README must exist: {output_dir}")
    summary_path = output_dir / "summary.json"
    trajectory_path = output_dir / "trajectories.npz"
    if summary_path.exists() or trajectory_path.exists():
        raise FileExistsError("dry-out pilot output exists; use another semantic directory")
    summary: dict = {
        "status": "failed",
        "purpose": "cell_1_rpt100_to_m101_transport_wetting_feedback_feasibility",
        "parameter_truth_available": False,
        "verdict_emitted": False,
        "full_five_mechanism_equivalence_claimed": False,
        "reaction_effective_area_feedback_applied": False,
        "ec_direct_kinetics_feedback_applied": False,
    }
    arrays: dict[str, np.ndarray] = {}
    try:
        contract = json.loads(args.config.read_text(encoding="utf-8"))
        if (
            contract.get("purpose") != summary["purpose"]
            or type(contract.get("reaction_effective_area_feedback_applied")) is not bool
            or contract.get("ec_direct_kinetics_feedback_applied") is not False
            or contract.get("posterior_or_identifiability_verdict_enabled") is not False
        ):
            raise ValueError("dry-out transport pilot identity or scientific scope differs")
        area_feedback = contract["reaction_effective_area_feedback_applied"]
        summary["reaction_effective_area_feedback_applied"] = area_feedback
        base_path = _inside_project(contract["base_pilot_config"])
        source_dir = _inside_project(contract["source_rpt100_run"])
        if _sha256(base_path) != contract["base_pilot_config_sha256"]:
            raise ValueError("base 11D/7D candidate config SHA differs")
        base = json.loads(base_path.read_text(encoding="utf-8"))
        source_path = source_dir / "summary.json"
        if _sha256(source_path) != contract["source_rpt100_summary_sha256"]:
            raise ValueError("source RPT100 summary SHA differs")
        source = json.loads(source_path.read_text(encoding="utf-8"))
        if (
            source["config_sha256"] != _sha256(base_path)
            or source["rpt100"]["status"] != "completed"
            or source["rpt100"]["completed_event_count"] != 2
            or source["rpt100_dryout_observables"]["physical_state_valid"] is not True
        ):
            raise ValueError("source RPT100 solve or physical gate is incomplete")
        state_info = source["rpt100_state"]
        state_path = source_dir / state_info["path"]
        if state_path.name != state_info["path"] or _sha256(state_path) != state_info["sha256"]:
            raise ValueError("source RPT100 state path or SHA differs")
        if state_info.get("serialization") != "cloudpickle_trusted_local_pybamm_solution":
            raise ValueError("source RPT100 state serialization is not registered")
        with state_path.open("rb") as handle:
            source_state = cloudpickle.load(handle)
        summary["state_handoff"] = _cache_serialized_state_variables(source_state)
        summary["input"] = {
            "contract_sha256": _sha256(args.config),
            "base_config_sha256": _sha256(base_path),
            "source_summary_sha256": _sha256(source_path),
            "source_rpt100_state_sha256": state_info["sha256"],
            "seven_d_log10": base["seven_d_log10"],
            "draw_index": base["draw_index"],
            "ec_partial_molar_volume_m3_mol": contract["ec_partial_molar_volume_m3_mol"],
            "amount_tolerance_mol": contract["amount_tolerance_mol"],
            "volume_tolerance_m3": contract["volume_tolerance_m3"],
            "initial_state_and_reservoir_are_transfer_hypotheses": True,
        }
        boundary = DryoutBoundary.from_seed(base["reservoir_state"]["values"])
        sei_volume = 10 ** float(base["seven_d_log10"][1])
        metal_volume = float(source_state.all_models[-1].symbol_processor.parameter_values[
            "Lithium metal partial molar volume [m3.mol-1]"
        ])
        summary["input"]["lithium_metal_partial_molar_volume_m3_mol"] = metal_volume
        rpt_batch, rpt_update = advance_dryout_boundary(
            boundary,
            source["rpt100_dryout_observables"],
            sei_partial_molar_volume_m3_mol=sei_volume,
            lithium_metal_partial_molar_volume_m3_mol=metal_volume,
            ec_partial_molar_volume_m3_mol=float(contract["ec_partial_molar_volume_m3_mol"]),
            amount_tolerance_mol=float(contract["amount_tolerance_mol"]),
            volume_tolerance_m3=float(contract["volume_tolerance_m3"]),
        )
        summary["rpt100_external_dryout"] = {
            "input": asdict(rpt_batch),
            "update": asdict(rpt_update),
        }
        if not rpt_update.accepted:
            summary["status"] = "rpt100_external_dryout_rejected"
        else:
            boundary = DryoutBoundary.from_accepted(rpt_update.require_state())
            candidate, forward, bundle = _candidate(
                base, None, None,
                electrolyte_wetting_fraction=boundary.effective_wetted_fraction,
                electrolyte_reaction_area_feedback=area_feedback,
            )
            summary["input"]["posterior_sha256"] = bundle["posterior_sha256"]
            summary["input"]["candidate_parameter_keys_complete"] = (
                candidate.parameter_keys_complete_for_audited_dfn
            )
            result = forward.run_m_cycle(
                cycle_number=101,
                starting_solution=source_state,
                starting_state_provenance=(
                    source["rpt100"]["continuation_state_provenance"]
                ),
            )
            summary["m101"] = _record(result, "m101", arrays)
            if result["status"] != "completed":
                summary["status"] = "m101_solver_failed"
            else:
                observation = extract_joule_mj1_dryout_observables(
                    result["continuation_solution"].cycles[-1]
                )
                summary["m101_dryout_observables"] = observation
                if observation["liquid_filled_pore_volume_m3"] is None:
                    raise ValueError("wetted DFN did not expose separate liquid pore volume")
                start_liquid = observation["liquid_filled_pore_volume_m3"][0]
                start_residual = start_liquid - boundary.jelly_roll_liquid_volume_m3
                summary["m101_liquid_volume_start_alignment_residual_m3"] = start_residual
                if abs(start_residual) > float(contract["volume_tolerance_m3"]):
                    raise ValueError("wetting input did not map the accepted RPT liquid volume")
                summary["m101_state"] = _save_solution(
                    result["continuation_solution"], output_dir, "m101", compact=True
                )
                measured = load_cell_1_capacity_observations()
                steps = result["step_results"]
                simulated_capacity = sum(
                    float(steps[index]["discharge_capacity_change_ah"])
                    for index in (4, 5)
                )
                reference = float(measured["cycling_discharge_capacity_ah"][100])
                summary["m101_capacity_comparison"] = {
                    "simulated_capacity_ah": simulated_capacity,
                    "measured_capacity_ah": reference,
                    "difference_ah": simulated_capacity - reference,
                    "source_sha256": measured["source_sha256"]["cycling"],
                    "verdict_emitted": False,
                }
                if not observation["physical_state_valid"]:
                    summary["status"] = "m101_physical_state_rejected"
                else:
                    m_batch, m_update = advance_dryout_boundary(
                        boundary,
                        observation,
                        sei_partial_molar_volume_m3_mol=sei_volume,
                        lithium_metal_partial_molar_volume_m3_mol=float(
                            candidate.parameter_values["Lithium metal partial molar volume [m3.mol-1]"]
                        ),
                        ec_partial_molar_volume_m3_mol=float(contract["ec_partial_molar_volume_m3_mol"]),
                        amount_tolerance_mol=float(contract["amount_tolerance_mol"]),
                        volume_tolerance_m3=float(contract["volume_tolerance_m3"]),
                    )
                    summary["m101_external_dryout"] = {
                        "input": asdict(m_batch),
                        "update": asdict(m_update),
                    }
                    summary["status"] = (
                        "transport_feedback_m101_completed"
                        if m_update.accepted else "m101_external_dryout_rejected"
                    )
    except Exception as exc:
        summary["status"] = "failed"
        summary["exception"] = f"{type(exc).__name__}: {exc}"
        summary["traceback"] = traceback.format_exc()
    if arrays:
        pending_npz = output_dir / ".trajectories.pending"
        with pending_npz.open("wb") as handle:
            np.savez_compressed(handle, **arrays)
        os.replace(pending_npz, trajectory_path)
        summary["trajectories_sha256"] = _sha256(trajectory_path)
    pending_json = output_dir / ".summary.pending"
    pending_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(pending_json, summary_path)
    print(json.dumps({"status": summary["status"], "summary": str(summary_path)}))
    return 0 if summary["status"] == "transport_feedback_m101_completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
