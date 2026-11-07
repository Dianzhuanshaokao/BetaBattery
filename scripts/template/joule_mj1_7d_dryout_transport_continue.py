"""Continue one MJ1 M cycle from an accepted Li/EC wetting sidecar."""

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
from degradation.joule_mj1_dryout import JouleMj1DryoutState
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
        raise ValueError("dry-out continuation config path must stay inside the project")
    return path


def _source_record(source: dict) -> tuple[dict, dict, dict, int]:
    if source.get("status") == "transport_feedback_m101_completed":
        record = source["m101"]
        state_info = source["m101_state"]
        external = source["m101_external_dryout"]
        physical = source["m101_dryout_observables"]
    elif source.get("status") == "transport_feedback_cycle_completed":
        record = source["cycle"]
        state_info = source["continuation_state"]
        external = source["external_dryout"]
        physical = source["dryout_observables"]
    else:
        raise ValueError("source is not an accepted transport-wetting feedback cycle")
    cycle = record.get("cycle_number")
    if (
        not isinstance(cycle, int)
        or not 101 <= cycle < 200
        or record.get("status") != "completed"
        or record.get("completed_event_count") != 6
        or record.get("all_named_events_completed") is not True
        or physical.get("physical_state_valid") is not True
        or external["update"].get("accepted") is not True
        or external["update"].get("state") is None
    ):
        raise ValueError("source M cycle, physical state, or sidecar gate is incomplete")
    provenance = record.get("continuation_state_provenance")
    if not isinstance(provenance, dict) or provenance.get("completed_cycle") != cycle:
        raise ValueError("source M state provenance differs from completed cycle")
    return record, state_info, external["update"]["state"], cycle


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-run", type=Path, required=True)
    parser.add_argument("--cycle", type=int, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    output_dir = args.output_dir.resolve()
    if not output_dir.is_dir():
        raise FileNotFoundError(f"output directory and README must exist: {output_dir}")
    summary_path = output_dir / "summary.json"
    trajectory_path = output_dir / "trajectories.npz"
    if summary_path.exists() or trajectory_path.exists():
        raise FileExistsError("dry-out continuation output exists; use another semantic directory")
    summary: dict = {
        "status": "failed",
        "cell_id": 1,
        "requested_cycle": args.cycle,
        "parameter_truth_available": False,
        "verdict_emitted": False,
        "full_five_mechanism_equivalence_claimed": False,
        "transport_wetting_feedback_applied": True,
        "external_dryout_ledger_updated_at_cycle_boundary": True,
        "reaction_effective_area_feedback_applied": False,
        "ec_direct_kinetics_feedback_applied": False,
    }
    arrays: dict[str, np.ndarray] = {}
    try:
        contract = json.loads(args.config.read_text(encoding="utf-8"))
        if (
            contract.get("purpose") != "cell_1_rpt100_to_m101_transport_wetting_feedback_feasibility"
            or type(contract.get("reaction_effective_area_feedback_applied")) is not bool
            or contract.get("ec_direct_kinetics_feedback_applied") is not False
            or contract.get("posterior_or_identifiability_verdict_enabled") is not False
        ):
            raise ValueError("dry-out continuation contract identity differs")
        area_feedback = contract["reaction_effective_area_feedback_applied"]
        summary["reaction_effective_area_feedback_applied"] = area_feedback
        scope = contract.get("execution_scope")
        if scope is not None and not (
            scope.get("first_cycle") == 101
            and scope.get("last_cycle") == 102
            and scope.get("fixed_m_cycle_attempts") == 2
            and scope.get("replace_failed_attempts") is False
            and args.cycle == 102
        ):
            raise ValueError("requested continuation exceeds the fixed two-cycle pilot scope")
        base_path = _inside_project(contract["base_pilot_config"])
        if _sha256(base_path) != contract["base_pilot_config_sha256"]:
            raise ValueError("base 11D/7D parameter contract SHA differs")
        base = json.loads(base_path.read_text(encoding="utf-8"))
        source_dir = args.from_run.resolve()
        source_path = source_dir / "summary.json"
        source = json.loads(source_path.read_text(encoding="utf-8"))
        record, state_info, external_state, previous_cycle = _source_record(source)
        if args.cycle != previous_cycle + 1 or args.cycle > 200:
            raise ValueError("requested M cycle must follow accepted source within this RPT block")
        if source["input"]["contract_sha256"] != _sha256(args.config):
            raise ValueError("source sidecar used a different dry-out contract")
        if source.get("reaction_effective_area_feedback_applied") is not area_feedback:
            raise ValueError("source sidecar used a different reaction-area model")
        state_path = source_dir / state_info["path"]
        if state_path.name != state_info["path"] or _sha256(state_path) != state_info["sha256"]:
            raise ValueError("source compact state path or SHA differs")
        if state_info.get("serialization") != "cloudpickle_trusted_local_pybamm_last_state":
            raise ValueError("source must be a compact PyBaMM last-state checkpoint")
        with state_path.open("rb") as handle:
            starting_solution = cloudpickle.load(handle)
        summary["state_handoff"] = _cache_serialized_state_variables(starting_solution)
        boundary = DryoutBoundary.from_accepted(JouleMj1DryoutState(**external_state))
        candidate, forward, bundle = _candidate(
            base, None, None,
            electrolyte_wetting_fraction=boundary.effective_wetted_fraction,
            electrolyte_reaction_area_feedback=area_feedback,
        )
        summary["input"] = {
            "contract_sha256": _sha256(args.config),
            "base_config_sha256": _sha256(base_path),
            "source_summary_sha256": _sha256(source_path),
            "source_state_sha256": state_info["sha256"],
            "source_completed_cycle": previous_cycle,
            "posterior_sha256": bundle["posterior_sha256"],
            "draw_index": candidate.draw_index,
            "seven_d_log10": base["seven_d_log10"],
            "wetting_fraction_applied_to_this_cycle": boundary.effective_wetted_fraction,
            "jelly_roll_lithium_mol_before_cycle": boundary.jelly_roll_lithium_mol,
            "jelly_roll_ec_mol_before_cycle": boundary.jelly_roll_ec_mol,
        }
        result = forward.run_m_cycle(
            cycle_number=args.cycle,
            starting_solution=starting_solution,
            starting_state_provenance=record["continuation_state_provenance"],
        )
        summary["cycle"] = _record(result, f"m{args.cycle}", arrays)
        if result["status"] != "completed":
            summary["status"] = "solver_failed"
        else:
            observation = extract_joule_mj1_dryout_observables(
                result["continuation_solution"].cycles[-1]
            )
            summary["dryout_observables"] = observation
            filled = observation["liquid_filled_pore_volume_m3"]
            if filled is None:
                raise ValueError("wetted DFN omitted liquid pore volume")
            volume_residual = filled[0] - boundary.jelly_roll_liquid_volume_m3
            summary["liquid_volume_start_alignment_residual_m3"] = volume_residual
            if abs(volume_residual) > float(contract["volume_tolerance_m3"]):
                raise ValueError("source sidecar liquid volume was not mapped into DFN")
            summary["continuation_state"] = _save_solution(
                result["continuation_solution"], output_dir, f"m{args.cycle}",
                compact=True,
            )
            measured = load_cell_1_capacity_observations()
            steps = result["step_results"]
            simulated_capacity = sum(
                float(steps[index]["discharge_capacity_change_ah"])
                for index in (4, 5)
            )
            reference = float(measured["cycling_discharge_capacity_ah"][args.cycle - 1])
            summary["capacity_comparison"] = {
                "simulated_capacity_ah": simulated_capacity,
                "measured_capacity_ah": reference,
                "difference_ah": simulated_capacity - reference,
                "source_sha256": measured["source_sha256"]["cycling"],
                "verdict_emitted": False,
            }
            if not observation["physical_state_valid"]:
                summary["status"] = "physical_state_rejected"
            else:
                sei_volume = 10 ** float(base["seven_d_log10"][1])
                batch, update = advance_dryout_boundary(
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
                summary["external_dryout"] = {
                    "input": asdict(batch),
                    "update": asdict(update),
                }
                summary["status"] = (
                    "transport_feedback_cycle_completed"
                    if update.accepted else "external_dryout_rejected"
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
    return 0 if summary["status"] == "transport_feedback_cycle_completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
