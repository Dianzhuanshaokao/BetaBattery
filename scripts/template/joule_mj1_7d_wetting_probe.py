"""Compare one MJ1 M cycle under base and transport-only wetting models."""

from __future__ import annotations

import argparse
import cloudpickle
import json
import os
from pathlib import Path
import traceback

import numpy as np

from degradation.joule_mj1_ageing_observation import load_cell_1_capacity_observations
from degradation.joule_mj1_dryout_observables import extract_joule_mj1_dryout_observables
from scripts.joule_mj1_7d_continue import (
    _cache_serialized_state_variables,
    _source_cycle_record,
)
from scripts.template.joule_mj1_7d_pilot import _candidate, _record, _sha256


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-run", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--rpt100-dryout-audit", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--include-reaction-area", action="store_true")
    args = parser.parse_args()
    output_dir = args.output_dir.resolve()
    if not output_dir.is_dir():
        raise FileNotFoundError(f"output directory and README must exist: {output_dir}")
    summary_path = output_dir / "summary.json"
    trajectories_path = output_dir / "trajectories.npz"
    if summary_path.exists() or trajectories_path.exists():
        raise FileExistsError("wetting probe output exists; use another semantic directory")
    summary: dict = {
        "status": "failed",
        "purpose": "single_cycle_transport_wetting_model_form_probe",
        "parameter_truth_available": False,
        "verdict_emitted": False,
        "external_dryout_ledger_propagated_through_m_cycles": False,
        "reaction_area_case_included": args.include_reaction_area,
        "ec_kinetics_feedback_applied": False,
        "cases": {},
    }
    arrays: dict[str, np.ndarray] = {}
    try:
        source_dir = args.from_run.resolve()
        source_path = source_dir / "summary.json"
        source = json.loads(source_path.read_text(encoding="utf-8"))
        record, state_info, previous_cycle = _source_cycle_record(
            source, allow_rejected=False
        )
        if previous_cycle != 111 or source["config_sha256"] != _sha256(args.config):
            raise ValueError("wetting probe requires the registered M111 state and config")
        if state_info.get("serialization") != "cloudpickle_trusted_local_pybamm_last_state":
            raise ValueError("wetting probe requires a compact source state")
        state_path = source_dir / state_info["path"]
        if state_path.name != state_info["path"] or _sha256(state_path) != state_info["sha256"]:
            raise ValueError("M111 source state path or SHA differs from summary")
        source_bytes = state_path.read_bytes()
        audit_path = args.rpt100_dryout_audit.resolve()
        audit = json.loads(audit_path.read_text(encoding="utf-8"))
        rpt100 = audit["phases"]["rpt100"]
        if not rpt100["accepted"] or rpt100["post_mixing_state"] is None:
            raise ValueError("RPT100 source wetting value did not pass its accounting audit")
        wetting = float(rpt100["post_mixing_state"]["effective_wetted_fraction"])
        if not 0 < wetting < 1:
            raise ValueError("the audit must provide a nontrivial wetting fraction")
        config = json.loads(args.config.read_text(encoding="utf-8"))
        measured = load_cell_1_capacity_observations()
        summary["input"] = {
            "source_completed_cycle": previous_cycle,
            "source_summary_sha256": _sha256(source_path),
            "source_state_sha256": state_info["sha256"],
            "config_sha256": _sha256(args.config),
            "rpt100_dryout_audit_sha256": _sha256(audit_path),
            "rpt100_audited_wetting_fraction": wetting,
            "wetting_is_current_m111_state": False,
            "wetting_source_interpretation": (
                "RPT100 accepted ledger output, deliberately not propagated through "
                "M101-M111; model-form response probe only"
            ),
            "target_cycle": 112,
            "measured_capacity_source_sha256": measured["source_sha256"]["cycling"],
        }
        cases = [
            ("base", None, False),
            ("wetted_full", 1.0, False),
            ("wetted_rpt100_fraction", wetting, False),
        ]
        if args.include_reaction_area:
            cases.append(("wetted_reaction_area_rpt100_fraction", wetting, True))
        for case_name, fraction, area_feedback in cases:
            state = cloudpickle.loads(source_bytes)
            handoff = _cache_serialized_state_variables(state)
            candidate, forward, bundle = _candidate(
                config, None, None,
                electrolyte_wetting_fraction=fraction,
                electrolyte_reaction_area_feedback=area_feedback,
            )
            result = forward.run_m_cycle(
                cycle_number=112,
                starting_solution=state,
                starting_state_provenance=record["continuation_state_provenance"],
            )
            entry = {
                "transport_wetting_fraction": fraction,
                "reaction_area_wetting_feedback": area_feedback,
                "state_handoff": handoff,
                "posterior_sha256": bundle["posterior_sha256"],
                "draw_index": candidate.draw_index,
                "forward": _record(result, case_name, arrays),
            }
            summary["cases"][case_name] = entry
            if result["status"] != "completed":
                summary["status"] = "solver_failed"
                break
            observation = extract_joule_mj1_dryout_observables(
                result["continuation_solution"].cycles[-1]
            )
            entry["dryout_observables"] = observation
            steps = result["step_results"]
            capacity = sum(
                float(steps[index]["discharge_capacity_change_ah"])
                for index in (4, 5)
            )
            measured_capacity = float(measured["cycling_discharge_capacity_ah"][111])
            entry["cycling_capacity_comparison"] = {
                "simulated_capacity_ah": capacity,
                "measured_capacity_ah": measured_capacity,
                "difference_ah": capacity - measured_capacity,
                "verdict_emitted": False,
            }
            if not observation["physical_state_valid"]:
                summary["status"] = "physical_state_rejected"
                break
        else:
            base = summary["cases"]["base"]["cycling_capacity_comparison"]["simulated_capacity_ah"]
            summary["capacity_response_vs_base_ah"] = {
                key: value["cycling_capacity_comparison"]["simulated_capacity_ah"] - base
                for key, value in summary["cases"].items()
            }
            summary["status"] = "transport_wetting_probe_completed"
    except Exception as exc:
        summary["status"] = "failed"
        summary["exception"] = f"{type(exc).__name__}: {exc}"
        summary["traceback"] = traceback.format_exc()
    if arrays:
        pending_npz = output_dir / ".trajectories.pending"
        with pending_npz.open("wb") as handle:
            np.savez_compressed(handle, **arrays)
        os.replace(pending_npz, trajectories_path)
        summary["trajectories_sha256"] = _sha256(trajectories_path)
    pending_json = output_dir / ".summary.pending"
    pending_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(pending_json, summary_path)
    print(json.dumps({"status": summary["status"], "summary": str(summary_path)}))
    return 0 if summary["status"] == "transport_wetting_probe_completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
