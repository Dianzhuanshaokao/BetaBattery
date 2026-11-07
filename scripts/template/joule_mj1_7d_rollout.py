"""Run a bounded cell-1 M-cycle block from a SHA-bound compact 7D state."""

from __future__ import annotations

import argparse
import cloudpickle
import json
import os
from pathlib import Path
import time
import traceback

import numpy as np

from degradation.joule_mj1_ageing_observation import load_cell_1_capacity_observations
from degradation.joule_mj1_dryout_observables import extract_joule_mj1_dryout_observables
from scripts.joule_mj1_7d_continue import (
    _cache_serialized_state_variables,
    _source_cycle_record,
)
from scripts.template.joule_mj1_7d_pilot import _candidate, _record, _save_solution, _sha256


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _publish_json(path: Path, data: dict) -> None:
    pending = path.with_name(f".{path.name}.pending")
    pending.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(pending, path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-run", type=Path, required=True)
    parser.add_argument("--start-cycle", type=int, required=True)
    parser.add_argument("--stop-cycle", type=int, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    source_dir = args.from_run.resolve()
    output_dir = args.output_dir.resolve()
    if not output_dir.is_dir():
        raise FileNotFoundError(f"output directory and README must exist: {output_dir}")
    summary_path = output_dir / "summary.json"
    trajectory_path = output_dir / "trajectories.npz"
    if summary_path.exists() or trajectory_path.exists():
        raise FileExistsError("bounded rollout output exists; use a distinct semantic directory")
    summary: dict = {
        "status": "failed",
        "cell_id": 1,
        "requested_start_cycle": args.start_cycle,
        "requested_stop_cycle": args.stop_cycle,
        "config_sha256": _sha256(args.config),
        "source_run": str(source_dir),
        "cycles": [],
        "external_dryout_update_applied": False,
        "rpt_diagnostic_run_inside_block": False,
        "parameter_truth_available": False,
        "verdict_emitted": False,
    }
    arrays: dict[str, np.ndarray] = {}
    try:
        source_path = source_dir / "summary.json"
        source = json.loads(source_path.read_text(encoding="utf-8"))
        record, state_info, previous_cycle = _source_cycle_record(
            source, allow_rejected=False
        )
        next_rpt = ((args.start_cycle - 1) // 100 + 1) * 100
        if (
            args.start_cycle != previous_cycle + 1
            or args.stop_cycle < args.start_cycle
            or args.stop_cycle > min(next_rpt, 500)
        ):
            raise ValueError("rollout must be contiguous and stop before the next RPT transition")
        if source["config_sha256"] != _sha256(args.config):
            raise ValueError("rollout config differs from the saved source state")
        if state_info.get("serialization") != "cloudpickle_trusted_local_pybamm_last_state":
            raise ValueError("bounded rollout requires a compact last-state checkpoint")
        state_path = source_dir / state_info["path"]
        if state_path.name != state_info["path"] or _sha256(state_path) != state_info["sha256"]:
            raise ValueError("source compact state path or SHA differs from summary")
        with state_path.open("rb") as handle:
            starting_solution = cloudpickle.load(handle)
        starting_provenance = record["continuation_state_provenance"]
        summary["source_summary_sha256"] = _sha256(source_path)
        summary["source_state_sha256"] = state_info["sha256"]
        summary["source_completed_cycle"] = previous_cycle
        summary["source_state_serialization"] = state_info["serialization"]
        summary["initial_state_handoff"] = _cache_serialized_state_variables(starting_solution)
        config = json.loads(args.config.read_text(encoding="utf-8"))
        candidate, forward, bundle = _candidate(config, None, None)
        measured = load_cell_1_capacity_observations()
        summary["input"] = {
            "draw_index": candidate.draw_index,
            "posterior_sha256": bundle["posterior_sha256"],
            "seven_d_log10": list(candidate.seven_d_log10_values),
            "measured_capacity_source_sha256": measured["source_sha256"]["cycling"],
        }
        for cycle_number in range(args.start_cycle, args.stop_cycle + 1):
            started = time.monotonic()
            result = forward.run_m_cycle(
                cycle_number=cycle_number,
                starting_solution=starting_solution,
                starting_state_provenance=starting_provenance,
            )
            entry = {
                "cycle_number": cycle_number,
                "solver_walltime_s": time.monotonic() - started,
                "forward": _record(result, f"m{cycle_number}", arrays),
            }
            summary["cycles"].append(entry)
            if result["status"] != "completed":
                summary["status"] = "solver_failed"
                _publish_json(summary_path, summary)
                break
            cycle_solution = result["continuation_solution"].cycles[-1]
            observation = extract_joule_mj1_dryout_observables(cycle_solution)
            entry["dryout_observables"] = observation
            steps = result["step_results"]
            capacity = sum(
                float(steps[index]["discharge_capacity_change_ah"])
                for index in (4, 5)
            )
            reference = float(measured["cycling_discharge_capacity_ah"][cycle_number - 1])
            entry["cycling_capacity_comparison"] = {
                "simulated_capacity_ah": capacity,
                "measured_capacity_ah": reference,
                "difference_ah": capacity - reference,
                "verdict_emitted": False,
            }
            entry["continuation_state"] = _save_solution(
                result["continuation_solution"], output_dir, f"m{cycle_number}",
                compact=True,
            )
            if not observation["physical_state_valid"]:
                summary["status"] = "physical_state_rejected"
                _publish_json(summary_path, summary)
                break
            starting_solution = result["continuation_solution"].last_state
            starting_provenance = result["continuation_state_provenance"]
            _cache_serialized_state_variables(starting_solution)
            summary["status"] = "in_progress"
            _publish_json(summary_path, summary)
        else:
            summary["status"] = "completed_bounded_rollout"
    except Exception as exc:
        summary["status"] = "failed"
        summary["exception"] = f"{type(exc).__name__}: {exc}"
        summary["traceback"] = traceback.format_exc()
    if arrays:
        pending = output_dir / ".trajectories.pending"
        with pending.open("wb") as handle:
            np.savez_compressed(handle, **arrays)
        os.replace(pending, trajectory_path)
        summary["trajectories_sha256"] = _sha256(trajectory_path)
    _publish_json(summary_path, summary)
    print(json.dumps({"status": summary["status"], "summary": str(summary_path)}))
    return 0 if summary["status"] == "completed_bounded_rollout" else 1


if __name__ == "__main__":
    raise SystemExit(main())
