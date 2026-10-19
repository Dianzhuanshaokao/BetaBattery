"""Continue one completed cell 1 7D pilot state into the next M cycle."""

from __future__ import annotations

import argparse
import cloudpickle
import json
import os
from pathlib import Path
import traceback
from types import SimpleNamespace

import numpy as np

from degradation.joule_mj1_ageing_observation import load_cell_1_capacity_observations
from degradation.joule_mj1_dryout_observables import extract_joule_mj1_dryout_observables
from degradation.joule_mj1_plating_projection import project_near_zero_plated_lithium
from scripts.joule_mj1_7d_pilot import _candidate, _record, _save_solution, _sha256


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _cache_serialized_state_variables(solution) -> dict:
    """Expose saved final states by name for PyBaMM's cross-process handoff.

    Cloudpickle restores the state vector and source model, but PyBaMM's lazy
    processed-variable lookup can fail because its discretisation keys no
    longer match after deserialisation. The solver reads these physical state
    arrays when mapping the saved Solution into a freshly built step model.
    """
    import pybamm

    source_model = solution.all_models[-1]
    state = np.asarray(solution.all_ys[-1][:, -1], dtype=np.float64)
    if state.ndim != 1 or not np.isfinite(state).all():
        raise ValueError("saved final state vector is not finite and one dimensional")
    named: dict[str, np.ndarray] = {}
    for variable, slices in source_model.y_slices.items():
        if not isinstance(variable, pybamm.Variable):
            continue
        if len(slices) != 1:
            raise ValueError(f"saved state {variable.name!r} has multiple slices")
        raw = state[slices[0]]
        scale = np.asarray(variable.scale.evaluate(), dtype=np.float64)
        reference = np.asarray(variable.reference.evaluate(), dtype=np.float64)
        physical = np.asarray(reference + scale * raw, dtype=np.float64).reshape(-1)
        if physical.size != raw.size or not np.isfinite(physical).all():
            raise ValueError(f"saved state {variable.name!r} has invalid physical values")
        previous = named.get(variable.name)
        if previous is not None and not np.array_equal(previous, physical):
            raise ValueError(f"saved state name {variable.name!r} maps to different values")
        named[variable.name] = physical
    if not named:
        raise ValueError("saved state contains no named PyBaMM state variables")
    final_solution = solution.last_state
    for name, values in named.items():
        final_solution._variables[name] = SimpleNamespace(data=values)
    return {
        "kind": "physical_state_vector_name_cache",
        "state_variable_count": len(named),
        "source_model_name": source_model.name,
        "scientific_state_modified": False,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-run", type=Path, required=True)
    parser.add_argument("--cycle", type=int, required=True)
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs/joule_mj1_7d_pilot.json")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--project-near-zero-plating", action="store_true")
    parser.add_argument("--maximum-undershoot-mol-m3", type=float)
    parser.add_argument("--maximum-added-lithium-mol", type=float)
    args = parser.parse_args()
    source_dir = args.from_run.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = output_dir / "summary.json"
    trajectories_path = output_dir / "trajectories.npz"
    if summary_path.exists() or trajectories_path.exists():
        raise FileExistsError("continuation output exists; use a distinct semantic directory")
    summary = {
        "status": "failed",
        "cell_id": 1,
        "requested_cycle": args.cycle,
        "from_run": str(source_dir),
        "config_sha256": _sha256(args.config),
        "parameter_truth_available": False,
        "verdict_emitted": False,
        "external_dryout_update_applied": False,
    }
    arrays: dict[str, np.ndarray] = {}
    try:
        source = json.loads((source_dir / "summary.json").read_text(encoding="utf-8"))
        allowed_status = (
            "physical_state_rejected" if args.project_near_zero_plating
            else "solver_feasibility_completed"
        )
        if source.get("status") != allowed_status:
            raise ValueError(f"source M101 status must be {allowed_status}")
        if source.get("m101", {}).get("status") != "completed":
            raise ValueError("source M101 did not complete all named events")
        if source.get("config_sha256") != _sha256(args.config):
            raise ValueError("continuation config differs from the solved M101 state contract")
        state_info = source["m101_state"]
        state_path = source_dir / state_info["path"]
        if _sha256(state_path) != state_info["sha256"]:
            raise ValueError("saved M101 state hash differs from its source summary")
        if state_info.get("serialization") != "cloudpickle_trusted_local_pybamm_solution":
            raise ValueError("saved state serialization contract differs from the registered pilot")
        with state_path.open("rb") as handle:
            starting_solution = cloudpickle.load(handle)
        if args.project_near_zero_plating:
            if args.maximum_undershoot_mol_m3 is None or args.maximum_added_lithium_mol is None:
                raise ValueError("explicit projection bounds are required")
            summary["numerical_projection"] = project_near_zero_plated_lithium(
                starting_solution,
                maximum_undershoot_mol_m3=args.maximum_undershoot_mol_m3,
                maximum_added_lithium_mol=args.maximum_added_lithium_mol,
            )
            summary["projected_source_state"] = _save_solution(
                starting_solution, output_dir, "projected_m101"
            )
        source_provenance = source["m101"]["continuation_state_provenance"]
        if source_provenance.get("completed_cycle") + 1 != args.cycle:
            raise ValueError("requested M cycle does not immediately follow saved state")
        config = json.loads(args.config.read_text(encoding="utf-8"))
        candidate, forward, bundle = _candidate(config, None, None)
        summary["input"] = {
            "draw_index": candidate.draw_index,
            "posterior_sha256": bundle["posterior_sha256"],
            "source_summary_sha256": _sha256(source_dir / "summary.json"),
            "source_state_sha256": state_info["sha256"],
            "seven_d_log10": list(candidate.seven_d_log10_values),
            "source_state_was_projected": args.project_near_zero_plating,
        }
        summary["state_handoff"] = _cache_serialized_state_variables(starting_solution)
        result = forward.run_m_cycle(
            cycle_number=args.cycle,
            starting_solution=starting_solution,
            starting_state_provenance=source_provenance,
        )
        summary["cycle"] = _record(result, f"m{args.cycle}", arrays)
        if result["status"] == "completed":
            summary["continuation_state"] = _save_solution(
                result["continuation_solution"], output_dir, f"m{args.cycle}"
            )
            observables = extract_joule_mj1_dryout_observables(
                result["continuation_solution"].cycles[-1]
            )
            summary["dryout_observables"] = observables
            measured = load_cell_1_capacity_observations()
            index = args.cycle - 1
            steps = result["step_results"]
            simulated_capacity = sum(
                float(steps[position]["discharge_capacity_change_ah"]) for position in (4, 5)
            )
            summary["cycling_capacity_comparison"] = {
                "cycle": args.cycle,
                "simulated_capacity_ah": simulated_capacity,
                "measured_capacity_ah": float(measured["cycling_discharge_capacity_ah"][index]),
                "difference_ah": simulated_capacity - float(measured["cycling_discharge_capacity_ah"][index]),
                "source_sha256": measured["source_sha256"]["cycling"],
                "verdict_emitted": False,
            }
            summary["status"] = (
                "one_m_cycle_continued"
                if observables["physical_state_valid"]
                else "physical_state_rejected"
            )
    except Exception as exc:
        summary["exception"] = f"{type(exc).__name__}: {exc}"
        summary["traceback"] = traceback.format_exc()
    if arrays:
        temporary_npz = output_dir / ".trajectories.pending"
        with temporary_npz.open("wb") as handle:
            np.savez_compressed(handle, **arrays)
        os.replace(temporary_npz, trajectories_path)
        summary["trajectories_sha256"] = _sha256(trajectories_path)
    temporary_summary = output_dir / ".summary.pending"
    temporary_summary.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary_summary, summary_path)
    print(json.dumps({"status": summary["status"], "summary": str(summary_path)}))
    return 0 if summary["status"] == "one_m_cycle_continued" else 1


if __name__ == "__main__":
    raise SystemExit(main())
