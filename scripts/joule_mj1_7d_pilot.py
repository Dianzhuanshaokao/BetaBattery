"""Run the explicit cell 1 RPT100-to-M101 7D solver feasibility candidate."""

from __future__ import annotations

import argparse
import cloudpickle
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import time
import traceback

import numpy as np

from degradation.joule_mj1_11d_input import load_cell_1_100_cycle_11d_input
from degradation.joule_mj1_7d_fixed_parameters import (
    PyBaMMFunctionHypothesis,
    RPT100MechanisticInitialState,
    RPT100ReservoirState,
    build_joule_mj1_7d_fixed_parameter_candidate,
    select_cell_1_100_cycle_11d_draw,
)
from degradation.joule_mj1_7d_forward import (
    JouleMj1SevenDForward,
    PARAMETER_VALUES_STATE_KIND,
    RPT100_EFFECTIVE_FULL_CHARGE_EVENT,
    RPT100_EFFECTIVE_STATE_SEMANTICS,
)
from degradation.joule_mj1_dryout_observables import extract_joule_mj1_dryout_observables


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _parameter_candidate(
    config: dict,
    data_root: Path | None,
    results_root: Path | None,
):
    from pybamm.input.parameters.lithium_ion.OKane2022 import graphite_volume_change_Ai2020

    if (
        config.get("purpose") != "single_candidate_rpt100_to_m101_solver_feasibility_only"
        or config.get("cell_id") != 1
        or config.get("rpt_cycle") != 100
        or config.get("stages") != ["rpt100_discharge_conditioning", "m101_cycle"]
        or config.get("truth_available") is not False
        or config.get("scientific_verdict_enabled") is not False
    ):
        raise ValueError("pilot config identity or scientific scope differs from the registered candidate")
    if config.get("negative_volume_change_function") != (
        "PyBaMM26.4.3_OKane2022_graphite_volume_change_Ai2020_transfer_hypothesis"
    ):
        raise ValueError("negative volume-change transfer hypothesis is not registered")
    bundle = load_cell_1_100_cycle_11d_input(data_root=data_root, results_root=results_root)
    draw = select_cell_1_100_cycle_11d_draw(bundle, config["draw_index"])
    source_state = config["mechanistic_state"]
    source_reservoir = config["reservoir_state"]
    state = RPT100MechanisticInitialState(
        **source_state["values"],
        source_status=source_state["source_status"],
        field_provenance=source_state["field_provenance"],
    )
    reservoir = RPT100ReservoirState(
        **source_reservoir["values"],
        source_status=source_reservoir["source_status"],
        field_provenance=source_reservoir["field_provenance"],
    )
    function = PyBaMMFunctionHypothesis(
        function=graphite_volume_change_Ai2020,
        source_reference="PyBaMM 26.4.3 OKane2022 graphite_volume_change_Ai2020",
        status="source_transfer_hypothesis",
        rationale="Single-candidate numerical feasibility surrogate; not verified for MJ1 SiOx composite",
    )
    candidate = build_joule_mj1_7d_fixed_parameter_candidate(
        eleven_d_draw=draw,
        mechanistic_state=state,
        reservoir_state=reservoir,
        seven_d_log10_values=config["seven_d_log10"],
        seven_d_role=config["seven_d_role"],
        plating_state_scale_mol_m3=config.get("plating_state_scale_mol_m3", 1000.0),
        function_overrides={"Negative electrode volume change": function},
    )
    return candidate, bundle


def _candidate(
    config: dict,
    data_root: Path | None,
    results_root: Path | None,
    *,
    electrolyte_wetting_fraction: float | None = None,
    electrolyte_reaction_area_feedback: bool = False,
):
    import pybamm

    candidate, bundle = _parameter_candidate(config, data_root, results_root)
    if not candidate.parameter_keys_complete_for_audited_dfn:
        raise ValueError(f"DFN parameter keys remain missing: {candidate.missing_model_keys}")
    solver_config = config["solver"]
    if solver_config.get("kind") != "CasadiSolver" or solver_config.get("mode") != "safe":
        raise ValueError("pilot requires the registered Casadi safe solver")
    solver = pybamm.CasadiSolver(
        mode="safe", rtol=float(solver_config["rtol"]), atol=float(solver_config["atol"])
    )
    forward = JouleMj1SevenDForward(
        full_parameter_values=candidate.parameter_values,
        log10_7d_parameters=config["seven_d_log10"],
        solver=solver,
        max_step_duration=solver_config["max_step_duration"],
        var_pts=solver_config["var_pts"],
        electrolyte_wetting_fraction=electrolyte_wetting_fraction,
        electrolyte_reaction_area_feedback=electrolyte_reaction_area_feedback,
    )
    return candidate, forward, bundle


_SERIES = (
    "time_s",
    "terminal_voltage_v",
    "current_a",
    "discharge_capacity_ah",
    "throughput_capacity_ah",
)


def _record(result: dict, name: str, arrays: dict[str, np.ndarray]) -> dict:
    record = {key: value for key, value in result.items() if key not in ("final_state", "continuation_solution")}
    compact_steps = []
    for index, step in enumerate(record["step_results"]):
        compact = dict(step)
        for series in _SERIES:
            values = compact.pop(series, None)
            if values:
                arrays[f"{name}_step_{index}_{series}"] = np.asarray(values, dtype=np.float64)
        compact_steps.append(compact)
    record["step_results"] = compact_steps
    return record


def _save_solution(solution, output_dir: Path, name: str, *, compact: bool = False) -> dict:
    """Persist a trusted solved state, including MJ1 local parameter functions."""
    path = output_dir / f"{name}_state.pkl"
    if path.exists():
        raise FileExistsError(f"continuation state already exists: {path}")
    temporary = output_dir / f".{name}_state.pending"
    with temporary.open("wb") as handle:
        cloudpickle.dump(solution.last_state if compact else solution, handle)
    os.replace(temporary, path)
    return {
        "path": path.name,
        "sha256": _sha256(path),
        "bytes": path.stat().st_size,
        "serialization": (
            "cloudpickle_trusted_local_pybamm_last_state"
            if compact else "cloudpickle_trusted_local_pybamm_solution"
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs/joule_mj1_7d_pilot.json")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--results-root", type=Path)
    args = parser.parse_args()
    output_dir = args.output_dir.resolve()
    summary_path = output_dir / "summary.json"
    trajectories_path = output_dir / "trajectories.npz"
    if summary_path.exists() or trajectories_path.exists():
        raise FileExistsError("pilot output already exists; use a new stable semantic directory")
    output_dir.mkdir(parents=True, exist_ok=True)
    config = json.loads(args.config.read_text(encoding="utf-8"))
    summary: dict = {
        "status": "failed",
        "purpose": config.get("purpose"),
        "config_sha256": _sha256(args.config),
        "parameter_truth_available": False,
        "verdict_emitted": False,
        "full_five_mechanism_equivalence_claimed": False,
        "external_dryout_update_applied": False,
        "timings_s": {},
    }
    arrays: dict[str, np.ndarray] = {}
    try:
        started = time.monotonic()
        candidate, forward, bundle = _candidate(config, args.data_root, args.results_root)
        summary["timings_s"]["input_and_model_construction"] = time.monotonic() - started
        summary["input"] = {
            "draw_index": candidate.draw_index,
            "posterior_sha256": bundle["posterior_sha256"],
            "observation_sha256": bundle["observation_sha256"],
            "seven_d_log10": list(candidate.seven_d_log10_values),
            "seven_d_role": candidate.seven_d_role,
            "pybamm_version": candidate.pybamm_version,
            "rpt100_state": candidate.rpt100_conditioning_state,
            "reservoir_state": asdict(candidate.reservoir_state),
            "parameter_keys_complete": candidate.parameter_keys_complete_for_audited_dfn,
            "transfer_warnings": list(candidate.warnings),
        }
        started = time.monotonic()
        rpt = forward.run_rpt_discharge_conditioning(
            rpt_cycle=100,
            starting_state_provenance={
                "cell_id": 1,
                "rpt_cycle": 100,
                "completed_event": RPT100_EFFECTIVE_FULL_CHARGE_EVENT,
                "state_kind": PARAMETER_VALUES_STATE_KIND,
                "state_semantics": RPT100_EFFECTIVE_STATE_SEMANTICS,
                "complete_7d_initial_conditions": True,
                "source": f"{args.config} explicit sensitivity state",
            },
        )
        summary["timings_s"]["rpt100_discharge"] = time.monotonic() - started
        summary["rpt100"] = _record(rpt, "rpt100", arrays)
        if rpt["status"] == "completed":
            summary["rpt100_state"] = _save_solution(
                rpt["continuation_solution"], output_dir, "rpt100"
            )
            rpt_observables = extract_joule_mj1_dryout_observables(
                rpt["continuation_solution"].cycles[-1]
            )
            summary["rpt100_dryout_observables"] = rpt_observables
            if not rpt_observables["physical_state_valid"]:
                summary["status"] = "physical_state_rejected"
                summary["m101"] = {"status": "not_run_rpt100_physical_state_rejected"}
            else:
                started = time.monotonic()
                m_cycle = forward.run_m_cycle(
                    cycle_number=101,
                    starting_solution=rpt["continuation_solution"],
                    starting_state_provenance=rpt["continuation_state_provenance"],
                )
                summary["timings_s"]["m101_cycle"] = time.monotonic() - started
                summary["m101"] = _record(m_cycle, "m101", arrays)
                if m_cycle["status"] == "completed":
                    summary["m101_state"] = _save_solution(
                        m_cycle["continuation_solution"], output_dir, "m101"
                    )
                    m_observables = extract_joule_mj1_dryout_observables(
                        m_cycle["continuation_solution"].cycles[-1]
                    )
                    summary["m101_dryout_observables"] = m_observables
                    summary["status"] = (
                        "solver_feasibility_completed"
                        if m_observables["physical_state_valid"]
                        else "physical_state_rejected"
                    )
        else:
            summary["m101"] = {"status": "not_run_rpt100_failed"}
    except Exception as exc:
        summary["exception"] = f"{type(exc).__name__}: {exc}"
        summary["traceback"] = traceback.format_exc()
    if arrays:
        temporary_npz = output_dir / ".trajectories.pending"
        with temporary_npz.open("wb") as handle:
            np.savez_compressed(handle, **arrays)
        os.replace(temporary_npz, trajectories_path)
        summary["trajectories_sha256"] = _sha256(trajectories_path)
    temporary_json = output_dir / ".summary.pending"
    temporary_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary_json, summary_path)
    print(json.dumps({"status": summary["status"], "summary": str(summary_path)}, ensure_ascii=False))
    return 0 if summary["status"] == "solver_feasibility_completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
