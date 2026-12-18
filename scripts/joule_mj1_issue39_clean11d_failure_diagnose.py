#!/usr/bin/env python3
"""Minimal same-state diagnosis of clean-11D+prior-7D trajectory CC2 failures."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT, ROOT / "src"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from cccv_simulation.endpoint_state import load_endpoint_checkpoint  # noqa: E402
from cccv_simulation.issue37_experiments import build_shared_components  # noqa: E402
from cccv_simulation.issue37_official_twin import OfficialTwinExperiment  # noqa: E402
from cccv_simulation.issue37_twin import LAM_PARAMETER  # noqa: E402
from cccv_simulation.issue39_clean_gate import validate_clean_dev51_checkpoint  # noqa: E402
from cccv_simulation.issue39_history import build_checkpoint_identity, load_continuous_runner_state  # noqa: E402
from cccv_simulation.issue39_twin import build_pairing_config, pairing_arm_specs  # noqa: E402
from cccv_simulation.rpt_protocol import cycle_step_list  # noqa: E402


def _diagnostic_snapshot(runner) -> dict:
    diag = runner.diagnostics()
    branches = []
    for b in diag.get("branches", []):
        v = b.get("variables", {})
        def mean(name):
            return v.get(name, {}).get("mean")
        def minv(name):
            return v.get(name, {}).get("min")
        branches.append(
            {
                "voltage_v": b.get("voltage_v"),
                "dfn_voltage_v": b.get("dfn_voltage_v"),
                "current_a": b.get("current_a"),
                "fraction": b.get("fraction"),
                "lam_loss_mol": mean("Loss of lithium due to loss of active material in negative electrode [mol]"),
                "active_material_mean": mean("Negative electrode active material volume fraction"),
                "neg_porosity_mean": mean("X-averaged negative electrode porosity"),
                "electrolyte_conc_min": minv("Electrolyte concentration [mol.m-3]"),
                "neg_surface_conc_min": minv("Negative particle surface concentration [mol.m-3]"),
                "pos_surface_conc_min": minv("Positive particle surface concentration [mol.m-3]"),
                "plating_overpotential_min": minv("X-averaged negative electrode lithium plating reaction overpotential [V]"),
                "plating_inventory_mol": mean("Loss of lithium to negative lithium plating [mol]"),
                "dead_li_concentration_mean": mean("Negative dead lithium concentration [mol.m-3]"),
                "total_lithium_mol": mean("Total lithium [mol]"),
                "total_lithium_lost_mol": mean("Total lithium lost [mol]"),
                "total_electrolyte_lithium_mol": mean("Total lithium in electrolyte [mol]"),
            }
        )
    return {
        "q_ah_state": diag.get("q_ah_state"),
        "total_lithium_mol": diag.get("total_lithium_mol"),
        "total_lithium_lost_mol": diag.get("total_lithium_lost_mol"),
        "total_electrolyte_lithium_mol": diag.get("total_electrolyte_lithium_mol"),
        "accessible_pore_volume_m3": diag.get("accessible_pore_volume_m3"),
        "branches": branches,
    }


def _phase_result_summary(result: dict) -> dict:
    return {
        "status": result.get("status"),
        "flag": result.get("flag"),
        "termination": result.get("termination"),
        "event_completed": result.get("event_completed"),
        "duration_s": result.get("duration_s"),
        "wall_time_s": result.get("wall_time_s"),
        "final_event_values": result.get("event_values"),
        "initial_ic": result.get("initial_ic"),
    }


def _solve_chunked(runner, system, spec, *, chunk_s=1000.0, max_duration_s=48 * 3600.0, tol=1e-11):
    """Try splitting a CC/CV event phase into shorter fixed-duration continuous chunks."""
    direction = spec["direction"]
    if spec["control"] == "CC":
        current = (-1.0 if direction == "charge" else 1.0) * float(spec["c_rate"]) * 3.5
        p_values = (current, float(spec["until_voltage_v"]))
    else:
        p_values = (float(spec["voltage_v"]), float(spec["until_current_c_rate"]) * 3.5)
    # Work on copies; only return final state if the full chunked event completes.
    X = runner.X.copy()
    Z = runner.Z.copy()
    total_time = 0.0
    chunks = []
    remaining = float(max_duration_s)
    t_phase = 0.0
    while remaining > 1e-9:
        duration = min(float(chunk_s), remaining)
        result = system.solve_phase(
            X0=X,
            Z0=Z,
            p_values=p_values,
            direction=direction,
            max_duration_s=duration,
            t_eval=np.array([0.0, duration]),
            fractions=runner.current_fractions,
        )
        chunk_info = {
            "duration_s": duration,
            "status": result["status"],
            "flag": result["flag"],
            "termination": result["termination"],
            "event_completed": result["event_completed"],
            "t_end": result["duration_s"],
            "wall_time_s": result["wall_time_s"],
        }
        chunks.append(chunk_info)
        if result["status"] != "completed":
            return {"status": "failed", "chunks": chunks, "failed_chunk": chunk_info, "X": None, "Z": None, "total_time_s": total_time}
        X = np.asarray(result["final_y"][: system.n_rhs], dtype=float).copy()
        Z = np.asarray(result["final_y"][system.n_rhs:], dtype=float).copy()
        total_time += float(result["duration_s"])
        if result["event_completed"]:
            return {"status": "completed", "chunks": chunks, "X": X, "Z": Z, "total_time_s": total_time, "termination": "event"}
        remaining -= float(result["duration_s"])
        if remaining > float(max_duration_s) or remaining < 0:
            break
        # stop if near max duration
        if max_duration_s - remaining >= max_duration_s - 1e-9:
            break
    return {"status": "completed", "chunks": chunks, "X": X, "Z": Z, "total_time_s": total_time, "termination": "final_time"}


def _diagnose_case(case: dict, results_root: Path, data_root: Path) -> dict:
    checkpoint_path = Path(case["checkpoint_path"])
    run_dir = Path(case["run_dir"])
    state_path = Path(case["state_path"])
    failed_cycle = int(case["failed_cycle"])
    protocol = str(case["protocol_history"])
    lineage_tier = "clean_dev51_cell_conditioned_11d_prior7d_mechanism"
    gate = validate_clean_dev51_checkpoint(
        checkpoint_path,
        clean_manifest_path=None,
        results_root=results_root,
        project_root=ROOT,
        lineage_tier=lineage_tier,
        expected_protocol_history=protocol,
    )
    identity = build_checkpoint_identity(
        checkpoint_path,
        cell_id=int(gate["cell_id"]),
        rpt_cycle=int(gate["rpt_cycle"]),
        protocol_history=str(gate["protocol_history"]),
        clean_lineage_verified=bool(gate["clean_lineage_verified"]),
        lineage_tier=lineage_tier,
        lineage_label=gate.get("lineage_label"),
    )
    checkpoint = load_endpoint_checkpoint(checkpoint_path)
    comps = build_shared_components(checkpoint, protocol_history=protocol, data_root=data_root, repo_root=ROOT)
    base_lam = float(comps["candidate"].parameter_values[LAM_PARAMETER])
    config = build_pairing_config(base_lam, f=0.2, lambdas=(1.0, 3.0), t2_ratio=4.0)
    arm = next(a for a in pairing_arm_specs(config) if str(a.name) == "u0_uniform_k0")
    comps = dict(comps)
    solver_cfg = dict(comps["solver_cfg"])
    solver_cfg["branch_current_atol_a"] = 1e-10
    comps["solver_cfg"] = solver_cfg
    runner = OfficialTwinExperiment(
        checkpoint=checkpoint,
        protocol_history=protocol,
        arm=arm,
        comps=comps,
        data_root=data_root,
        repo_root=ROOT,
    )
    loaded = load_continuous_runner_state(
        runner,
        state_path,
        expected_checkpoint_identity=identity,
        expected_next_cycle=failed_cycle,
    )
    start_snapshot = _diagnostic_snapshot(runner)
    # Run phases of the failed cycle using the original runner path; record each phase.
    protocol_code = case["failed_protocol_code"]
    phase_records = []
    failure_phase = None
    failure_detail = None
    failing_start_snapshot = None
    for spec in cycle_step_list(protocol_code):
        if spec["control"] == "CC":
            current = (-1.0 if spec["direction"] == "charge" else 1.0) * float(spec["c_rate"]) * 3.5
            p_values = (current, float(spec["until_voltage_v"]))
            mode = "CC"
        else:
            p_values = (float(spec["voltage_v"]), float(spec["until_current_c_rate"]) * 3.5)
            mode = "CV"
        system = runner._system(mode, spec["direction"])
        p_full = [float(p_values[0]), float(p_values[1]), *[float(v) for v in runner.current_fractions]]
        Z_init, ic = system.consistent_algebraic(runner.X, runner.Z, p_full)
        before = _diagnostic_snapshot(runner)
        result = system.solve_phase(
            X0=runner.X,
            Z0=runner.Z,
            p_values=p_values,
            direction=spec["direction"],
            max_duration_s=48 * 3600.0,
            t_eval=np.array([0.0, 48 * 3600.0]),
            fractions=runner.current_fractions,
        )
        summary = _phase_result_summary(result)
        summary.update(
            {
                "phase": spec["phase"],
                "mode": mode,
                "direction": spec["direction"],
                "p_values": [float(v) for v in p_values],
                "ic_max_abs_residual": ic["max_abs_residual"],
                "ic_converged": ic["converged"],
                "voltage_before_v": before["branches"][0]["voltage_v"],
                "q_ah_before": before["q_ah_state"],
            }
        )
        phase_records.append(summary)
        if result["status"] != "completed":
            failure_phase = spec["phase"]
            failure_detail = summary
            failing_start_snapshot = before
            break
        # Accept successful phase state into runner and record after diagnostics.
        y = result["final_y"]
        runner.X = np.asarray(y[: system.n_rhs], dtype=float).copy()
        runner.Z = np.asarray(y[system.n_rhs:], dtype=float).copy()
        runner.model_time_s += float(result["duration_s"])
        summary["voltage_after_v"] = _diagnostic_snapshot(runner)["branches"][0]["voltage_v"]
    chunk_test = None
    if failure_detail is not None:
        # Reload original state to retry the failed phase with chunk splitting from its exact start.
        runner2 = OfficialTwinExperiment(
            checkpoint=checkpoint,
            protocol_history=protocol,
            arm=arm,
            comps=comps,
            data_root=data_root,
            repo_root=ROOT,
        )
        load_continuous_runner_state(runner2, state_path, expected_checkpoint_identity=identity, expected_next_cycle=failed_cycle)
        for spec in cycle_step_list(protocol_code):
            if spec["phase"] == failure_phase:
                break
            if spec["control"] == "CC":
                current = (-1.0 if spec["direction"] == "charge" else 1.0) * float(spec["c_rate"]) * 3.5
                pv = (current, float(spec["until_voltage_v"]))
                mode2 = "CC"
            else:
                pv = (float(spec["voltage_v"]), float(spec["until_current_c_rate"]) * 3.5)
                mode2 = "CV"
            rec = runner2._run_generic_phase(
                phase_label=spec["phase"],
                mode=mode2,
                direction=spec["direction"],
                p_values=pv,
                max_duration_s=48 * 3600.0,
                event_expected=True,
                t_eval=np.array([0.0, 48 * 3600.0]),
            )
        failure_spec = next(s for s in cycle_step_list(protocol_code) if s["phase"] == failure_phase)
        mode2 = "CC" if failure_spec["control"] == "CC" else "CV"
        sys2 = runner2._system(mode2, failure_spec["direction"])
        chunk_test = _solve_chunked(runner2, sys2, failure_spec, chunk_s=1200.0, max_duration_s=7200.0)
        # Also test smaller chunk = 1000s? keep only one chunk size to limit compute
        chunk_summary = {
            "chunk_s": 1200.0,
            "status": chunk_test["status"],
            "termination": chunk_test.get("termination"),
            "total_time_s": chunk_test["total_time_s"],
            "n_chunks": len(chunk_test["chunks"]),
            "chunk_details": chunk_test["chunks"][-5:],
        }
        if chunk_test["status"] == "completed":
            chunk_summary["final_q_ah"] = float(chunk_test["X"][-1]) if chunk_test["X"] is not None else None
        chunk_test = chunk_summary
    return {
        "cell_id": int(gate["cell_id"]),
        "protocol_history": protocol,
        "lineage_tier": lineage_tier,
        "checkpoint_path": str(checkpoint_path),
        "resume_state_path": str(state_path),
        "resume_last_cycle": int(loaded["history_payload"]["last_cycle"]),
        "failed_cycle": failed_cycle,
        "failed_protocol_code": protocol_code,
        "initial_snapshot": start_snapshot,
        "phase_records": phase_records,
        "failure_phase": failure_phase,
        "failure_detail": failure_detail,
        "failing_phase_start_snapshot": failing_start_snapshot,
        "chunked_retry": chunk_test,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", action="append", required=True,
                        help="CELL::PROTOCOL::FAILED_CYCLE::PROTOCOL_CODE::RUN_DIR::CHECKPOINT::STATE_NPZ")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--results-root", type=Path, default=Path("/home/zxsun/BetaBattery/results"))
    parser.add_argument("--data-root", type=Path, default=Path("/home/zxsun/BetaBattery/data"))
    args = parser.parse_args(argv)
    output = args.output.expanduser().resolve()
    if output.exists():
        print(json.dumps({"status": "rejected", "error": f"refusing to overwrite {output}"}))
        return 3
    cases = []
    for item in args.case:
        parts = item.split("::")
        if len(parts) != 7:
            print(json.dumps({"status": "rejected", "error": f"bad --case format: {item}"}))
            return 2
        cell_id, protocol, failed_cycle, protocol_code, run_dir, checkpoint, state = parts
        cases.append(
            {
                "cell_id": int(cell_id),
                "protocol_history": protocol,
                "failed_cycle": int(failed_cycle),
                "failed_protocol_code": protocol_code,
                "run_dir": run_dir,
                "checkpoint_path": checkpoint,
                "state_path": state,
            }
        )
    results = []
    for case in cases:
        results.append(_diagnose_case(case, args.results_root.expanduser().resolve(), args.data_root.expanduser().resolve()))
    payload = {"schema_version": 1, "experiment": "issue39_clean11d_cc2_failure_diagnosis", "cases": results}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    print(json.dumps({"status": "completed", "output": str(output), "cases": [{"cell_id": r["cell_id"], "failure_phase": r["failure_phase"], "failure_detail": r["failure_detail"], "chunked_retry": r["chunked_retry"]} for r in results]}, ensure_ascii=False, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
