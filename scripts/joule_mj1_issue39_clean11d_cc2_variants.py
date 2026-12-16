#!/usr/bin/env python3
"""Diagnose chunk-size/solver variants for clean-11D CC2 failures at same state."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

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


def _load_case(case, results_root, data_root):
    checkpoint_path = Path(case["checkpoint_path"])
    protocol = case["protocol_history"]
    tier = "clean_dev51_cell_conditioned_11d_prior7d_mechanism"
    gate = validate_clean_dev51_checkpoint(
        checkpoint_path,
        clean_manifest_path=None,
        results_root=results_root,
        project_root=ROOT,
        lineage_tier=tier,
        expected_protocol_history=protocol,
    )
    identity = build_checkpoint_identity(
        checkpoint_path,
        cell_id=int(gate["cell_id"]),
        rpt_cycle=int(gate["rpt_cycle"]),
        protocol_history=str(gate["protocol_history"]),
        clean_lineage_verified=bool(gate["clean_lineage_verified"]),
        lineage_tier=tier,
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
        checkpoint=checkpoint, protocol_history=protocol, arm=arm, comps=comps, data_root=data_root, repo_root=ROOT
    )
    loaded = load_continuous_runner_state(
        runner, Path(case["state_path"]), expected_checkpoint_identity=identity, expected_next_cycle=int(case["failed_cycle"])
    )
    return runner, identity, checkpoint, comps, arm, protocol


def _advance_to_failing_phase(runner, protocol_code, failed_phase):
    for spec in cycle_step_list(protocol_code):
        if spec["phase"] == failed_phase:
            return spec
        if spec["control"] == "CC":
            current = (-1.0 if spec["direction"] == "charge" else 1.0) * float(spec["c_rate"]) * 3.5
            p_values = (current, float(spec["until_voltage_v"]))
            mode = "CC"
        else:
            p_values = (float(spec["voltage_v"]), float(spec["until_current_c_rate"]) * 3.5)
            mode = "CV"
        runner._run_generic_phase(
            phase_label=spec["phase"], mode=mode, direction=spec["direction"], p_values=p_values,
            max_duration_s=48 * 3600.0, event_expected=True, t_eval=np.array([0.0, 48 * 3600.0])
        )
    raise ValueError(f"phase {failed_phase} not found")


def _solve_with_chunks(system, X0, Z0, fractions, p_values, direction, max_duration_s, chunk_s):
    X = X0.copy(); Z = Z0.copy(); remaining = float(max_duration_s); total = 0.0; chunks = []
    while remaining > 1e-9:
        duration = min(float(chunk_s), remaining)
        result = system.solve_phase(
            X0=X, Z0=Z, p_values=p_values, direction=direction, max_duration_s=duration,
            t_eval=np.array([0.0, duration]), fractions=fractions,
        )
        chunks.append({"duration_s": duration, "status": result["status"], "flag": result["flag"],
                       "termination": result["termination"], "event_completed": result["event_completed"],
                       "t_end": result["duration_s"], "wall_time_s": result["wall_time_s"]})
        if result["status"] != "completed":
            return {"status": "failed", "chunks": chunks, "X": None, "Z": None, "total_time_s": total}
        X = np.asarray(result["final_y"][: system.n_rhs], dtype=float).copy()
        Z = np.asarray(result["final_y"][system.n_rhs:], dtype=float).copy()
        total += float(result["duration_s"])
        if result["event_completed"]:
            return {"status": "completed", "termination": "event", "chunks": chunks, "X": X, "Z": Z, "total_time_s": total}
        remaining -= float(result["duration_s"])
    return {"status": "completed", "termination": "final_time", "chunks": chunks, "X": X, "Z": Z, "total_time_s": total}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", action="append", required=True,
                        help="CELL::PROTOCOL::FAILED_CYCLE::PROTOCOL_CODE::FAILED_PHASE::RUN_DIR::CHECKPOINT::STATE_NPZ")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--chunk-sizes", default="1200,600,300,120,60,30,10")
    args = parser.parse_args(argv)
    if args.output.exists():
        print(json.dumps({"status": "rejected", "error": "refusing overwrite"}))
        return 3
    chunk_sizes = [float(v) for v in args.chunk_sizes.split(",") if v.strip()]
    results = []
    for item in args.case:
        parts = item.split("::")
        if len(parts) != 8:
            raise SystemExit(f"bad --case: {item}")
        cell_id, protocol, failed_cycle, protocol_code, failed_phase, run_dir, checkpoint, state = parts
        case = {"protocol_history": protocol, "failed_cycle": int(failed_cycle), "checkpoint_path": checkpoint, "state_path": state}
        runner, identity, checkpoint_obj, comps, arm, protocol_obj = _load_case(
            case, Path("/home/zxsun/BetaBattery/results"), Path("/home/zxsun/BetaBattery/data")
        )
        spec = _advance_to_failing_phase(runner, protocol_code, failed_phase)
        X0 = runner.X.copy(); Z0 = runner.Z.copy(); fractions = [float(v) for v in runner.current_fractions]
        if spec["control"] == "CC":
            current = (-1.0 if spec["direction"] == "charge" else 1.0) * float(spec["c_rate"]) * 3.5
            p_values = (current, float(spec["until_voltage_v"]))
            mode = "CC"
        else:
            p_values = (float(spec["voltage_v"]), float(spec["until_current_c_rate"]) * 3.5)
            mode = "CV"
        system = runner._system(mode, spec["direction"])
        variants = []
        for chunk_s in chunk_sizes:
            res = _solve_with_chunks(system, X0, Z0, fractions, p_values, spec["direction"], 7200.0, chunk_s)
            variants.append({
                "chunk_s": chunk_s,
                "status": res["status"],
                "termination": res.get("termination"),
                "total_time_s": res["total_time_s"],
                "n_chunks": len(res["chunks"]),
                "chunks": res["chunks"],
                "final_q_ah": None if res["X"] is None else float(res["X"][-1]),
            })
        results.append({
            "cell_id": int(cell_id), "protocol_history": protocol, "failed_cycle": int(failed_cycle),
            "failed_protocol_code": protocol_code, "failed_phase": failed_phase,
            "q_before_phase": float(X0[-1]), "p_values": [float(v) for v in p_values],
            "variants": variants,
        })
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"schema_version": 1, "cases": results}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": "completed", "output": str(args.output), "summary": [
        {"cell_id": r["cell_id"], "variants": [{"chunk_s": v["chunk_s"], "status": v["status"], "termination": v["termination"], "total_time_s": v["total_time_s"], "n_chunks": v["n_chunks"]} for v in r["variants"]]}
        for r in results
    ]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
