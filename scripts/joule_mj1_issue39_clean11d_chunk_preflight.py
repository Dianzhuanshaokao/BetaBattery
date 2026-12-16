#!/usr/bin/env python3
"""Validate 600 s event-phase chunking equivalence and continuation on clean-11D trajectories."""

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
from cccv_simulation.issue39_twin_rpt import OfficialTwinRPTExperiment  # noqa: E402


def _flatten(value, prefix=""):
    out = {}
    if isinstance(value, dict):
        for k, v in value.items():
            out.update(_flatten(v, f"{prefix}.{k}" if prefix else k))
    elif isinstance(value, (list, tuple)):
        for i, v in enumerate(value):
            out.update(_flatten(v, f"{prefix}[{i}]"))
    else:
        out[prefix] = value
    return out


def _meta_diff(a, b):
    fa, fb = _flatten(a), _flatten(b)
    keys = sorted(set(fa) | set(fb))
    max_num = 0.0
    nonnum = []
    for k in keys:
        if k not in fa or k not in fb:
            nonnum.append(k); continue
        va, vb = fa[k], fb[k]
        if isinstance(va, (int, float)) and isinstance(vb, (int, float)) and not isinstance(va, bool) and not isinstance(vb, bool):
            max_num = max(max_num, abs(float(va) - float(vb)))
        elif va != vb:
            nonnum.append(k)
    return {"max_abs_numeric_diff": max_num, "nonnumeric_mismatches": nonnum}


def _make_runner(checkpoint_path, protocol, comps, arm, results_root, data_root, chunk_s):
    return OfficialTwinRPTExperiment.create(
        checkpoint=load_endpoint_checkpoint(checkpoint_path),
        protocol_history=protocol,
        arm=arm,
        comps=comps,
        data_root=data_root,
        repo_root=ROOT,
        phase_chunk_duration_s=chunk_s,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--chunk-s", type=float, default=600.0)
    args = parser.parse_args(argv)
    output = args.output.expanduser().resolve()
    if output.exists():
        print(json.dumps({"status": "rejected", "error": "refusing overwrite"}))
        return 3
    root = Path("/home/zxsun/BetaBattery/results/CCCV/issue39_heterogeneity")
    results_root = Path("/home/zxsun/BetaBattery/results")
    data_root = Path("/home/zxsun/BetaBattery/data")
    tier = "clean_dev51_cell_conditioned_11d_prior7d_mechanism"
    cases = [
        (55, "DHMMM", root / "clean_cell_conditioned_11d_cell55_rpt100/continuation_tail/endpoint_checkpoint.json",
         root / "clean_cell_conditioned_11d_cell55_continuous_u0_101_500", 419, "M", 420, 421, "M"),
        (71, "DHDHD", root / "clean_cell_conditioned_11d_cell71_rpt100/continuation_tail/endpoint_checkpoint.json",
         root / "clean_cell_conditioned_11d_cell71_continuous_u0_101_500", 241, "D", 242, 243, "D"),
    ]
    report = {"schema_version": 1, "chunk_s": float(args.chunk_s), "cases": []}
    all_passed = True
    for cell_id, protocol, checkpoint_path, orig_run_dir, prev_cycle, orig_code, target_cycle, failed_cycle_input, failed_code in cases:
        gate = validate_clean_dev51_checkpoint(
            checkpoint_path, clean_manifest_path=None, results_root=results_root, project_root=ROOT,
            lineage_tier=tier, expected_protocol_history=protocol,
        )
        identity = build_checkpoint_identity(
            checkpoint_path, cell_id=int(gate["cell_id"]), rpt_cycle=int(gate["rpt_cycle"]),
            protocol_history=str(gate["protocol_history"]), clean_lineage_verified=bool(gate["clean_lineage_verified"]),
            lineage_tier=tier, lineage_label=gate.get("lineage_label"),
        )
        checkpoint = load_endpoint_checkpoint(checkpoint_path)
        comps = build_shared_components(checkpoint, protocol_history=protocol, data_root=data_root, repo_root=ROOT)
        base_lam = float(comps["candidate"].parameter_values[LAM_PARAMETER])
        config = build_pairing_config(base_lam, f=0.2, lambdas=(1.0, 3.0), t2_ratio=4.0)
        arm = next(a for a in pairing_arm_specs(config) if str(a.name) == "u0_uniform_k0")
        comps = dict(comps); sc = dict(comps["solver_cfg"]); sc["branch_current_atol_a"] = 1e-10; comps["solver_cfg"] = sc
        state_dir = orig_run_dir / "states" / "u0_uniform_k0"
        # 1) chunked reproduction of a previously successful cycle target_cycle from prev_cycle state
        r_chunk = _make_runner(checkpoint_path, protocol, comps, arm, results_root, data_root, args.chunk_s)
        loaded = load_continuous_runner_state(
            r_chunk, state_dir / f"cycle_{prev_cycle:04d}.npz", expected_checkpoint_identity=identity,
            expected_next_cycle=prev_cycle + 1,
        )
        rec_chunk = r_chunk.run_cycle(target_cycle, orig_code)
        orig_npz = np.load(state_dir / f"cycle_{target_cycle:04d}.npz")
        orig_meta = json.loads((state_dir / f"cycle_{target_cycle:04d}.json").read_text(encoding="utf-8"))
        chunk_npz = {"X": r_chunk.X, "Z": r_chunk.Z, "q_ah": r_chunk.X[-1], "model_time_s": r_chunk.model_time_s, "cumulative_discharge_ah": r_chunk.cumulative_discharge_ah}
        state_diff = {}
        state_relative_diff = {}
        for key in ("X", "Z", "q_ah", "model_time_s", "cumulative_discharge_ah"):
            o = np.asarray(orig_npz[key], dtype=float)
            c = np.asarray(chunk_npz[key], dtype=float)
            abs_diff = float(np.max(np.abs(o - c)))
            state_diff[key] = abs_diff
            scale = float(np.max(np.abs(o))) if o.size else 0.0
            state_relative_diff[key] = abs_diff / scale if scale > 0 else abs_diff
        meta_chunk = {
            "current_fractions": list(r_chunk.current_fractions),
            "branch_boundaries": __import__("dataclasses").asdict(r_chunk.branch_boundaries[0]) if hasattr(r_chunk, "branch_boundaries") else [],
            "branch_lam_mol": list(r_chunk.branch_lam_mol),
            "model_time_s": r_chunk.model_time_s,
            "cumulative_discharge_ah": r_chunk.cumulative_discharge_ah,
        }
        # Compare selected metadata fields from saved meta (only overlapping known fields)
        diff_fields = {
            "current_fractions": [list(r_chunk.current_fractions), orig_meta.get("current_fractions")],
            "branch_lam_mol": [list(r_chunk.branch_lam_mol), orig_meta.get("branch_lam_mol")],
            "model_time_s": [r_chunk.model_time_s, orig_meta.get("model_time_s")],
            "cumulative_discharge_ah": [r_chunk.cumulative_discharge_ah, orig_meta.get("cumulative_discharge_ah")],
        }
        field_diffs = {}
        for key, (a, b) in diff_fields.items():
            if isinstance(a, (int, float)) and isinstance(b, (int, float)):
                field_diffs[key] = abs(float(a) - float(b))
            else:
                field_diffs[key] = float(np.max(np.abs(np.asarray(a, dtype=float) - np.asarray(b, dtype=float)))) if a is not None and b is not None else None
        # get original capacity for target cycle from history
        orig_hist = json.loads((state_dir / f"cycle_{target_cycle:04d}.history.json").read_text(encoding="utf-8"))
        orig_cap = next(row["capacity_mah"] for row in orig_hist["history_rows"] if int(row["cycle"]) == target_cycle)
        cap_diff = abs(float(rec_chunk["discharge_capacity_mah"]) - float(orig_cap))
        # 2) chunked execution of next previously failing cycle from the original saved target state
        r_next = _make_runner(checkpoint_path, protocol, comps, arm, results_root, data_root, args.chunk_s)
        load_continuous_runner_state(
            r_next, state_dir / f"cycle_{target_cycle:04d}.npz", expected_checkpoint_identity=identity,
            expected_next_cycle=target_cycle + 1,
        )
        failed_cycle = int(failed_cycle_input)
        rec_next = r_next.run_cycle(failed_cycle, failed_code)
        next_phase_summaries = [
            {"phase": p["phase"], "duration_s": p["duration_s"], "event_completed": p["event_completed"], "chunk_count": p.get("chunk_count")}
            for p in rec_next["phases"]
        ]
        next_boundary = rec_next.get("boundary_update") or {}
        next_branches = next_boundary.get("branches") or []
        next_audits_passed = bool(next_branches) and all(bool((b.get("audit") or {}).get("passed", False)) for b in next_branches)
        next_li_residual = float(next_boundary.get("whole_cell_lithium_residual_sum_mol", float("nan")))
        passed = bool(
            cap_diff <= 1e-4
            and state_relative_diff["X"] <= 1e-6
            and state_relative_diff["Z"] <= 1e-6
            and state_relative_diff["model_time_s"] <= 1e-6
            and field_diffs["current_fractions"] <= 1e-8
            and field_diffs["branch_lam_mol"] <= 1e-10
            and next_audits_passed
            and abs(next_li_residual) <= 1e-9
        )
        all_passed = all_passed and passed
        report["cases"].append(
            {
                "cell_id": cell_id,
                "protocol_history": protocol,
                "chunk_s": float(args.chunk_s),
                "reproduced_cycle": target_cycle,
                "state_max_abs_diff": state_diff,
                "state_relative_max_abs_diff": state_relative_diff,
                "field_diffs": field_diffs,
                "capacity_abs_diff_mah": cap_diff,
                "failed_cycle_chunked_completed": True,
                "failed_cycle_capacity_mah": float(rec_next["discharge_capacity_mah"]),
                "failed_cycle_charge_capacity_mah": float(rec_next.get("charge_capacity_mah", float("nan"))),
                "failed_cycle_phases": next_phase_summaries,
                "failed_cycle_branch_audits_passed": next_audits_passed,
                "failed_cycle_whole_cell_lithium_residual_sum_mol": next_li_residual,
                "passed": passed,
            }
        )
    report["passed"] = all_passed
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    print(json.dumps({"status": "passed" if all_passed else "failed", "report": str(output), "cases": report["cases"]}, ensure_ascii=False, default=str))
    return 0 if all_passed else 3


if __name__ == "__main__":
    raise SystemExit(main())
