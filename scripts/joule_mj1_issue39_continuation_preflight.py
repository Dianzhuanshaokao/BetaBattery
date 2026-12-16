#!/usr/bin/env python3
"""Preflight verification for Issue #39 single-arm continuation.

Re-runs the short RPT200->cycle201 segment from the original cycle200 states of
the completed Cell55 continuous run for every arm, comparing resumed states and
RPT ledgers against the saved original cycle201 states/records.  Also verifies
arm-identity mismatch rejection (branching isolation).  Writes only to a fresh
preflight output directory; original run artifacts are read-only.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT, ROOT / "src"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from cccv_simulation.endpoint_state import load_endpoint_checkpoint  # noqa: E402
from cccv_simulation.issue37_experiments import ArmSpec, build_shared_components  # noqa: E402
from cccv_simulation.issue37_official_twin import OfficialTwinExperiment  # noqa: E402
from cccv_simulation.issue37_twin import LAM_PARAMETER  # noqa: E402
from cccv_simulation.issue39_clean_gate import validate_clean_dev51_checkpoint  # noqa: E402
from cccv_simulation.issue39_history import (  # noqa: E402
    HistoryStateError,
    build_checkpoint_identity,
    load_continuous_runner_state,
)
from cccv_simulation.issue39_twin import build_pairing_config, pairing_arm_specs  # noqa: E402
from cccv_simulation.issue39_twin_rpt import run_issue39_continuation_single_arm  # noqa: E402


def _flatten(value: Any, prefix: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {}
    if isinstance(value, dict):
        for key, inner in value.items():
            out.update(_flatten(inner, f"{prefix}.{key}" if prefix else str(key)))
    elif isinstance(value, (list, tuple)):
        for idx, inner in enumerate(value):
            out.update(_flatten(inner, f"{prefix}[{idx}]"))
    else:
        out[prefix] = value
    return out


def _compare_metadata(original: dict[str, Any], resumed: dict[str, Any]) -> dict[str, Any]:
    a = _flatten(original)
    b = _flatten(resumed)
    keys = sorted(set(a) | set(b))
    max_abs = 0.0
    nonnumeric_mismatches = []
    numeric_mismatches = []
    for key in keys:
        if key not in a or key not in b:
            nonnumeric_mismatches.append(key)
            continue
        va, vb = a[key], b[key]
        if isinstance(va, (int, float)) and isinstance(vb, (int, float)) and not isinstance(va, bool) and not isinstance(vb, bool):
            diff = abs(float(va) - float(vb))
            if math.isfinite(diff):
                max_abs = max(max_abs, diff)
                if diff > 1e-9 * max(1.0, abs(float(va)), abs(float(vb))):
                    numeric_mismatches.append({"key": key, "original": va, "resumed": vb, "diff": diff})
            elif va != vb:
                numeric_mismatches.append({"key": key, "original": va, "resumed": vb})
        elif va != vb:
            nonnumeric_mismatches.append({"key": key, "original": va, "resumed": vb})
    return {
        "max_abs_numeric_diff": float(max_abs),
        "numeric_mismatches_over_rel1e9": numeric_mismatches,
        "nonnumeric_mismatches": nonnumeric_mismatches,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--original-run-dir", type=Path, required=True)
    parser.add_argument("--protocol-history", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--lineage-tier", default="historical_mechanism")
    parser.add_argument("--results-root", type=Path, default=ROOT / "results")
    parser.add_argument("--data-root", type=Path, default=Path("/home/zxsun/BetaBattery/data"))
    args = parser.parse_args(argv)
    output_dir = args.output_dir.expanduser().resolve()
    original_run_dir = args.original_run_dir.expanduser().resolve()
    if output_dir.exists():
        print(json.dumps({"status": "rejected", "error": f"refusing to overwrite {output_dir}"}))
        return 3
    output_dir.mkdir(parents=True)
    gate = validate_clean_dev51_checkpoint(
        args.checkpoint,
        clean_manifest_path=None,
        results_root=args.results_root,
        project_root=ROOT,
        lineage_tier=args.lineage_tier,
        expected_protocol_history=args.protocol_history,
    )
    checkpoint_path = Path(gate["checkpoint_path"])
    identity = build_checkpoint_identity(
        checkpoint_path,
        cell_id=gate["cell_id"],
        rpt_cycle=gate["rpt_cycle"],
        protocol_history=gate["protocol_history"],
        clean_lineage_verified=gate["clean_lineage_verified"],
        lineage_tier=gate.get("lineage_tier", args.lineage_tier),
        lineage_label=gate.get("lineage_label"),
    )
    checkpoint = load_endpoint_checkpoint(checkpoint_path)
    comps = build_shared_components(
        checkpoint, protocol_history=args.protocol_history, data_root=args.data_root, repo_root=ROOT
    )
    base_lam = float(comps["candidate"].parameter_values[LAM_PARAMETER])
    config = build_pairing_config(base_lam, f=0.2, lambdas=(1.0, 3.0), t2_ratio=4.0)
    arm_specs = {str(a.name): a for a in pairing_arm_specs(config)}
    original_report = json.loads((original_run_dir / "full_report.json").read_text(encoding="utf-8"))
    original_arms = {str(a["name"]): a for a in original_report["arms"]}
    arm_results = []
    all_passed = True
    for arm_name, arm_spec in arm_specs.items():
        arm_out = output_dir / arm_name
        summary = run_issue39_continuation_single_arm(
            checkpoint_path=checkpoint_path,
            results_root=args.results_root,
            data_root=args.data_root,
            repo_root=ROOT,
            output_dir=arm_out,
            protocol_history=args.protocol_history,
            arm_label=arm_name,
            resume_state_path=original_run_dir / "states" / arm_name / "cycle_0200.npz",
            end_cycle=201,
            f=0.2,
            lambdas=(1.0, 3.0),
            t2_ratio=4.0,
            lineage_tier=args.lineage_tier,
        )
        cont_report = json.loads((arm_out / "full_report.json").read_text(encoding="utf-8"))
        cont_arm = cont_report["arms"][0]
        orig_arm = original_arms[arm_name]
        orig_cycle = next(c for c in orig_arm["cycles"] if int(c["cycle_number"]) == 201)
        res_cycle = next(c for c in cont_arm["cycles"] if int(c["cycle_number"]) == 201)
        state_orig_npz = np.load(original_run_dir / "states" / arm_name / "cycle_0201.npz")
        state_res_npz = np.load(arm_out / "states" / arm_name / "cycle_0201.npz")
        state_diff = {
            key: float(np.max(np.abs(np.asarray(state_orig_npz[key], dtype=float) - np.asarray(state_res_npz[key], dtype=float))))
            for key in ("X", "Z", "q_ah", "model_time_s", "cumulative_discharge_ah")
        }
        meta_orig = json.loads((original_run_dir / "states" / arm_name / "cycle_0201.json").read_text(encoding="utf-8"))
        meta_res = json.loads((arm_out / "states" / arm_name / "cycle_0201.json").read_text(encoding="utf-8"))
        meta_diff = _compare_metadata(meta_orig, meta_res)
        orig_rpt = next(r for r in orig_arm["rpt_records"] if int(r["rpt_cycle"]) == 200)
        res_rpt = next(r for r in cont_arm["rpt_records"] if int(r["rpt_cycle"]) == 200)
        rpt_total_diff = {
            "total_discharge_mah": abs(float(orig_rpt["total_discharge_mah"]) - float(res_rpt["total_discharge_mah"])),
            "total_charge_mah": abs(float(orig_rpt["total_charge_mah"]) - float(res_rpt["total_charge_mah"])),
            "batch_count": abs(int(orig_rpt["batch_count"]) - int(res_rpt["batch_count"])),
        }
        rpt_batch_max_diff = 0.0
        for bo, br in zip(orig_rpt["batches"], res_rpt["batches"]):
            for key in ("batch_discharge_mah", "batch_charge_mah", "batch_duration_s"):
                rpt_batch_max_diff = max(rpt_batch_max_diff, abs(float(bo[key]) - float(br[key])))
        capacity_diff = abs(float(orig_cycle["discharge_capacity_mah"]) - float(res_cycle["discharge_capacity_mah"]))
        charge_diff = abs(float(orig_cycle.get("charge_capacity_mah", 0.0)) - float(res_cycle.get("charge_capacity_mah", 0.0)))
        rpt_cons = summary["rpt_conservation"]
        passed = bool(
            max(state_diff.values()) <= 1e-9
            and meta_diff["max_abs_numeric_diff"] <= 1e-9
            and not meta_diff["numeric_mismatches_over_rel1e9"]
            and not meta_diff["nonnumeric_mismatches"]
            and capacity_diff <= 1e-6
            and charge_diff <= 1e-6
            and rpt_total_diff["total_discharge_mah"] <= 1e-6
            and rpt_total_diff["total_charge_mah"] <= 1e-6
            and rpt_batch_max_diff <= 1e-6
            and rpt_cons["all_branch_audits_passed"]
        )
        all_passed = all_passed and passed
        arm_results.append(
            {
                "arm": arm_name,
                "lineage_tier": gate.get("lineage_tier"),
                "resume_state": str(original_run_dir / "states" / arm_name / "cycle_0200.npz"),
                "state_cycle201_max_abs_diff": state_diff,
                "metadata_cycle201_comparison": meta_diff,
                "capacity_cycle201_abs_diff_mah": capacity_diff,
                "charge_capacity_cycle201_abs_diff_mah": charge_diff,
                "rpt200_total_diff": rpt_total_diff,
                "rpt200_batch_max_abs_diff": rpt_batch_max_diff,
                "rpt_conservation": rpt_cons,
                "continuation_summary": str(arm_out / "run_summary.json"),
                "passed": passed,
            }
        )
    # Branch isolation: loading the T3 cycle339 state into a T1 runner must be rejected.
    t1_runner = OfficialTwinExperiment(
        checkpoint=checkpoint,
        protocol_history=args.protocol_history,
        arm=arm_specs["t1_twin_r1"],
        comps=comps,
        data_root=args.data_root,
        repo_root=ROOT,
    )
    cross_arm_rejected = False
    cross_arm_error = None
    try:
        load_continuous_runner_state(
            t1_runner,
            original_run_dir / "states" / "t3_twin_lambda3" / "cycle_0339.npz",
            expected_checkpoint_identity=identity,
        )
    except HistoryStateError as exc:
        cross_arm_rejected = True
        cross_arm_error = str(exc)
    t3_runner = OfficialTwinExperiment(
        checkpoint=checkpoint,
        protocol_history=args.protocol_history,
        arm=arm_specs["t3_twin_lambda3"],
        comps=comps,
        data_root=args.data_root,
        repo_root=ROOT,
    )
    t3_loaded = load_continuous_runner_state(
        t3_runner,
        original_run_dir / "states" / "t3_twin_lambda3" / "cycle_0339.npz",
        expected_checkpoint_identity=identity,
        expected_next_cycle=340,
    )
    t3_meta = t3_loaded["history_payload"]
    isolation_report = {
        "cross_arm_load_rejected": cross_arm_rejected,
        "cross_arm_error": cross_arm_error,
        "t3_cycle339_loaded_arm": t3_meta.get("arm"),
        "t3_cycle339_current_fractions": t3_loaded["history_payload"].get("current_fractions"),
        "t3_cycle339_next_cycle": t3_loaded["next_cycle"],
        "branch_parameters_distinct": {
            "t3_lam_values": list(arm_specs["t3_twin_lambda3"].lam_values),
            "t1_lam_values": list(arm_specs["t1_twin_r1"].lam_values),
            "t3_weights": list(arm_specs["t3_twin_lambda3"].weights),
            "t1_weights": list(arm_specs["t1_twin_r1"].weights),
        },
    }
    all_passed = all_passed and cross_arm_rejected
    payload = {
        "schema_version": 1,
        "experiment": "issue39_continuation_preflight_rpt200_cycle201",
        "checkpoint_attestation": gate,
        "lineage_tier": gate.get("lineage_tier"),
        "lineage_label": gate.get("lineage_label"),
        "formal_calibration_allowed": gate.get("formal_calibration_allowed", False),
        "protocol_history": args.protocol_history,
        "original_run_dir": str(original_run_dir),
        "passed": bool(all_passed),
        "arms": arm_results,
        "branch_isolation": isolation_report,
    }
    (output_dir / "preflight_report.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8"
    )
    print(json.dumps({"status": "passed" if all_passed else "failed", "report": str(output_dir / "preflight_report.json"), "arms_passed": {a["arm"]: a["passed"] for a in arm_results}, "branch_isolation": isolation_report}, ensure_ascii=False))
    return 0 if all_passed else 3


if __name__ == "__main__":
    raise SystemExit(main())
