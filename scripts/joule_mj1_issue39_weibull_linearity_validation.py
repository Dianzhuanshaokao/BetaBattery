#!/usr/bin/env python3
"""Validate fixed-k mechanical LAM exposure linearity and stage integration."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT, ROOT / "src"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from cccv_simulation.issue39_weibull_trajectory import extract_mechanical_lam_history  # noqa: E402


def _check_report(path: Path, label: str) -> dict:
    report = json.loads(path.read_text(encoding="utf-8"))
    out = {"label": label, "report": str(path), "arms": {}}
    for arm in report["arms"]:
        max_lam_decomp_residual = 0.0
        max_positive_lam = 0.0
        max_lam_vs_negative_lam = 0.0
        max_interval_time_error = 0.0
        per_branch_last = None
        branch_lam_sum_from_updates = [0.0] * len(arm["weights"])
        initial_lam = None
        n_updates = 0
        for cycle in arm.get("cycles", []):
            update = cycle.get("boundary_update") or {}
            branches = update.get("branches") or []
            if not branches:
                continue
            if initial_lam is None:
                initial_lam = [float(b["lam_before_mol"]) for b in branches]
            for b_index, branch in enumerate(branches):
                n_updates += 1
                lam_before = float(branch["lam_before_mol"])
                lam_after = float(branch["lam_after_mol"])
                observables = branch.get("observables") or {}
                losses = observables.get("loss_increments_mol") or {}
                neg = float(losses.get("negative_lam_lithium_loss_mol", 0.0))
                pos = float(losses.get("positive_lam_lithium_loss_mol", 0.0))
                lam_delta = lam_after - lam_before
                max_lam_decomp_residual = max(max_lam_decomp_residual, abs(lam_delta - (neg + pos)))
                max_positive_lam = max(max_positive_lam, abs(pos))
                max_lam_vs_negative_lam = max(max_lam_vs_negative_lam, abs(lam_delta - neg))
                t_interval = observables.get("time_interval_s")
                if isinstance(t_interval, (list, tuple)) and len(t_interval) == 2:
                    max_interval_time_error = max(max_interval_time_error, abs(float(t_interval[1]) - (sum(float(x.get("duration_s", 0.0)) for x in cycle.get("phases", [])) if cycle.get("phases") else float(t_interval[1]))))
                branch_lam_sum_from_updates[b_index] += lam_delta
            per_branch_last = [float(b["lam_after_mol"]) for b in branches]
        for rpt in arm.get("rpt_records", []) or []:
            for batch in rpt.get("batches", []) or []:
                update = batch.get("boundary_update") or {}
                branches = update.get("branches") or []
                for b_index, branch in enumerate(branches):
                    n_updates += 1
                    lam_before = float(branch["lam_before_mol"])
                    lam_after = float(branch["lam_after_mol"])
                    losses = (branch.get("observables") or {}).get("loss_increments_mol") or {}
                    neg = float(losses.get("negative_lam_lithium_loss_mol", 0.0))
                    pos = float(losses.get("positive_lam_lithium_loss_mol", 0.0))
                    lam_delta = lam_after - lam_before
                    max_lam_decomp_residual = max(max_lam_decomp_residual, abs(lam_delta - (neg + pos)))
                    max_positive_lam = max(max_positive_lam, abs(pos))
                    max_lam_vs_negative_lam = max(max_lam_vs_negative_lam, abs(lam_delta - neg))
                    branch_lam_sum_from_updates[b_index] += lam_delta
        if per_branch_last is not None and initial_lam is not None:
            final_vs_initial = [
                float(per_branch_last[i] - initial_lam[i]) for i in range(len(per_branch_last))
            ]
            stage_integration_residual = [
                float(final_vs_initial[i] - branch_lam_sum_from_updates[i]) for i in range(len(per_branch_last))
            ]
        else:
            final_vs_initial = []
            stage_integration_residual = []
        out["arms"][arm["name"]] = {
            "n_stage_updates": n_updates,
            "max_lam_increment_decomposition_residual_mol": max_lam_decomp_residual,
            "max_positive_lam_increment_mol": max_positive_lam,
            "max_lam_delta_vs_negative_lam_residual_mol": max_lam_vs_negative_lam,
            "max_phase_time_check_residual_s": max_interval_time_error,
            "final_branch_lam_minus_initial_mol": final_vs_initial,
            "sum_cycle_and_rpt_increments_mol": branch_lam_sum_from_updates,
            "stage_integration_residual_mol": stage_integration_residual,
        }
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", type=Path, default=Path("/home/zxsun/BetaBattery/results/CCCV/issue39_heterogeneity"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.output.exists():
        print(json.dumps({"status": "rejected", "error": "refusing overwrite"}))
        return 3
    root = args.results_root
    reports = {
        "cell54_synthetic_DDHHH_101_339": root / "reference_baseline_cell54_continuous_t3u3_101_339/full_report.json",
        "cell81_synthetic_DHHHH_101_339": root / "reference_baseline_cell81_continuous_t3u3_101_339/full_report.json",
        "cell55_historical_DHMMM_101_458": root / "cell55_rpt100_101_458_merged_analysis/full_report.json",
        "cell54_clean11d_DDHHH_101_500": root / "clean_cell_conditioned_11d_cell54_continuous_u0_101_500/full_report.json",
        "cell55_clean11d_DHMMM_421_500_chunk600": root / "clean_cell_conditioned_11d_cell55_continuous_u0_421_500_chunk600/full_report.json",
        "cell71_clean11d_DHDHD_407_500_chunk600_adaptive": root / "clean_cell_conditioned_11d_cell71_continuous_u0_407_500_chunk600_adaptive/full_report.json",
    }
    report_checks = []
    for label, path in reports.items():
        if path.is_file():
            report_checks.append(_check_report(path, label))
    # State-level fixed-k exposure ratios and stage growth in common windows
    driver_cases = [
        ("cell54_synthetic_DDHHH", 54, "DDHHH",
         [root / "reference_baseline_cell54_continuous_t3u3_101_339/states"],
         root / "reference_baseline_cell54_rpt100/continuation_tail/endpoint_checkpoint.json"),
        ("cell81_synthetic_DHHHH", 81, "DHHHH",
         [root / "reference_baseline_cell81_continuous_t3u3_101_339/states"],
         root / "reference_baseline_cell81_rpt100/continuation_tail/endpoint_checkpoint.json"),
        ("cell55_historical_DHMMM", 55, "DHMMM",
         [root / "cell55_rpt100_historical_continuous_t3u3_101_339/states",
          root / "cell55_rpt100_continuation_340_458"],
         Path("/home/zxsun/BetaBattery/results/MSCC/joule_mj1_cccv_stage_a_uniform_native/stage_a_cccv_18cells/cell_55/rpt_100/continuation_tail/endpoint_checkpoint.json")),
    ]
    clean_runs = {
        54: [root / "clean_cell_conditioned_11d_cell54_continuous_u0_101_500"],
        55: [
            root / "clean_cell_conditioned_11d_cell55_continuous_u0_101_500",
            root / "clean_cell_conditioned_11d_cell55_continuous_u0_421_500_chunk600",
        ],
        71: [
            root / "clean_cell_conditioned_11d_cell71_continuous_u0_101_500",
            root / "clean_cell_conditioned_11d_cell71_continuous_u0_243_500_chunk600",
            root / "clean_cell_conditioned_11d_cell71_continuous_u0_407_500_chunk600_adaptive",
        ],
    }
    for cell_id, label, protocol in ((54, "cell54_clean11d_DDHHH", "DDHHH"), (55, "cell55_clean11d_DHMMM", "DHMMM"), (71, "cell71_clean11d_DHDHD", "DHDHD")):
        driver_cases.append(
            (
                label,
                cell_id,
                protocol,
                clean_runs[cell_id],
                root / f"clean_cell_conditioned_11d_cell{cell_id}_rpt100/continuation_tail/endpoint_checkpoint.json",
            )
        )
    arm_names = ["u0_uniform_k0", "t1_twin_r1", "t2_twin_r4", "t3_twin_lambda3", "u3_uniform_lambda3"]
    driver_checks = []
    for label, cell_id, protocol, state_roots, checkpoint_path in driver_cases:
        checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8"))
        initial = float(checkpoint["mechanical_lam_increment_mol"])
        entry = {"label": label, "cell_id": cell_id, "protocol_history": protocol, "arms": {}}
        for arm in arm_names:
            dirs = []
            for base in state_roots:
                candidates = [base / "states" / arm, base / arm / "states" / arm]
                if base.name == "states":
                    candidates.append(base / arm)
                for candidate in candidates:
                    if candidate.is_dir() and candidate not in dirs:
                        dirs.append(candidate)
            if not dirs:
                continue
            history, meta = extract_mechanical_lam_history(
                dirs, cell_id=cell_id, initial_lam_mol=initial, start_cycle=100, reference_scale=1.0
            )
            cycles, damage = history.cumulative_damage()
            def at(c):
                mask = cycles <= c
                return float(damage[mask][-1]) if np.any(mask) else None
            entry["arms"][arm] = {
                "n_snapshots": meta["n_snapshots"],
                "first_cycle": meta["first_cycle"],
                "last_cycle": meta["last_cycle"],
                "fixed_k_exposure_mol_s": float(damage[-1]),
                "raw_lam_loss_mol": meta["raw_actual_lam_loss_sum_mol"],
                "branch_lam_rates_mol_per_s": meta["branch_lam_rates_mol_per_s"],
                "branch_weights": meta["branch_weights"],
                "exposure_at_101": at(101),
                "exposure_at_200": at(200),
                "exposure_at_242": at(242),
                "exposure_at_300": at(300),
                "exposure_at_400": at(400),
                "exposure_at_500": at(500),
                "mean_exposure_rate_101_200": (at(200) / 100.0 if at(200) is not None else None),
                "mean_exposure_rate_101_242": (at(242) / 142.0 if at(242) is not None else None),
                "mean_exposure_rate_201_242": (
                    (at(242) - at(200)) / 42.0 if at(242) is not None and at(200) is not None else None
                ),
            }
        if "u0_uniform_k0" in entry["arms"]:
            u0 = entry["arms"]["u0_uniform_k0"]["fixed_k_exposure_mol_s"]
            entry["ratios_vs_u0"] = {
                arm: entry["arms"][arm]["fixed_k_exposure_mol_s"] / u0 for arm in entry["arms"]
            }
            if "u3_uniform_lambda3" in entry["arms"] and "t3_twin_lambda3" in entry["arms"]:
                entry["ratio_t3_over_u3"] = (
                    entry["arms"]["t3_twin_lambda3"]["fixed_k_exposure_mol_s"]
                    / entry["arms"]["u3_uniform_lambda3"]["fixed_k_exposure_mol_s"]
                )
        driver_checks.append(entry)
    all_rates_positive = all(
        math.isfinite(float(rate)) and float(rate) > 0.0
        for entry in driver_checks
        for arm in entry["arms"].values()
        for rate in arm["branch_lam_rates_mol_per_s"]
    ) if driver_checks else False
    payload = {
        "schema_version": 1,
        "artifact_kind": "issue39_fixed_k_exposure_linearity_and_stage_validation",
        "all_branch_lam_rates_positive_finite": bool(all_rates_positive),
        "reference_start_cycle": 100,
        "pre_start_cycles_not_simulated": 100,
        "definitions": {
            "fixed_k_exposure": "Delta_E = sum_branch(Delta_lam_branch_mol / k_branch_s^-1); units mol.s",
            "interpretation_limit": "per-unit-k stress exposure integrated along the actual branch trajectory, not a hypothetical fixed-k0 counterfactual trajectory; path dependence under changed k is not inverted",
            "area_wetting_weight": "branch_lam_mol already includes accessible area/wetting fraction; summed once, no weight reapplication",
            "reference_start": "D=0 at RPT100 checkpoint before cycles101; cycles1-100 not simulated; no per-cell lifetime-max normalization",
        },
        "report_stage_checks": report_checks,
        "driver_checks": driver_checks,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    print(json.dumps({"status": "completed", "output": str(args.output)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
