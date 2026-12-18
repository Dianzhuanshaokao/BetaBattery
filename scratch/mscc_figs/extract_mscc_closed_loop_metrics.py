#!/usr/bin/env python
"""Extract verified closed-loop metrics and native 188D/SVD-4 OOD coordinates.

Reads only completed on-disk outputs in ``results/mscc-*`` and the frozen
``endpoint_sbi_multi_rpt_deepened`` estimator spec; performs zero new P2D runs
and emits Origin-ready CSVs + structured summary JSON under
``results/mscc-engine-visualization/``.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

from identification_11d.endpoint_condition import (
    EndpointConditionProjector,
    EndpointConditionScaler,
    extract_endpoint_native_condition,
)
from identification_7d.mscc_closed_loop import _default_native_context_loader


ROOT = Path(__file__).resolve().parents[2]
RESULTS_MSCC = ROOT / "results"
OUT_DIR = RESULTS_MSCC / "mscc-engine-visualization"
SPEC_PATH = ROOT / "model" / "11D" / "endpoint_sbi_multi_rpt_deepened" / "estimator_spec.json"
SPLIT_CONFIG_PATH = ROOT / "configs" / "joule_mj1_endpoint_sbi_shared.json"

PRIOR_SEI_DIFF_MEAN_LOG10 = -18.33364310373039
PRIOR_SEI_DIFF_STD_LOG10 = 0.6232
PRIOR_SEI_VMOL_MEAN_LOG10 = -4.24073160112481
CELL8_ANCHOR_TARGET_SEI_LOG10 = [-17.65, -4.18]


def _qv_v_rmse_mv(qv_a: Any, qv_b: Any) -> float | None:
    if qv_a is None or qv_b is None:
        return None
    arr_a = np.asarray(qv_a, dtype=np.float64)
    arr_b = np.asarray(qv_b, dtype=np.float64)
    if arr_a.shape != arr_b.shape or arr_a.ndim != 2 or arr_a.shape[1] < 2:
        return None
    return float(1000.0 * np.sqrt(np.mean(np.square(1.7 * (arr_a[:, 1] - arr_b[:, 1])))))


def _resolve_checkpoint_condition_metrics(
    ckpt_path: Path,
    *,
    scaler: EndpointConditionScaler,
    proj: EndpointConditionProjector,
    tp_idx: int,
) -> dict[str, Any]:
    if not ckpt_path.is_file():
        return {"supported": False, "reason": "missing_checkpoint"}
    ctx = _default_native_context_loader(ckpt_path)
    try:
        cond = extract_endpoint_native_condition(
            ctx,
            allowed_source_phases=scaler.allowed_source_phases,
            allow_any_full_charge_cycle=True,
        )
        raw = np.asarray(cond.values, dtype=np.float64)
        z_vec = np.asarray(scaler.transform(cond), dtype=np.float64)
        svd4 = np.asarray(proj.transform(cond), dtype=np.float64)
    except Exception as exc:
        return {
            "supported": False,
            "reason": str(exc),
            "source_phase": ctx.source_phase,
            "rpt_cycle": int(ctx.rpt_cycle),
            "model_time_s": float(ctx.model_time_s),
        }
    return {
        "supported": True,
        "source_phase": str(ctx.source_phase),
        "rpt_cycle": int(ctx.rpt_cycle),
        "model_time_s": float(ctx.model_time_s),
        "throughput_ah": float(raw[tp_idx]),
        "throughput_z": float(z_vec[tp_idx]),
        "max_abs_z": float(np.max(np.abs(z_vec))),
        "svd1": float(svd4[0]),
        "svd2": float(svd4[1]),
        "svd3": float(svd4[2]),
        "svd4": float(svd4[3]),
    }


def _collect_mdh_native_manifold(
    scaler: EndpointConditionScaler,
    proj: EndpointConditionProjector,
    tp_idx: int,
) -> list[dict[str, Any]]:
    split_cfg = json.loads(SPLIT_CONFIG_PATH.read_text(encoding="utf-8"))
    groups = split_cfg.get("cell_groups", {})
    split_by_cell: dict[int, str] = {}
    for split_name in ("train", "validation", "test"):
        for cid in groups.get(split_name, []):
            split_by_cell[int(cid)] = str(split_name)

    native_root = RESULTS_MSCC / "mscc-endpoint-shared-native"
    entries: list[tuple[int, int, Path]] = []
    for cell_dir in sorted(native_root.glob("cell_*")):
        p = cell_dir / "interval" / "endpoint_full_charge" / "endpoint_checkpoint.json"
        if p.is_file():
            entries.append((int(cell_dir.name.split("_")[1]), 200, p))
    for rpt_cycle, folder in ((300, "rpt_300"), (400, "rpt_400")):
        for cell_dir in sorted((native_root / "multi_rpt" / folder).glob("cell_*")):
            p = cell_dir / "interval" / "endpoint_full_charge" / "endpoint_checkpoint.json"
            if p.is_file():
                entries.append((int(cell_dir.name.split("_")[1]), rpt_cycle, p))

    rows: list[dict[str, Any]] = []
    for cid, rpt_cycle, p in sorted(entries, key=lambda x: (x[1], x[0])):
        metrics = _resolve_checkpoint_condition_metrics(p, scaler=scaler, proj=proj, tp_idx=tp_idx)
        if not metrics.get("supported"):
            raise RuntimeError(f"Expected supported native M/D/H endpoint at {p}: {metrics}")
        rows.append(
            {
                "series_kind": "mdh_training_manifold",
                "run_id": f"mdh_{split_by_cell.get(cid, 'unknown')}",
                "cell_id": cid,
                "split_group": split_by_cell.get(cid, "unknown"),
                "rpt_cycle": rpt_cycle,
                "source_phase": metrics["source_phase"],
                "init_mode": "M_D_H_native",
                "eleven_d_source": "conditional_sbi_pool",
                "proposal_valid_fraction": "",
                "fallback_triggered": False,
                "throughput_ah": metrics["throughput_ah"],
                "throughput_z": metrics["throughput_z"],
                "max_abs_z": metrics["max_abs_z"],
                "svd1": metrics["svd1"],
                "svd2": metrics["svd2"],
                "svd3": metrics["svd3"],
                "svd4": metrics["svd4"],
            }
        )
    return rows


def _extract_closed_loop_runs(
    scaler: EndpointConditionScaler,
    proj: EndpointConditionProjector,
    tp_idx: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    c20_gap_doc = json.loads(
        (RESULTS_MSCC / "closed_loop_cell20_capacity_comparison" / "capacity_gap_comparison_summary.json").read_text(
            encoding="utf-8"
        )
    )
    c20_runs_by_name = {item["run_name"]: item for item in c20_gap_doc["runs"]}

    run_specs = [
        ("cell_8_rpt200_pm50", RESULTS_MSCC / "closed_loop_cell8_rpt200_400_pm50", "p2d_anchor_nominal_rpt"),
        ("cell_20_start100", RESULTS_MSCC / "closed_loop_cell20_rpt100_500_hw", "hardware_0p1c"),
        ("cell_20_start200", RESULTS_MSCC / "closed_loop_cell20_rpt200_500_hw", "hardware_0p1c"),
        ("cell_20_start300", RESULTS_MSCC / "closed_loop_cell20_rpt300_500_hw", "hardware_0p1c"),
        ("cell_20_start400", RESULTS_MSCC / "closed_loop_cell20_rpt400_500_hw", "hardware_0p1c"),
    ]

    interval_rows: list[dict[str, Any]] = []
    manifold_traj_rows: list[dict[str, Any]] = []

    for run_id, run_dir, expected_obs_src in run_specs:
        summary = json.loads((run_dir / "closed_loop_summary.json").read_text(encoding="utf-8"))
        cid = int(summary["cell_id"])
        assert summary["observation_qv_source"] == expected_obs_src

        # Record initial RPT200 native checkpoint for cell_8 if applicable.
        init_ckpt_raw = summary.get("initial_checkpoint_path")
        init_11d = summary["initial_eleven_d"]
        init_vf = (init_11d.get("rejection_report") or {}).get("proposal_region_valid_fraction")
        if init_vf is None and summary["intervals"]:
            init_vf = (summary["intervals"][0]["eleven_d_before"].get("rejection_report") or {}).get(
                "proposal_region_valid_fraction"
            )
        if init_ckpt_raw:
            init_metrics = _resolve_checkpoint_condition_metrics(
                Path(init_ckpt_raw), scaler=scaler, proj=proj, tp_idx=tp_idx
            )
            if init_metrics.get("supported"):
                manifold_traj_rows.append(
                    {
                        "series_kind": "closed_loop_trajectory",
                        "run_id": run_id,
                        "cell_id": cid,
                        "split_group": "train_mode_a_anchor",
                        "rpt_cycle": int(summary["rpt_cycles"][0]),
                        "source_phase": init_metrics["source_phase"],
                        "init_mode": "Mode A (native)",
                        "eleven_d_source": init_11d.get("eleven_d_source"),
                        "proposal_valid_fraction": "" if init_vf is None else float(init_vf),
                        "fallback_triggered": False,
                        "throughput_ah": init_metrics["throughput_ah"],
                        "throughput_z": init_metrics["throughput_z"],
                        "max_abs_z": init_metrics["max_abs_z"],
                        "svd1": init_metrics["svd1"],
                        "svd2": init_metrics["svd2"],
                        "svd3": init_metrics["svd3"],
                        "svd4": init_metrics["svd4"],
                    }
                )

        c20_pts_by_rpt = {}
        if run_dir.name in c20_runs_by_name:
            for pt in c20_runs_by_name[run_dir.name]["points"]:
                if pt["role"] == "endpoint_rpt":
                    c20_pts_by_rpt[int(pt["rpt_cycle"])] = pt

        for idx, iv in enumerate(summary["intervals"]):
            s_rpt, e_rpt = int(iv["interval"][0]), int(iv["interval"][1])
            e_before = iv["eleven_d_before"]
            e_after = iv["eleven_d_after_reidentified"]
            tw = iv["twin_nominal_forward"]
            ta = iv["track_a_update"]

            if expected_obs_src == "p2d_anchor_nominal_rpt":
                iv_name = f"interval_{s_rpt}_{e_rpt}"
                anchor_nr = json.loads(
                    (run_dir / "p2d_anchor" / iv_name / "terminal_nominal_rpt.json").read_text(encoding="utf-8")
                )
                twin_nr = json.loads(
                    (run_dir / "twin" / iv_name / "nominal_forward" / "terminal_nominal_rpt.json").read_text(
                        encoding="utf-8"
                    )
                )
                ref_cap = float(anchor_nr["discharge_capacity_ah"])
                twin_cap = float(twin_nr["discharge_capacity_ah"])
                qv_rmse_mv = _qv_v_rmse_mv(
                    anchor_nr["qv_summary"]["model_encoded_qv"],
                    twin_nr["qv_summary"]["model_encoded_qv"],
                )
                action_vec = [1.0, 1.0, 1.0, 0.75]
                end_ckpt = (
                    run_dir / "twin" / iv_name / "nominal_forward" / "endpoint_full_charge" / "endpoint_checkpoint.json"
                )
            else:
                pt = c20_pts_by_rpt[e_rpt]
                ref_cap = float(pt["real_capacity_ah"])
                twin_cap = float(pt["sim_twin_capacity_ah"])
                qv_rmse_mv = float(pt["voltage_rmse_mv"])
                cont = json.loads(
                    (run_dir / "twin" / f"interval_{s_rpt}_{e_rpt}" / "nominal_forward" / "continuation_summary.json").read_text(
                        encoding="utf-8"
                    )
                )
                action_vec = list(cont["action_schedule"][0])
                end_ckpt = (
                    run_dir
                    / "twin"
                    / f"interval_{s_rpt}_{e_rpt}"
                    / "nominal_forward"
                    / f"rpt_{e_rpt}_checkpoint"
                    / "endpoint_checkpoint.json"
                )

            ckpt_metrics = _resolve_checkpoint_condition_metrics(
                end_ckpt, scaler=scaler, proj=proj, tp_idx=tp_idx
            )
            vf_after = (e_after.get("rejection_report") or {}).get("proposal_region_valid_fraction")
            sei_q = ta.get("exact_weighted_sei_quantiles") or {}
            sei_mean = ta["exact_weighted_sei_mean"]
            sei_std = ta["exact_weighted_sei_std"]
            ratios = ta["posterior_prior_std_ratio"]
            gap_ah = twin_cap - ref_cap
            fallback_triggered = e_after.get("eleven_d_source") == "snapshot_0p1c"

            if ckpt_metrics.get("supported"):
                manifold_traj_rows.append(
                    {
                        "series_kind": "closed_loop_trajectory",
                        "run_id": run_id,
                        "cell_id": cid,
                        "split_group": "p2d_anchor" if cid == 8 else "hardware_0p1c",
                        "rpt_cycle": e_rpt,
                        "source_phase": ckpt_metrics["source_phase"],
                        "init_mode": "Mode A (native)" if idx > 0 or cid == 8 else "Mode B->A",
                        "eleven_d_source": e_after.get("eleven_d_source"),
                        "proposal_valid_fraction": "" if vf_after is None else float(vf_after),
                        "fallback_triggered": bool(fallback_triggered),
                        "throughput_ah": ckpt_metrics["throughput_ah"],
                        "throughput_z": ckpt_metrics["throughput_z"],
                        "max_abs_z": ckpt_metrics["max_abs_z"],
                        "svd1": ckpt_metrics["svd1"],
                        "svd2": ckpt_metrics["svd2"],
                        "svd3": ckpt_metrics["svd3"],
                        "svd4": ckpt_metrics["svd4"],
                    }
                )

            d_q05 = (sei_q.get("sei_lithium_diffusivity") or {}).get("q05")
            d_q95 = (sei_q.get("sei_lithium_diffusivity") or {}).get("q95")
            v_q05 = (sei_q.get("inner_outer_sei_partial_molar_volume") or {}).get("q05")
            v_q95 = (sei_q.get("inner_outer_sei_partial_molar_volume") or {}).get("q95")

            interval_rows.append(
                {
                    "run_id": run_id,
                    "cell_id": cid,
                    "obs_source": expected_obs_src,
                    "interval_index": idx,
                    "start_rpt_cycle": s_rpt,
                    "end_rpt_cycle": e_rpt,
                    "interval_label": f"RPT{s_rpt}->{e_rpt}",
                    "init_11d_source": e_before.get("eleven_d_source"),
                    "end_11d_source": e_after.get("eleven_d_source"),
                    "fallback_triggered": bool(fallback_triggered),
                    "action_c1_c4": json.dumps(action_vec),
                    "ref_end_capacity_ah": ref_cap,
                    "twin_end_capacity_ah": twin_cap,
                    "delta_q_ah": gap_ah,
                    "delta_q_mah": 1000.0 * gap_ah,
                    "abs_delta_q_mah": 1000.0 * abs(gap_ah),
                    "rel_error_pct": 100.0 * gap_ah / ref_cap,
                    "qv_rmse_mv": qv_rmse_mv,
                    "track_a_ess": float(ta["ess"]),
                    "track_a_did_resample": bool(ta["did_resample"]),
                    "sei_d_mean_log10": float(sei_mean[0]),
                    "sei_d_std_log10": float(sei_std[0]),
                    "sei_d_q05_log10": "" if d_q05 is None else float(d_q05),
                    "sei_d_q95_log10": "" if d_q95 is None else float(d_q95),
                    "sei_d_std_ratio": float(ratios[0]),
                    "sei_v_mean_log10": float(sei_mean[1]),
                    "sei_v_std_log10": float(sei_std[1]),
                    "sei_v_q05_log10": "" if v_q05 is None else float(v_q05),
                    "sei_v_q95_log10": "" if v_q95 is None else float(v_q95),
                    "sei_v_std_ratio": float(ratios[1]),
                    "end_proposal_valid_fraction": "" if vf_after is None else float(vf_after),
                    "end_throughput_ah": ckpt_metrics.get("throughput_ah", ""),
                    "end_throughput_z": ckpt_metrics.get("throughput_z", ""),
                    "end_max_abs_z": ckpt_metrics.get("max_abs_z", ""),
                    "end_svd1": ckpt_metrics.get("svd1", ""),
                    "end_svd2": ckpt_metrics.get("svd2", ""),
                    "end_svd3": ckpt_metrics.get("svd3", ""),
                    "end_svd4": ckpt_metrics.get("svd4", ""),
                    "end_condition_supported": bool(ckpt_metrics.get("supported", False)),
                    "end_condition_unsupported_reason": ckpt_metrics.get("reason", ""),
                }
            )
    return interval_rows, manifold_traj_rows


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    spec = json.loads(SPEC_PATH.read_text(encoding="utf-8"))
    scaler = EndpointConditionScaler.from_dict(spec["condition_scaler"])
    proj = EndpointConditionProjector.from_dict(spec["condition_projector"])
    tp_idx = next(i for i, n in enumerate(scaler.field_names) if "Throughput" in n)

    mdh_rows = _collect_mdh_native_manifold(scaler, proj, tp_idx)
    interval_rows, traj_rows = _extract_closed_loop_runs(scaler, proj, tp_idx)
    all_manifold_rows = mdh_rows + traj_rows

    iv_csv = OUT_DIR / "mscc_closed_loop_intervals_origin.csv"
    with iv_csv.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(interval_rows[0]))
        writer.writeheader()
        writer.writerows(interval_rows)

    man_csv = OUT_DIR / "mscc_endpoint_manifold_origin.csv"
    with man_csv.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(all_manifold_rows[0]))
        writer.writeheader()
        writer.writerows(all_manifold_rows)

    mdh_tp = np.asarray([float(r["throughput_ah"]) for r in mdh_rows], dtype=np.float64)
    summary_payload = {
        "schema_version": 1,
        "purpose": "mscc_engine_closed_loop_visualization_source_summary",
        "source_runs": [
            "results/mscc-closed-loop-cell8-rpt200-400-pm50",
            "results/mscc-closed-loop-cell20-rpt100-500-hw",
            "results/mscc-closed-loop-cell20-rpt200-500-hw",
            "results/mscc-closed-loop-cell20-rpt300-500-hw",
            "results/mscc-closed-loop-cell20-rpt400-500-hw",
            "results/mscc-endpoint-shared-native",
        ],
        "n_intervals": len(interval_rows),
        "n_mdh_native_endpoints": len(mdh_rows),
        "n_closed_loop_supported_endpoints": len(traj_rows),
        "training_throughput_mean_ah": float(scaler.mean[tp_idx]),
        "training_throughput_std_ah": float(scaler.std[tp_idx]),
        "mdh_throughput_min_ah": float(mdh_tp.min()),
        "mdh_throughput_median_ah": float(np.median(mdh_tp)),
        "mdh_throughput_max_ah": float(mdh_tp.max()),
        "prior_sei_diffusivity_mean_log10": PRIOR_SEI_DIFF_MEAN_LOG10,
        "prior_sei_diffusivity_std_log10": PRIOR_SEI_DIFF_STD_LOG10,
        "prior_sei_molar_vol_mean_log10": PRIOR_SEI_VMOL_MEAN_LOG10,
        "cell8_anchor_target_sei_log10": CELL8_ANCHOR_TARGET_SEI_LOG10,
        "limitations": {
            "parameter_truth_available": False,
            "verdict_emitted": False,
            "scientific_acceptance": False,
            "noise_calibrated_from_hardware": False,
            "noise_scales_version": "uncalibrated_fisher_ruler_fallback",
            "track_b_status": "frozen",
            "source_matched": False,
        },
    }
    (OUT_DIR / "mscc_closed_loop_viz_summary.json").write_text(
        json.dumps(summary_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Wrote {len(interval_rows)} interval rows -> {iv_csv}")
    print(f"Wrote {len(all_manifold_rows)} manifold rows -> {man_csv}")


if __name__ == "__main__":
    main()
