#!/usr/bin/env python3
"""Evaluate Wave 4 Track 4B pure-dev mid-interval (K=20) probe runs."""

from __future__ import annotations

import json
import math
import statistics
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator

ROOT = Path("/home/zxsun/BetaBattery")
PROBE_DIR = ROOT / "results/CCCV/stage_a_wave4/mid_interval_assimilation_probe"
MANIFEST_PATH = PROBE_DIR / "probe_manifest.json"
SPLIT_PATH = ROOT / "configs/internal/sbi_0p1c_real_split.json"
OBS_ROOT = ROOT / "data/LG_MJ1/observations"
ANC_DIR = ROOT / "results/CCCV/stage_a_wave3/seven_d_pool_extended_dsei"

sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from scripts import joule_mj1_cccv_interval as cli
from identification_7d.cccv_interval_model import (
    EXTENDED_ANCHOR_D_SEI_LOG10,
    extended_dsei_log10_to_u,
)


ALLOWED_PURE_DEV_CELLS = frozenset({29, 47, 60, 69})


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _dev_roster_row(
    cell_id: int,
    start_rpt: int,
    end_rpt: int,
    dev_set: set[int],
    protocol_code: str | None,
) -> dict[str, Any]:
    assert cell_id in ALLOWED_PURE_DEV_CELLS and cell_id in dev_set, (
        f"Refusing non-pure-dev cell read: {cell_id}"
    )
    start_obs = _load_json(OBS_ROOT / f"cell_{cell_id}" / f"rpt_{start_rpt}" / "report.json")
    end_obs = _load_json(OBS_ROOT / f"cell_{cell_id}" / f"rpt_{end_rpt}" / "report.json")
    assert start_obs.get("status") == "encoded_not_inferred"
    assert end_obs.get("status") == "encoded_not_inferred"
    return {
        "cell_id": cell_id,
        "start_rpt_cycle": start_rpt,
        "end_rpt_cycle": end_rpt,
        "protocol_code": protocol_code,
        "start_observation": {
            "status": start_obs["status"],
            "endpoint_capacity_ah": float(start_obs["endpoint_capacity_ah"]),
        },
        "end_observation": {
            "status": end_obs["status"],
            "endpoint_capacity_ah": float(end_obs["endpoint_capacity_ah"]),
        },
    }


def _load_static_anchor_curves(
    anchor_prefix: str, cell_id: int, start_rpt: int, dev_set: set[int]
) -> dict[str, Any]:
    assert cell_id in ALLOWED_PURE_DEV_CELLS and cell_id in dev_set
    u_anc = np.asarray(
        [extended_dsei_log10_to_u(d) for d in EXTENDED_ANCHOR_D_SEI_LOG10],
        dtype=np.float64,
    )
    dq0_100_mah = []
    dq0_20_mah = []
    dq20_100_mah = []
    dq_rpt_mah = []
    for anc in range(6):
        rep = _load_json(
            ANC_DIR
            / f"{anchor_prefix}_cell_{cell_id}_rpt_{start_rpt}_anc_{anc}"
            / "cccv_interval_report.json"
        )
        probes = rep["capacity_probes"]
        q0 = float(probes[0]["capacity_ah"])
        q20 = float(probes[20]["capacity_ah"])
        q100 = float(probes[100]["capacity_ah"])
        dq0_20_mah.append((q0 - q20) * 1000.0)
        dq20_100_mah.append((q20 - q100) * 1000.0)
        dq0_100_mah.append((q0 - q100) * 1000.0)
        dq_rpt_mah.append(
            (float(rep["m1_gate"]["q_sim_ah"]) - float(rep["terminal_rpt"]["q_pred_end_ah"]))
            * 1000.0
        )
    dq0_100_arr = np.asarray(dq0_100_mah, dtype=np.float64)
    dq20_100_arr = np.asarray(dq20_100_mah, dtype=np.float64)
    dq_rpt_arr = np.asarray(dq_rpt_mah, dtype=np.float64)
    return {
        "anchor_d_sei_log10": list(EXTENDED_ANCHOR_D_SEI_LOG10),
        "anchor_u_ext": u_anc.tolist(),
        "anchor_dq_probe_0_20_mah": dq0_20_mah,
        "anchor_dq_probe_20_100_mah": dq20_100_mah,
        "anchor_dq_probe_0_100_mah": dq0_100_mah,
        "anchor_dq_rpt_total_mah": dq_rpt_mah,
        "_pchip_0_100": PchipInterpolator(u_anc, dq0_100_arr, extrapolate=True),
        "_cubic_0_100": CubicSpline(u_anc, dq0_100_arr, extrapolate=True),
        "_pchip_20_100": PchipInterpolator(u_anc, dq20_100_arr, extrapolate=True),
        "_cubic_20_100": CubicSpline(u_anc, dq20_100_arr, extrapolate=True),
        "_pchip_rpt": PchipInterpolator(u_anc, dq_rpt_arr, extrapolate=True),
        "_u_anc": u_anc,
        "_dq0_100": dq0_100_arr,
    }


def _cycle_conservation_details(cycles: list[Any], start_rpt: int) -> dict[str, Any]:
    li_by_offset: dict[int, float] = {}
    pv_by_offset: dict[int, float] = {}
    for c in cycles:
        if not isinstance(c, dict):
            continue
        cyc_num = int(c["cycle_number"])
        offset = cyc_num - start_rpt
        li = c.get("whole_cell_lithium_balance_residual_mol")
        if cli._finite_number(li):
            li_by_offset[offset] = abs(float(li))
        bu = c.get("boundary_update")
        diag = bu.get("diagnostics") if isinstance(bu, dict) else None
        pv = diag.get("physical_pore_volume_conservation_residual_m3") if isinstance(diag, dict) else None
        if cli._finite_number(pv):
            pv_by_offset[offset] = abs(float(pv))
    return {
        "cycles_checked": len(cycles),
        "cycle_20_li_residual_mol": li_by_offset.get(20),
        "cycle_21_li_residual_mol": li_by_offset.get(21),
        "max_li_residual_mol": max(li_by_offset.values()) if li_by_offset else None,
        "cycle_20_pore_volume_residual_m3": pv_by_offset.get(20),
        "cycle_21_pore_volume_residual_m3": pv_by_offset.get(21),
        "max_pore_volume_residual_m3": max(pv_by_offset.values()) if pv_by_offset else None,
    }


def _sacct_summary(job_id: str) -> dict[str, Any]:
    try:
        out = subprocess.check_output(
            [
                "sacct",
                "-j",
                job_id,
                "--parsable2",
                "--noheader",
                "-o",
                "JobID,State,ExitCode,Elapsed,NodeList",
            ],
            text=True,
        )
        rows = []
        for line in out.strip().splitlines():
            parts = line.split("|")
            if len(parts) < 5:
                continue
            jid = parts[0]
            if "." in jid:
                continue
            rows.append(
                {
                    "job_id": jid,
                    "state": parts[1],
                    "exit_code": parts[2],
                    "elapsed": parts[3],
                    "node": parts[4],
                }
            )
        return {
            "slurm_job_id": job_id,
            "task_count": len(rows),
            "completed_0_0_count": sum(
                1 for r in rows if r["state"] == "COMPLETED" and r["exit_code"] == "0:0"
            ),
            "tasks": rows,
        }
    except Exception as exc:
        return {"slurm_job_id": job_id, "error": f"{type(exc).__name__}: {exc}"}


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--job-id", type=str, default="59919")
    args = parser.parse_args()

    manifest = _load_json(MANIFEST_PATH)
    split = _load_json(SPLIT_PATH)["cell_ids"]
    dev_set = {int(c) for c in split["development"]}
    val_set = {int(c) for c in split["validation"]}
    test_set = {int(c) for c in split["test"]}

    static_cache: dict[tuple[str, int, int], dict[str, Any]] = {}
    rows: list[dict[str, Any]] = []
    cells_read: set[int] = set()

    for task in manifest["tasks"]:
        cid = int(task["cell_id"])
        start_rpt = int(task["start_rpt"])
        end_rpt = int(task["end_rpt"])
        prefix = str(task["anchor_prefix"])
        assert cid in ALLOWED_PURE_DEV_CELLS and cid in dev_set
        assert cid not in val_set and cid not in test_set
        cells_read.add(cid)

        key = (prefix, cid, start_rpt)
        if key not in static_cache:
            static_cache[key] = _load_static_anchor_curves(prefix, cid, start_rpt, dev_set)
        static = static_cache[key]

        out_dir = Path(task["output_dir"])
        report = _load_json(out_dir / "cccv_interval_report.json")
        handoff_k20 = _load_json(out_dir / "handoff_k20.json")
        cycles = report.get("cycle_records") or []
        proto = cycles[0].get("protocol_code") if cycles and isinstance(cycles[0], dict) else task["protocol_code"]
        roster_row = _dev_roster_row(cid, start_rpt, end_rpt, dev_set, proto)

        tol = report.get("conservation_tolerances", {})
        tol_mol = float(tol.get("lithium_mol", 0.0))
        tol_vol = float(tol.get("pore_volume_m3", 0.0))
        m1 = cli._raw_m1(report, roster_row, tol_mol)
        m2 = cli._raw_m2(report, start_rpt)
        m3 = cli._raw_m3(report, roster_row, end_rpt)
        cont_ok = bool(
            tol_mol > 0.0
            and tol_vol > 0.0
            and cli._continuous_conservation_pass(
                report, lithium_tolerance_mol=tol_mol, volume_tolerance_m3=tol_vol
            )
        )
        cons_detail = _cycle_conservation_details(cycles, start_rpt)

        caps = [float(x) for x in m2["capacities_ah"]]
        diffs_mah = [(caps[i + 1] - caps[i]) * 1000.0 for i in range(100)]
        dq_0_20_mah = (caps[0] - caps[20]) * 1000.0
        dq_20_100_mah = (caps[20] - caps[100]) * 1000.0
        dq_total_mah = (caps[0] - caps[100]) * 1000.0

        d_sei_20 = float(task["d_sei_20"])
        u_20 = extended_dsei_log10_to_u(d_sei_20)
        static_0_100_pchip = float(static["_pchip_0_100"](u_20))
        static_0_100_cubic = float(static["_cubic_0_100"](u_20))
        static_0_100_linear = float(np.interp(u_20, static["_u_anc"], static["_dq0_100"]))
        static_20_100_pchip = float(static["_pchip_20_100"](u_20))
        static_20_100_cubic = float(static["_cubic_20_100"](u_20))
        static_alpha_20_pchip = static_20_100_pchip / static_0_100_pchip

        alpha_20_empirical = dq_20_100_mah / static_0_100_pchip
        history_shift_20_100_mah = dq_20_100_mah - static_20_100_pchip
        ratio_to_static_20_100 = dq_20_100_mah / static_20_100_pchip

        d_sei_0 = float(report["stage1_d_sei_log10"])
        joint_pass = bool(
            report.get("status") == "completed"
            and m1.get("pass")
            and m2.get("pass")
            and m3.get("pass")
            and cont_ok
        )

        rows.append(
            {
                "run_id": task["run_id"],
                "arm": task["arm"],
                "cohort": task["cohort"],
                "cell_id": cid,
                "start_rpt_cycle": start_rpt,
                "end_rpt_cycle": end_rpt,
                "protocol_code": proto,
                "report_status": report.get("status"),
                "d_sei_0": d_sei_0,
                "d_sei_20": d_sei_20,
                "delta_d_sei_dex": d_sei_20 - d_sei_0,
                "stage1_outside_registered_prior": report.get("stage1_outside_registered_prior"),
                "stage2_outside_registered_prior": report.get("stage2_outside_registered_prior"),
                "handoff_invariants_all_ok": all(handoff_k20.get("invariants", {}).values()),
                "handoff_k20": handoff_k20,
                "m1": m1,
                "m2": {
                    "probe_count": m2["probe_count"],
                    "finite_101": m2["finite_101"],
                    "strict_monotonic_decrease": m2["strict_monotonic_decrease"],
                    "strict_monotone_steps": sum(1 for d in diffs_mah if d < 0.0),
                    "isolated": m2["isolated"],
                    "pass": m2["pass"],
                    "q0_ah": caps[0],
                    "q19_ah": caps[19],
                    "q20_ah": caps[20],
                    "q21_ah": caps[21],
                    "q100_ah": caps[100],
                    "q20_minus_q19_mah": diffs_mah[19],
                    "q21_minus_q20_mah": diffs_mah[20],
                    "max_step_diff_mah": max(diffs_mah),
                    "min_step_diff_mah": min(diffs_mah),
                },
                "m3": m3,
                "baseline_7dd_e100_mah": float(task["baseline_7dd_e100_mah"]),
                "continuous_conservation_pass": cont_ok,
                "conservation_details": cons_detail,
                "joint_pass": joint_pass,
                "dq_sim_0_20_mah": dq_0_20_mah,
                "dq_sim_20_100_mah": dq_20_100_mah,
                "dq_sim_total_mah": dq_total_mah,
                "static_curve_at_d_sei_20": {
                    "u_ext": u_20,
                    "dq_0_100_pchip_mah": static_0_100_pchip,
                    "dq_0_100_cubic_mah": static_0_100_cubic,
                    "dq_0_100_linear_mah": static_0_100_linear,
                    "dq_20_100_pchip_mah": static_20_100_pchip,
                    "dq_20_100_cubic_mah": static_20_100_cubic,
                    "static_alpha_20": static_alpha_20_pchip,
                },
                "alpha_20_empirical": alpha_20_empirical,
                "dq_20_100_minus_static_20_100_mah": history_shift_20_100_mah,
                "ratio_dq_20_100_over_static_20_100": ratio_to_static_20_100,
                "wall_time_s": report.get("wall_time_s"),
            }
        )

    # Check scaling law prediction error across runs
    alphas = [r["alpha_20_empirical"] for r in rows]
    alpha_mean = statistics.mean(alphas)
    for r in rows:
        # Law A: cell/D_sei-specific static ratio alpha_static(D_sei_20) * dQ_0_100_static(D_sei_20) = dQ_20_100_static(D_sei_20)
        pred_static_alpha = r["static_curve_at_d_sei_20"]["dq_20_100_pchip_mah"]
        # Law B: global empirical mean alpha_mean * dQ_0_100_static(D_sei_20)
        pred_global_alpha = alpha_mean * r["static_curve_at_d_sei_20"]["dq_0_100_pchip_mah"]
        r["scaling_law_static_alpha_pred_mah"] = pred_static_alpha
        r["scaling_law_static_alpha_err_mah"] = r["dq_sim_20_100_mah"] - pred_static_alpha
        r["scaling_law_global_mean_alpha_pred_mah"] = pred_global_alpha
        r["scaling_law_global_mean_alpha_err_mah"] = r["dq_sim_20_100_mah"] - pred_global_alpha

    sacct = _sacct_summary(args.job_id)
    max_li_all = max(r["conservation_details"]["max_li_residual_mol"] for r in rows)
    max_pv_all = max(r["conservation_details"]["max_pore_volume_residual_m3"] for r in rows)

    probe_report = {
        "status": "completed" if all(r["report_status"] == "completed" for r in rows) else "incomplete",
        "purpose": manifest["purpose"],
        "handoff_cycle_k": 20,
        "slurm": sacct,
        "dev_cells_only": True,
        "development_cells_read": sorted(cells_read),
        "validation_cells_read": 0,
        "test_cells_read": 0,
        "parameter_truth_available": False,
        "verdict_emitted": False,
        "exact_waveform_match": False,
        "aggregate": {
            "total_runs": len(rows),
            "completed_runs": sum(1 for r in rows if r["report_status"] == "completed"),
            "handoff_invariants_ok": sum(1 for r in rows if r["handoff_invariants_all_ok"]),
            "m1_pass": sum(1 for r in rows if r["m1"]["pass"]),
            "m2_pass": sum(1 for r in rows if r["m2"]["pass"]),
            "conservation_pass": sum(1 for r in rows if r["continuous_conservation_pass"]),
            "m3_pass_arm1": sum(
                1 for r in rows if r["arm"] == "arm1_calibration" and r["m3"]["pass"]
            ),
            "arm1_mae_e100_mah": statistics.mean(
                abs(r["m3"]["e100_mAh"]) for r in rows if r["arm"] == "arm1_calibration"
            ),
            "max_li_residual_mol": max_li_all,
            "max_pore_volume_residual_m3": max_pv_all,
            "alpha_20_empirical_mean": alpha_mean,
            "alpha_20_empirical_min": min(alphas),
            "alpha_20_empirical_max": max(alphas),
            "static_alpha_law_mae_mah": statistics.mean(
                abs(r["scaling_law_static_alpha_err_mah"]) for r in rows
            ),
            "static_alpha_law_max_abs_err_mah": max(
                abs(r["scaling_law_static_alpha_err_mah"]) for r in rows
            ),
            "global_alpha_law_mae_mah": statistics.mean(
                abs(r["scaling_law_global_mean_alpha_err_mah"]) for r in rows
            ),
            "global_alpha_law_max_abs_err_mah": max(
                abs(r["scaling_law_global_mean_alpha_err_mah"]) for r in rows
            ),
        },
        "runs": rows,
    }
    (PROBE_DIR / "probe_report.json").write_text(
        json.dumps(probe_report, indent=2) + "\n", encoding="utf-8"
    )

    lines = [
        "# Wave 4 Track 4B: 纯开发集区间中点（K=20）原生参数同化物理可行性探针",
        "",
        f"- Slurm JobID: `{args.job_id}` (`{sacct.get('completed_0_0_count')}/{sacct.get('task_count')} COMPLETED 0:0`)",
        "- 合规边界：`dev_cells_only=true, validation_cells_read=0, test_cells_read=0, parameter_truth_available=false, verdict_emitted=false, exact_waveform_match=false`",
        f"- 工程/物理/守恒汇总：M1 `{probe_report['aggregate']['m1_pass']}/8`、M2 101/101 严格单调 `{probe_report['aggregate']['m2_pass']}/8`、连续守恒 `{probe_report['aggregate']['conservation_pass']}/8`（800 圈最大 Li 残差 `{max_li_all:.3e} mol`，最大孔体积残差 `{max_pv_all:.3e} m^3`）、Handoff 不变量 `{probe_report['aggregate']['handoff_invariants_ok']}/8`",
        "",
        "## 1. M1 / M2 跨切换步 / M3 / 守恒逐路结果",
        "",
        "| Run | Arm | 协议 | D_sei_0 -> D_sei_20 | Δdex | M1 e0 (mAh) | M2 | Q[20]-Q[19] (mAh) | Q[21]-Q[20] (mAh) | cyc20/21 Li残差 (mol) | max Li残差 (mol) | max 孔体积残差 (m³) | e100 (mAh) | 7D-D基线 e100 |",
        "| --- | --- | --- | --- | ---: | ---: | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: |",
    ]
    for r in rows:
        cd = r["conservation_details"]
        li20 = cd["cycle_20_li_residual_mol"]
        li21 = cd["cycle_21_li_residual_mol"]
        lines.append(
            f"| {r['run_id']} | {r['arm']} | {r['protocol_code']} | "
            f"{r['d_sei_0']:.3f} -> {r['d_sei_20']:.3f} | {r['delta_d_sei_dex']:+.3f} | "
            f"{r['m1']['e0_mAh']:+.2f} ({r['m1']['pass']}) | {r['m2']['strict_monotone_steps']}/100 ({r['m2']['pass']}) | "
            f"{r['m2']['q20_minus_q19_mah']:+.4f} | {r['m2']['q21_minus_q20_mah']:+.4f} | "
            f"{li20:.2e} / {li21:.2e} | {cd['max_li_residual_mol']:.2e} | {cd['max_pore_volume_residual_m3']:.1e} | "
            f"{r['m3']['e100_mAh']:+.2f} | {r['baseline_7dd_e100_mah']:+.2f} |"
        )

    lines.extend([
        "",
        "## 2. 容量衰减拆解与残余区间标度律（K=20）",
        "",
        f"- 经验标度比 `alpha_20 = dQ_sim_20_100 / dQ_sim_0_100_static(D_sei_20)`：均值 `{alpha_mean:.4f}`，范围 `[{min(alphas):.4f}, {max(alphas):.4f}]`",
        f"- 静态局部标度预测 `alpha_static(D_sei_20) * dQ_0_100_static(D_sei_20)`（即 `dQ_20_100_static(D_sei_20)`）vs 实际 `dQ_sim_20_100`：MAE `{probe_report['aggregate']['static_alpha_law_mae_mah']:.3f} mAh`，最大绝对误差 `{probe_report['aggregate']['static_alpha_law_max_abs_err_mah']:.3f} mAh`",
        f"- 全局均值标度预测 `alpha_mean * dQ_0_100_static(D_sei_20)` vs 实际 `dQ_sim_20_100`：MAE `{probe_report['aggregate']['global_alpha_law_mae_mah']:.3f} mAh`，最大绝对误差 `{probe_report['aggregate']['global_alpha_law_max_abs_err_mah']:.3f} mAh`",
        "",
        "| Run | dQ_0_20 (mAh) | dQ_20_100 (mAh) | dQ_total (mAh) | dQ_0_100_static(D_20) | dQ_20_100_static(D_20) | alpha_20 | alpha_static | 实际-静态20_100 (mAh) | 全局alpha均值误差 (mAh) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for r in rows:
        sc = r["static_curve_at_d_sei_20"]
        lines.append(
            f"| {r['run_id']} | {r['dq_sim_0_20_mah']:.3f} | {r['dq_sim_20_100_mah']:.3f} | "
            f"{r['dq_sim_total_mah']:.3f} | {sc['dq_0_100_pchip_mah']:.3f} | {sc['dq_20_100_pchip_mah']:.3f} | "
            f"{r['alpha_20_empirical']:.4f} | {sc['static_alpha_20']:.4f} | "
            f"{r['scaling_law_static_alpha_err_mah']:+.3f} | {r['scaling_law_global_mean_alpha_err_mah']:+.3f} |"
        )

    (PROBE_DIR / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
