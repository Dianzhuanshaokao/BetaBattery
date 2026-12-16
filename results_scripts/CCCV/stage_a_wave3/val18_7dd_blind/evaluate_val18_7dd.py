#!/usr/bin/env python3
"""Evaluate Scheme 3A 18-interval prospective validation of frozen 7D-D (val6 + val_new12, test 0/48 sealed) + 3-way 7D-D vs 7D-C vs 7D-B."""

from __future__ import annotations

import json
import math
import statistics
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path("/home/zxsun/BetaBattery")
OUT_ROOT = ROOT / "results/CCCV/stage_a_wave3/val18_7dd_blind"
MANIFEST_PATH = OUT_ROOT / "val18_7dd_sealed_manifest.json"
ROSTER_PATH = ROOT / "results/MSCC/joule_mj1_stage_a_closed_loop/roster.json"
SPLIT_PATH = ROOT / "configs/internal/sbi_0p1c_real_split.json"
PHASE4_SUMMARY_PATH = ROOT / "results/CCCV/stage_a_7dc_closed_loop/phase4_head_to_head_summary.json"
DEV_7DD_SUMMARY_PATH = ROOT / "results/CCCV/stage_a_wave3/dev_7dd_closed_loop/dev_7dd_closed_loop_summary.json"

sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))
from scripts import joule_mj1_cccv_interval as cli


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _extract_cycle_residuals(cycles: list[Any]) -> tuple[float | None, float | None]:
    li_vals: list[float] = []
    vol_vals: list[float] = []
    for c in cycles:
        if not isinstance(c, dict):
            continue
        li = c.get("whole_cell_lithium_balance_residual_mol")
        if cli._finite_number(li):
            li_vals.append(abs(float(li)))
        bu = c.get("boundary_update")
        diag = bu.get("diagnostics") if isinstance(bu, dict) else None
        pv = diag.get("physical_pore_volume_conservation_residual_m3") if isinstance(diag, dict) else None
        if cli._finite_number(pv):
            vol_vals.append(abs(float(pv)))
    return (max(li_vals) if li_vals else None), (max(vol_vals) if vol_vals else None)


def _score_one(task: dict[str, Any], roster_row: dict[str, Any]) -> dict[str, Any]:
    out_dir = Path(task["output_dir"])
    rep_path = out_dir / "cccv_interval_report.json"
    man_path = out_dir / "run_manifest.json"
    if not rep_path.is_file():
        return {
            "cohort": task["cohort"],
            "cell_id": int(task["cell_id"]),
            "start_rpt_cycle": int(task["start_rpt"]),
            "end_rpt_cycle": int(task["end_rpt"]),
            "report_status": "missing_report",
            "m1": {"pass": False},
            "m2": {"pass": False},
            "m3": {"pass": False},
            "continuous_conservation_checks_passed": False,
            "joint_pass": False,
        }
    report = _load_json(rep_path)
    manifest = _load_json(man_path) if man_path.is_file() else {}
    tol = report.get("conservation_tolerances", {})
    tol_mol = float(tol.get("lithium_mol", 0.0)) if isinstance(tol, dict) and cli._finite_number(tol.get("lithium_mol")) else 0.0
    tol_vol = float(tol.get("pore_volume_m3", 0.0)) if isinstance(tol, dict) and cli._finite_number(tol.get("pore_volume_m3")) else 0.0
    m1 = cli._raw_m1(report, roster_row, tol_mol)
    m2 = cli._raw_m2(report, int(task["start_rpt"]))
    m3 = cli._raw_m3(report, roster_row, int(task["end_rpt"]))
    cont_ok = bool(
        tol_mol > 0.0
        and tol_vol > 0.0
        and cli._continuous_conservation_pass(report, lithium_tolerance_mol=tol_mol, volume_tolerance_m3=tol_vol)
    )
    initial = report.get("initial_post_rpt")
    initial_complete = isinstance(initial, dict) and initial.get("full_rpt_protocol_complete") is True
    joint = bool(
        report.get("status") == "completed"
        and report.get("m1_only") is not True
        and report.get("is_counterfactual") is not True
        and report.get("protocol_mode") in (None, "nominal_cccv")
        and initial_complete
        and bool(m1.get("pass"))
        and bool(m2.get("pass"))
        and bool(m3.get("pass"))
        and cont_ok
    )
    cycles = report.get("cycle_records") or []
    sd_src = report.get("seven_d_source") or manifest.get("seven_d_source") or {}
    pred = sd_src.get("prediction") if isinstance(sd_src, dict) and isinstance(sd_src.get("prediction"), dict) else (sd_src if isinstance(sd_src, dict) else {})
    max_li_res, max_vol_res = _extract_cycle_residuals(cycles)
    return {
        "cohort": task["cohort"],
        "cell_id": int(task["cell_id"]),
        "start_rpt_cycle": int(task["start_rpt"]),
        "end_rpt_cycle": int(task["end_rpt"]),
        "protocol_code": roster_row.get("protocol_code"),
        "report_status": report.get("status"),
        "m1": m1,
        "m2": m2,
        "m3": m3,
        "continuous_conservation_checks_passed": cont_ok,
        "cycle_count": len(cycles),
        "max_li_residual_mol": max_li_res,
        "max_pore_volume_residual_m3": max_vol_res,
        "joint_pass": joint,
        "d_sei_log10": pred.get("d_sei_log10"),
        "u_raw": pred.get("u_raw"),
        "u_clamped": pred.get("u_clamped"),
        "saturated": pred.get("saturated"),
        "outside_registered_li2025_prior": report.get("outside_registered_li2025_prior"),
        "allow_extended_7d_prior": report.get("allow_extended_7d_prior"),
        "wall_time_s": report.get("wall_time_s"),
    }


def _agg(rows: list[dict[str, Any]]) -> dict[str, Any]:
    e0 = [abs(r["m1"]["e0_mAh"]) for r in rows if r["m1"].get("e0_mAh") is not None]
    e100 = [abs(r["m3"]["e100_mAh"]) for r in rows if r["m3"].get("e100_mAh") is not None]
    e100_s = [r["m3"]["e100_mAh"] for r in rows if r["m3"].get("e100_mAh") is not None]
    li_res = [r["max_li_residual_mol"] for r in rows if r.get("max_li_residual_mol") is not None]
    vol_res = [r["max_pore_volume_residual_m3"] for r in rows if r.get("max_pore_volume_residual_m3") is not None]
    return {
        "interval_count": len(rows),
        "completed_count": sum(1 for r in rows if r.get("report_status") == "completed"),
        "m1_pass_count": sum(1 for r in rows if r["m1"].get("pass")),
        "m2_pass_count": sum(1 for r in rows if r["m2"].get("pass")),
        "m3_pass_count": sum(1 for r in rows if r["m3"].get("pass")),
        "conservation_pass_count": sum(1 for r in rows if r.get("continuous_conservation_checks_passed")),
        "joint_pass_count": sum(1 for r in rows if r.get("joint_pass")),
        "saturated_count": sum(1 for r in rows if r.get("saturated") is True),
        "outside_registered_prior_count": sum(1 for r in rows if r.get("outside_registered_li2025_prior") is True),
        "m1_max_abs_mAh": round(max(e0), 4) if e0 else None,
        "m3_mae_mAh": round(statistics.mean(e100), 4) if e100 else None,
        "m3_median_abs_mAh": round(statistics.median(e100), 4) if e100 else None,
        "m3_max_abs_mAh": round(max(e100), 4) if e100 else None,
        "m3_rmse_mAh": round(math.sqrt(statistics.mean(x * x for x in e100_s)), 4) if e100_s else None,
        "m3_lt_5mAh_count": sum(1 for x in e100 if x < 5.0),
        "m3_lt_10mAh_count": sum(1 for x in e100 if x < 10.0),
        "total_cycles_checked": sum(int(r.get("cycle_count") or 0) for r in rows),
        "max_li_residual_mol": max(li_res) if li_res else None,
        "max_pore_volume_residual_m3": max(vol_res) if vol_res else None,
    }


def main() -> None:
    manifest = _load_json(MANIFEST_PATH)
    roster = _load_json(ROSTER_PATH)
    roster_map = {
        (int(r["cell_id"]), int(r["start_rpt_cycle"]), int(r["end_rpt_cycle"])): r
        for r in roster["intervals"]
    }
    split = _load_json(SPLIT_PATH)["cell_ids"]
    val_set = {int(c) for c in split["validation"]}
    test_set = {int(c) for c in split["test"]}

    # Official verify CLI on val18_7dd_blind/intervals (verifies test 0/48 seal + val6 gate)
    verify_proc = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/joule_mj1_cccv_interval.py"),
            "verify",
            "--roster",
            str(ROSTER_PATH),
            "--reports-dir",
            str(OUT_ROOT / "intervals"),
            "--split",
            str(SPLIT_PATH),
        ],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    (OUT_ROOT / "verify_val18_7dd_raw_stdout.txt").write_text(verify_proc.stdout, encoding="utf-8")
    verify_json = json.loads(verify_proc.stdout) if verify_proc.stdout.strip() else {"error": verify_proc.stderr}
    (OUT_ROOT / "verify_val18_7dd_summary.json").write_text(json.dumps(verify_json, indent=2) + "\n", encoding="utf-8")

    rows = []
    for task in manifest["tasks"]:
        cid = int(task["cell_id"])
        assert cid in val_set and cid not in test_set, f"Invalid cell for Scheme 3A: {cid}"
        rrow = roster_map[(cid, int(task["start_rpt"]), int(task["end_rpt"]))]
        rows.append(_score_one(task, rrow))

    val6_rows = [r for r in rows if r["cohort"] == "val6"]
    val_new12_rows = [r for r in rows if r["cohort"] == "val_new12"]

    # Load 7D-D p1_6 (from 59871/59897) + Phase 4 7D-C and 7D-B baselines for 3-way table
    dev_7dd = _load_json(DEV_7DD_SUMMARY_PATH)
    p1_7dd_rows = [r for r in dev_7dd["intervals"] if r["cohort"] == "p1_6"]
    p4 = _load_json(PHASE4_SUMMARY_PATH)

    summary = {
        "status": "evaluated",
        "git_commit": manifest["git_commit"],
        "model_7dd_sha256": manifest["model_7dd_sha256"],
        "test_split_sealed_zero_reports": verify_json.get("test_split", {}).get("zero_forward_reports"),
        "test_forward_report_count": verify_json.get("test_split", {}).get("forward_report_count"),
        "official_verify_val18_status": verify_json.get("status"),
        "parameter_truth_available": False,
        "verdict_emitted": False,
        "exact_waveform_match": False,
        "release_ready": False,
        "arms": {
            "7dd": {
                "p1_6_dev_loo": _agg(p1_7dd_rows),
                "val6": _agg(val6_rows),
                "val_new12": _agg(val_new12_rows),
                "val_all18": _agg(val6_rows + val_new12_rows),
                "all24": _agg(p1_7dd_rows + val6_rows + val_new12_rows),
            },
            "7dc_phase4_ref": {k: {kk: vv for kk, vv in v.items() if kk != "intervals"} for k, v in p4["arms"]["7dc"].items()},
            "7db_phase3_4_ref": {k: {kk: vv for kk, vv in v.items() if kk != "intervals"} for k, v in p4["arms"]["7db"].items()},
        },
        "val18_intervals": rows,
    }
    (OUT_ROOT / "val18_7dd_3way_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    # Lookup maps for 7D-C and 7D-B per-interval comparison
    c_map = {(r["cell_id"], r["start_rpt_cycle"]): r["m3"]["e100_mAh"] for r in p4["arms"]["7dc"]["val_all18"]["intervals"]}
    b_map = {(r["cell_id"], r["start_rpt_cycle"]): r["m3"]["e100_mAh"] for r in p4["arms"]["7db"]["val_all18"]["intervals"]}

    a18 = summary["arms"]["7dd"]["val_all18"]
    lines = [
        "# Scheme 3A 前瞻跨芯盲评：冻结 `7D-D` vs `7D-C` vs `7D-B`（18 验证区间 + 24 全对照）",
        "",
        f"- Git commit: `{manifest['git_commit']}` | `model_7dd` SHA-256: `{manifest['model_7dd_sha256'][:16]}...`",
        f"- `test` 封存（`0/48`）：`zero_forward_reports={summary['test_split_sealed_zero_reports']}` (`forward_report_count={summary['test_forward_report_count']}`)",
        f"- 1,800 圈守恒实测：最大整芯 Li 残差 `{a18['max_li_residual_mol']:.6e} mol`，最大孔体积残差 `{a18['max_pore_volume_residual_m3']} m^3`",
        "- `release_ready=false, parameter_truth_available=false, verdict_emitted=false, exact_waveform_match=false`",
        "",
        "## 三模型头对头总表（`7D-D` vs `7D-C` vs `7D-B`）",
        "",
        "| 模型 | 队列 | M1 | M2 | 守恒 | 联合 (<5 mAh) | <10 mAh | M3 MAE (mAh) | M3 中位 (mAh) | M3 最大 (mAh) | M3 RMSE (mAh) | 饱和 | 超先验 |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for label, d_key, c_key, b_key in [
        ("val_new12 (盲测12)", "val_new12", "val_new12", "val_new12"),
        ("val6 (6区间)", "val6", "val6", "val6_phase3_ref"),
        ("val_all18 (全验证18)", "val_all18", "val_all18", "val_all18"),
        ("p1_6 (开发6)", "p1_6_dev_loo", "p1_6", "p1_6_phase3_ref"),
        ("all24 (全24)", "all24", "all24", "all24"),
    ]:
        md = summary["arms"]["7dd"][d_key]
        mc = summary["arms"]["7dc_phase4_ref"][c_key]
        mb = summary["arms"]["7db_phase3_4_ref"][b_key]
        n = md["interval_count"]
        lines.append(
            f"| **7D-D** | {label} | {md['m1_pass_count']}/{n} | {md['m2_pass_count']}/{n} | {md['conservation_pass_count']}/{n} | "
            f"**{md['joint_pass_count']}/{n}** | **{md['m3_lt_10mAh_count']}/{n}** | **{md['m3_mae_mAh']}** | "
            f"{md['m3_median_abs_mAh']} | **{md['m3_max_abs_mAh']}** | **{md['m3_rmse_mAh']}** | {md['saturated_count']}/{n} | {md['outside_registered_prior_count']}/{n} |"
        )
        lines.append(
            f"| 7D-C | {label} | {mc['m1_pass_count']}/{n} | {mc['m2_pass_count']}/{n} | {mc['continuous_conservation_pass_count']}/{n} | "
            f"{mc['joint_pass_count']}/{n} | {mc['m3_lt_10mAh_count']}/{n} | {mc['m3_mae_mAh']} | "
            f"{mc['m3_median_abs_mAh']} | {mc['m3_max_abs_mAh']} | {mc['m3_rmse_mAh']} | — | 0/{n} |"
        )
        lines.append(
            f"| 7D-B | {label} | {mb['m1_pass_count']}/{n} | {mb['m2_pass_count']}/{n} | {mb['continuous_conservation_pass_count']}/{n} | "
            f"{mb['joint_pass_count']}/{n} | {mb['m3_lt_10mAh_count']}/{n} | {mb['m3_mae_mAh']} | "
            f"{mb['m3_median_abs_mAh']} | {mb['m3_max_abs_mAh']} | {mb['m3_rmse_mAh']} | — | 0/{n} |"
        )

    lines.extend(["", "## 逐区间明细（全部 18 验证区间：`7D-D` vs `7D-C` vs `7D-B`）", ""])
    lines.append("| 队列 | 区间 | 协议 | 7D-D D_sei | 越界先验 | M1 e0 | M2 | 守恒 | **7D-D e100** | 7D-C e100 | 7D-B e100 | 7D-D 联合 |")
    lines.append("| --- | --- | --- | ---: | --- | ---: | --- | --- | ---: | ---: | ---: | --- |")
    for r in rows:
        k = (r["cell_id"], r["start_rpt_cycle"])
        dsei = f"{r['d_sei_log10']:.3f}" if r.get("d_sei_log10") is not None else "NA"
        e0 = f"{r['m1'].get('e0_mAh'):+.2f}" if r["m1"].get("e0_mAh") is not None else "NA"
        e100 = f"{r['m3'].get('e100_mAh'):+.2f}" if r["m3"].get("e100_mAh") is not None else "NA"
        ec = f"{c_map[k]:+.2f}" if k in c_map else "NA"
        eb = f"{b_map[k]:+.2f}" if k in b_map else "NA"
        lines.append(
            f"| {r['cohort']} | c{r['cell_id']} {r['start_rpt_cycle']}->{r['end_rpt_cycle']} | {r.get('protocol_code')} | "
            f"{dsei} | {r.get('outside_registered_li2025_prior')} | {e0} | {r['m2'].get('pass')} | "
            f"{r['continuous_conservation_checks_passed']} | **{e100}** | {ec} | {eb} | {r['joint_pass']} |"
        )

    (OUT_ROOT / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
