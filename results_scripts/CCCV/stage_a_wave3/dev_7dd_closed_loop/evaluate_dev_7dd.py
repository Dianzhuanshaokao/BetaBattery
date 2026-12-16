#!/usr/bin/env python3
"""Evaluate Wave 3 pure-dev 13-interval M1-M2-M3 closed-loop runs for 7D-D (strict pure-dev, zero val/test reads)."""

from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path
from typing import Any

ROOT = Path("/home/zxsun/BetaBattery")
OUT_ROOT = ROOT / "results/CCCV/stage_a_wave3/dev_7dd_closed_loop"
MANIFEST_PATH = OUT_ROOT / "phase5_7dd_dev_manifest.json"
SPLIT_PATH = ROOT / "configs/internal/sbi_0p1c_real_split.json"
OBS_ROOT = ROOT / "data/LG_MJ1/observations"
P1_7DC_DIR = ROOT / "results/CCCV/stage_a_7dc_closed_loop/intervals_7dc"
REPORT_7DC = ROOT / "results/CCCV/stage_a_7dc_closed_loop/seven_d_fit_report_7dc.json"

sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))
from scripts import joule_mj1_cccv_interval as cli


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _dev_roster_row(cell_id: int, start_rpt: int, end_rpt: int, dev_set: set[int], protocol_code: str | None) -> dict[str, Any]:
    """Construct minimal scoring row strictly from development cell observation JSONs (never reading global roster.json)."""
    assert cell_id in dev_set, f"Refusing non-development cell read: {cell_id}"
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


def _score_one(task: dict[str, Any], dev_set: set[int]) -> dict[str, Any]:
    cid = int(task["cell_id"])
    start_rpt = int(task["start_rpt"])
    end_rpt = int(task["end_rpt"])
    assert cid in dev_set, f"Refusing non-development cell: {cid}"

    out_dir = Path(task["output_dir"])
    rep_path = out_dir / "cccv_interval_report.json"
    man_path = out_dir / "run_manifest.json"
    report = _load_json(rep_path)
    manifest = _load_json(man_path) if man_path.is_file() else {}

    cycles = report.get("cycle_records") or []
    proto = cycles[0].get("protocol_code") if cycles and isinstance(cycles[0], dict) else None
    roster_row = _dev_roster_row(cid, start_rpt, end_rpt, dev_set, proto)

    tol = report.get("conservation_tolerances", {})
    tol_mol = float(tol.get("lithium_mol", 0.0)) if isinstance(tol, dict) and cli._finite_number(tol.get("lithium_mol")) else 0.0
    tol_vol = float(tol.get("pore_volume_m3", 0.0)) if isinstance(tol, dict) and cli._finite_number(tol.get("pore_volume_m3")) else 0.0
    m1 = cli._raw_m1(report, roster_row, tol_mol)
    m2 = cli._raw_m2(report, start_rpt)
    m3 = cli._raw_m3(report, roster_row, end_rpt)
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
    sd_src = report.get("seven_d_source") or manifest.get("seven_d_source") or {}
    pred = sd_src.get("prediction") if isinstance(sd_src, dict) and isinstance(sd_src.get("prediction"), dict) else (sd_src if isinstance(sd_src, dict) else {})
    max_li_res, max_vol_res = _extract_cycle_residuals(cycles)
    return {
        "cohort": task["cohort"],
        "cell_id": cid,
        "start_rpt_cycle": start_rpt,
        "end_rpt_cycle": end_rpt,
        "protocol_code": proto,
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
    li_res = [r["max_li_residual_mol"] for r in rows if r.get("max_li_residual_mol") is not None]
    vol_res = [r["max_pore_volume_residual_m3"] for r in rows if r.get("max_pore_volume_residual_m3") is not None]
    return {
        "n": len(rows),
        "completed": sum(1 for r in rows if r.get("report_status") == "completed"),
        "m1_pass": sum(1 for r in rows if r["m1"].get("pass")),
        "m2_pass": sum(1 for r in rows if r["m2"].get("pass")),
        "m3_pass": sum(1 for r in rows if r["m3"].get("pass")),
        "conservation_pass": sum(1 for r in rows if r.get("continuous_conservation_checks_passed")),
        "joint_pass": sum(1 for r in rows if r.get("joint_pass")),
        "saturated_count": sum(1 for r in rows if r.get("saturated") is True),
        "outside_registered_prior_count": sum(1 for r in rows if r.get("outside_registered_li2025_prior") is True),
        "m1_max_abs_mAh": round(max(e0), 4) if e0 else None,
        "m3_mae_mAh": round(statistics.mean(e100), 4) if e100 else None,
        "m3_median_abs_mAh": round(statistics.median(e100), 4) if e100 else None,
        "m3_max_abs_mAh": round(max(e100), 4) if e100 else None,
        "m3_lt_5mAh": sum(1 for x in e100 if x < 5.0),
        "m3_lt_10mAh": sum(1 for x in e100 if x < 10.0),
        "total_cycles_checked": sum(int(r.get("cycle_count") or 0) for r in rows),
        "max_li_residual_mol": max(li_res) if li_res else None,
        "max_pore_volume_residual_m3": max(vol_res) if vol_res else None,
    }


def main() -> None:
    manifest = _load_json(MANIFEST_PATH)
    split = _load_json(SPLIT_PATH)["cell_ids"]
    dev_set = {int(c) for c in split["development"]}
    val_set = {int(c) for c in split["validation"]}
    test_set = {int(c) for c in split["test"]}

    # Pure-dev 7D-C references ONLY (zero roster.json, zero phase4_head_to_head_summary.json!)
    r7dc = _load_json(REPORT_7DC)
    assert r7dc.get("dev_cells_only") is True and r7dc.get("validation_cells_read") == 0 and r7dc.get("test_cells_read") == 0
    ext7_7dc_proxy: dict[tuple[int, int], float] = {}
    for fold in r7dc["strict_double_loo"]["folds"]:
        for c in fold["contexts"]:
            cid = int(c["cell_id"])
            assert cid in dev_set
            ext7_7dc_proxy[(cid, int(c["start_rpt_cycle"]))] = float(c["actual_e100_mAh"])

    rows = []
    cells_read: set[int] = set()
    for task in manifest["tasks"]:
        cid = int(task["cell_id"])
        start_rpt = int(task["start_rpt"])
        end_rpt = int(task["end_rpt"])
        assert cid in dev_set and cid not in val_set and cid not in test_set
        cells_read.add(cid)
        scored = _score_one(task, dev_set)
        if task["cohort"] == "p1_6":
            # Read individual pure-dev 7D-C p1_6 report directly (zero val files opened)
            p1_7dc_rep = _load_json(P1_7DC_DIR / f"p1_6_cell_{cid}_rpt_{start_rpt}_{end_rpt}" / "cccv_interval_report.json")
            rrow = _dev_roster_row(cid, start_rpt, end_rpt, dev_set, scored["protocol_code"])
            ref_m3 = cli._raw_m3(p1_7dc_rep, rrow, end_rpt)
            scored["baseline_7dc_e100_mAh"] = float(ref_m3["e100_mAh"])
        else:
            scored["baseline_7dc_e100_mAh"] = ext7_7dc_proxy[(cid, start_rpt)]
        rows.append(scored)

    assert not (cells_read & val_set) and not (cells_read & test_set)
    p1_rows = [r for r in rows if r["cohort"] == "p1_6"]
    ext7_rows = [r for r in rows if r["cohort"] == "dev12_ext7"]

    summary = {
        "status": "evaluated",
        "git_commit": manifest["git_commit"],
        "dev_cells_only": True,
        "development_cells_read": sorted(cells_read),
        "validation_cells_read": 0,
        "test_cells_read": 0,
        "roster_json_read": False,
        "phase4_summary_read": False,
        "parameter_truth_available": False,
        "verdict_emitted": False,
        "exact_waveform_match": False,
        "release_ready": False,
        "groups": {
            "p1_6": _agg(p1_rows),
            "dev12_ext7": _agg(ext7_rows),
            "all13": _agg(rows),
        },
        "intervals": rows,
    }
    (OUT_ROOT / "dev_7dd_closed_loop_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )

    all13 = summary["groups"]["all13"]
    lines = [
        "# Wave 3 纯开发集 7D-D 端到端 M1–M2–M3 闭环验证（13 区间严格双 LOO）",
        "",
        f"- Git commit: `{manifest['git_commit']}`",
        "- 严格纯开发合规：`dev_cells_only=true, validation_cells_read=0, test_cells_read=0, roster_json_read=false, phase4_summary_read=false`",
        f"- 1,300 圈守恒实测：最大整芯 Li 残差 `{all13['max_li_residual_mol']:.6e} mol`，最大物理孔体积残差 `{all13['max_pore_volume_residual_m3']} m^3`",
        "- `release_ready=false, parameter_truth_available=false, verdict_emitted=false, exact_waveform_match=false`",
        "",
        "## 分组汇总",
        "",
        "| 队列 | 完成 | M1 | M2 | 守恒 | M3 (<5 mAh) | 联合 | <10 mAh | M3 MAE (mAh) | M3 最大 (mAh) | 饱和 | 超 Li2025 先验 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for gname in ("p1_6", "dev12_ext7", "all13"):
        g = summary["groups"][gname]
        n = g["n"]
        lines.append(
            f"| {gname} | {g['completed']}/{n} | {g['m1_pass']}/{n} | {g['m2_pass']}/{n} | {g['conservation_pass']}/{n} | "
            f"{g['m3_pass']}/{n} | {g['joint_pass']}/{n} | {g['m3_lt_10mAh']}/{n} | {g['m3_mae_mAh']} | {g['m3_max_abs_mAh']} | "
            f"{g['saturated_count']}/{n} | {g['outside_registered_prior_count']}/{n} |"
        )

    lines.extend(["", "## 逐区间明细（对照 7D-C 基线）", ""])
    lines.append("| 队列 | 区间 | 协议 | D_sei | 越界先验 | M1 e0 | M2 | 守恒 | max Li 残差 (mol) | 7D-D e100 | 7D-C 参考 e100 | 联合 |")
    lines.append("| --- | --- | --- | ---: | --- | ---: | --- | --- | ---: | ---: | ---: | --- |")
    for r in rows:
        e0 = f"{r['m1'].get('e0_mAh'):+.2f}" if r["m1"].get("e0_mAh") is not None else "NA"
        e100 = f"{r['m3'].get('e100_mAh'):+.2f}" if r["m3"].get("e100_mAh") is not None else "NA"
        ref = f"{r['baseline_7dc_e100_mAh']:+.2f}" if r.get("baseline_7dc_e100_mAh") is not None else "NA"
        dsei = f"{r['d_sei_log10']:.3f}" if r.get("d_sei_log10") is not None else "NA"
        li_s = f"{r['max_li_residual_mol']:.3e}" if r.get("max_li_residual_mol") is not None else "NA"
        lines.append(
            f"| {r['cohort']} | c{r['cell_id']} {r['start_rpt_cycle']}->{r['end_rpt_cycle']} | {r.get('protocol_code')} | "
            f"{dsei} | {r.get('outside_registered_li2025_prior')} | {e0} | {r['m2'].get('pass')} | "
            f"{r['continuous_conservation_checks_passed']} | {li_s} | {e100} | {ref} | {r['joint_pass']} |"
        )

    (OUT_ROOT / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
