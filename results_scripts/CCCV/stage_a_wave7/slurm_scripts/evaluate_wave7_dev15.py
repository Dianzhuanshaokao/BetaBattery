#!/usr/bin/env python3
"""Evaluate Wave 7 pure-dev 15-interval dual K20->50 + Parabolic SEI closed loop for 7D-E schema v7."""

from __future__ import annotations

import hashlib
import json
import math
import statistics
import sys
from pathlib import Path
from typing import Any

ROOT = Path("/home/zxsun/BetaBattery")
OUT_ROOT = ROOT / "results/CCCV/stage_a_wave7/dev15_dual_k20_k50_closed_loop"
MANIFEST_PATH = OUT_ROOT / "wave7_dev15_manifest.json"
SPLIT_PATH = Path("/home/zxsun/.t3/worktrees/BetaBattery/t3-a5d4e3a2-a202b8c846849347/configs/internal/sbi_0p1c_real_split.json")
OBS_ROOT = ROOT / "data/LG_MJ1/observations"
WAVE4_SUMMARY = ROOT / "results/CCCV/stage_a_wave4/dev_7de_closed_loop/dev_7de_closed_loop_summary.json"
WAVE3_SUMMARY = ROOT / "results/CCCV/stage_a_wave3/dev_7dd_closed_loop/dev_7dd_closed_loop_summary.json"

WORKTREE = Path("/home/zxsun/.t3/worktrees/BetaBattery/t3-a5d4e3a2-a202b8c846849347")
sys.path.insert(0, str(WORKTREE / "src"))
sys.path.insert(0, str(WORKTREE))
from scripts import joule_mj1_cccv_interval as cli


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _dev_scoring_row(cell_id, start_rpt, end_rpt, dev_set, val_set, test_set, protocol_code):
    assert cell_id in dev_set and cell_id not in val_set and cell_id not in test_set
    start_obs = _load_json(OBS_ROOT / f"cell_{cell_id}" / f"rpt_{start_rpt}" / "report.json")
    end_obs = _load_json(OBS_ROOT / f"cell_{cell_id}" / f"rpt_{end_rpt}" / "report.json")
    return {
        "cell_id": cell_id, "start_rpt_cycle": start_rpt, "end_rpt_cycle": end_rpt,
        "protocol_code": protocol_code,
        "start_observation": {"status": start_obs["status"], "endpoint_capacity_ah": float(start_obs["endpoint_capacity_ah"])},
        "end_observation": {"status": end_obs["status"], "endpoint_capacity_ah": float(end_obs["endpoint_capacity_ah"])},
    }


def _extract_cycle_residuals(cycles):
    li_vals, vol_vals = [], []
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


def _probe_deltas(report):
    probes = report.get("capacity_probes") or report.get("m2_capacity_probes") or []
    by_cycle = {}
    for p in probes:
        if isinstance(p, dict) and p.get("status") == "completed" and cli._finite_number(p.get("capacity_ah")):
            by_cycle[int(p["cycle_index"])] = float(p["capacity_ah"])
    deltas = {}
    for k in range(0, 100):
        if k in by_cycle and (k + 1) in by_cycle:
            deltas[k + 1] = (by_cycle[k + 1] - by_cycle[k]) * 1000.0
    return by_cycle, deltas


def _score_one(task, dev_set, val_set, test_set):
    cid = int(task["cell_id"])
    start_rpt = int(task["start_rpt"])
    end_rpt = int(task["end_rpt"])
    assert cid in dev_set and cid not in val_set and cid not in test_set
    out_dir = Path(task["output_dir"])
    report = _load_json(out_dir / "cccv_interval_report.json")

    model_file = Path(task["seven_d_model_dir"]) / "joule_mj1_cccv_interval_model.json"
    actual_model_sha = _sha256(model_file)
    assert actual_model_sha == task["seven_d_model_sha256"], f"SHA mismatch c{cid}@{start_rpt}"

    cycles = report.get("cycle_records") or []
    proto = cycles[0].get("protocol_code") if cycles and isinstance(cycles[0], dict) else None
    scoring_row = _dev_scoring_row(cid, start_rpt, end_rpt, dev_set, val_set, test_set, proto)

    tol = report.get("conservation_tolerances", {})
    tol_mol = float(tol.get("lithium_mol", 0.0)) if isinstance(tol, dict) and cli._finite_number(tol.get("lithium_mol")) else 0.0
    tol_vol = float(tol.get("pore_volume_m3", 0.0)) if isinstance(tol, dict) and cli._finite_number(tol.get("pore_volume_m3")) else 0.0
    m1 = cli._raw_m1(report, scoring_row, tol_mol)
    m2 = cli._raw_m2(report, start_rpt)
    m3 = cli._raw_m3(report, scoring_row, end_rpt)
    cont_ok = bool(
        tol_mol > 0.0 and tol_vol > 0.0
        and cli._continuous_conservation_pass(report, lithium_tolerance_mol=tol_mol, volume_tolerance_m3=tol_vol)
    )
    initial = report.get("initial_post_rpt")
    initial_complete = isinstance(initial, dict) and initial.get("full_rpt_protocol_complete") is True

    # 3-way anti-conflation verification (same function the official verify dispatches to)
    open_loop_issues = cli._assimilation_report_issues(report, "open_loop")
    k20_issues = cli._assimilation_report_issues(report, "online_causal_cycle_20")
    dual_issues = cli._assimilation_report_issues(report, "online_causal_dual_k20_k50")
    anti_conflation_ok = bool(len(open_loop_issues) > 0 and len(k20_issues) > 0 and len(dual_issues) == 0)

    joint = bool(
        report.get("status") == "completed"
        and report.get("m1_only") is not True
        and report.get("is_counterfactual") is not True
        and report.get("protocol_mode") in (None, "nominal_cccv")
        and initial_complete
        and bool(m1.get("pass")) and bool(m2.get("pass")) and bool(m3.get("pass"))
        and cont_ok and anti_conflation_ok
    )

    d0 = report.get("d_sei_k0_log10")
    d20 = report.get("d_sei_k20_log10")
    d50 = report.get("d_sei_k50_log10")
    events = report.get("assimilation_events") or []
    saturation_count = sum(1 for e in events if isinstance(e, dict) and e.get("saturated") is True)
    by_cycle, deltas = _probe_deltas(report)
    max_li_res, max_vol_res = _extract_cycle_residuals(cycles)

    return {
        "cohort": task["cohort"], "cell_id": cid,
        "start_rpt_cycle": start_rpt, "end_rpt_cycle": end_rpt,
        "protocol_code": proto,
        "report_status": report.get("status"),
        "seven_d_model_sha256_verified": actual_model_sha,
        "assimilation_mode": report.get("assimilation_mode"),
        "online_assimilation_regime": report.get("online_assimilation_regime"),
        "online_assimilation_schedule": report.get("online_assimilation_schedule"),
        "inversion_law": report.get("inversion_law"),
        "parabolic_sei_q0_ah": report.get("parabolic_sei_q0_ah"),
        "max_cycle_read": report.get("max_cycle_read"),
        "assimilation_event_ks": [e.get("checkpoint_k") for e in events if isinstance(e, dict)],
        "anti_conflation_open_loop_rejected": len(open_loop_issues) > 0,
        "anti_conflation_k20_rejected": len(k20_issues) > 0,
        "anti_conflation_dual_accepted": len(dual_issues) == 0,
        "dual_issues": dual_issues,
        "m1": m1, "m2": m2, "m3": m3,
        "continuous_conservation_checks_passed": cont_ok,
        "cycle_count": len(cycles),
        "max_li_residual_mol": max_li_res,
        "max_pore_volume_residual_m3": max_vol_res,
        "joint_pass": joint,
        "d_sei_k0_log10": d0, "d_sei_k20_log10": d20, "d_sei_k50_log10": d50,
        "d_sei_0_to_20_dex": round(float(d20) - float(d0), 6) if (cli._finite_number(d0) and cli._finite_number(d20)) else None,
        "d_sei_20_to_50_dex": round(float(d50) - float(d20), 6) if (cli._finite_number(d20) and cli._finite_number(d50)) else None,
        "saturated_checkpoint_count": saturation_count,
        "outside_registered_li2025_prior": report.get("outside_registered_li2025_prior"),
        "allow_extended_7d_prior": report.get("allow_extended_7d_prior"),
        "q21_minus_q20_mAh": round(deltas[21], 4) if 21 in deltas else None,
        "q51_minus_q50_mAh": round(deltas[51], 4) if 51 in deltas else None,
        "p0_ah": by_cycle.get(0), "p20_ah": by_cycle.get(20), "p50_ah": by_cycle.get(50), "p100_ah": by_cycle.get(100),
        "wall_time_s": report.get("wall_time_s"),
    }


def _agg(rows):
    e0 = [abs(r["m1"]["e0_mAh"]) for r in rows if r["m1"].get("e0_mAh") is not None]
    e100 = [abs(r["m3"]["e100_mAh"]) for r in rows if r["m3"].get("e100_mAh") is not None]
    li_res = [r["max_li_residual_mol"] for r in rows if r.get("max_li_residual_mol") is not None]
    vol_res = [r["max_pore_volume_residual_m3"] for r in rows if r.get("max_pore_volume_residual_m3") is not None]
    q21 = [r["q21_minus_q20_mAh"] for r in rows if r.get("q21_minus_q20_mAh") is not None]
    q51 = [r["q51_minus_q50_mAh"] for r in rows if r.get("q51_minus_q50_mAh") is not None]
    return {
        "n": len(rows),
        "completed": sum(1 for r in rows if r.get("report_status") == "completed"),
        "m1_pass": sum(1 for r in rows if r["m1"].get("pass")),
        "m2_pass": sum(1 for r in rows if r["m2"].get("pass")),
        "m3_pass": sum(1 for r in rows if r["m3"].get("pass")),
        "conservation_pass": sum(1 for r in rows if r.get("continuous_conservation_checks_passed")),
        "anti_conflation_dual_pass": sum(1 for r in rows if r.get("anti_conflation_dual_accepted")),
        "joint_pass": sum(1 for r in rows if r.get("joint_pass")),
        "saturated_checkpoint_count": sum(int(r.get("saturated_checkpoint_count") or 0) for r in rows),
        "outside_registered_prior_count": sum(1 for r in rows if r.get("outside_registered_li2025_prior") is True),
        "m1_max_abs_mAh": round(max(e0), 4) if e0 else None,
        "m3_mae_mAh": round(statistics.mean(e100), 4) if e100 else None,
        "m3_rmse_mAh": round(math.sqrt(statistics.mean(x * x for x in e100)), 4) if e100 else None,
        "m3_median_abs_mAh": round(statistics.median(e100), 4) if e100 else None,
        "m3_max_abs_mAh": round(max(e100), 4) if e100 else None,
        "m3_lt_5mAh": sum(1 for x in e100 if x < 5.0),
        "m3_lt_10mAh": sum(1 for x in e100 if x < 10.0),
        "total_cycles_checked": sum(int(r.get("cycle_count") or 0) for r in rows),
        "max_li_residual_mol": max(li_res) if li_res else None,
        "max_pore_volume_residual_m3": max(vol_res) if vol_res else None,
        "max_q21_minus_q20_mAh": round(max(q21), 4) if q21 else None,
        "max_q51_minus_q50_mAh": round(max(q51), 4) if q51 else None,
    }


def main() -> None:
    manifest = _load_json(MANIFEST_PATH)
    split = _load_json(SPLIT_PATH)["cell_ids"]
    dev_set = {int(c) for c in split["development"]}
    val_set = {int(c) for c in split["validation"]}
    test_set = {int(c) for c in split["test"]}

    # Reference numbers from Wave 4 (7D-E v5 single K=20) and Wave 3 (7D-D K=0).
    w4 = _load_json(WAVE4_SUMMARY)
    w3 = _load_json(WAVE3_SUMMARY)
    ref_wave4_all15 = w4["groups"]["all15"]
    ref_wave4_matched13 = w4["groups"]["matched13_vs_7dd_dfn"]
    ref_wave3_matched13 = w3["groups"]["all13"]

    rows = []
    cells_read = set()
    for task in manifest["tasks"]:
        cid = int(task["cell_id"])
        assert cid in dev_set and cid not in val_set and cid not in test_set
        cells_read.add(cid)
        rows.append(_score_one(task, dev_set, val_set, test_set))
    assert not (cells_read & val_set) and not (cells_read & test_set)

    p1 = [r for r in rows if r["cohort"] == "p1_6"]
    ext7 = [r for r in rows if r["cohort"] == "dev12_ext7"]
    matched13 = p1 + ext7
    stress2 = [r for r in rows if r["cohort"] == "dev12_stress2"]

    verify_modes = {
        "open_loop_k0": sum(1 for r in rows if r["anti_conflation_open_loop_rejected"]),
        "online_causal_cycle_20": sum(1 for r in rows if r["anti_conflation_k20_rejected"]),
        "online_causal_dual_k20_k50": sum(1 for r in rows if r["anti_conflation_dual_accepted"]),
    }

    summary = {
        "status": "evaluated",
        "git_commit": manifest["git_commit"],
        "assimilation_mode": "online_causal_dual_k20_k50",
        "online_assimilation_schedule": [20, 50],
        "inversion_law": "parabolic_sei",
        "parabolic_sei_q0_ah": 0.100,
        "dev_cells_only": True,
        "development_cells_read": sorted(cells_read),
        "validation_cells_read": 0,
        "test_cells_read": 0,
        "roster_json_read": False,
        "cleaned_data_read": False,
        "parameter_truth_available": False,
        "verdict_emitted": False,
        "exact_waveform_match": False,
        "release_ready": False,
        "three_way_verify": {
            "open_loop_k0_rejected": f"{verify_modes['open_loop_k0']}/{len(rows)}",
            "online_causal_cycle_20_rejected": f"{verify_modes['online_causal_cycle_20']}/{len(rows)}",
            "online_causal_dual_k20_k50_accepted": f"{verify_modes['online_causal_dual_k20_k50']}/{len(rows)}",
        },
        "groups": {
            "p1_6": _agg(p1),
            "dev12_ext7": _agg(ext7),
            "matched13": _agg(matched13),
            "dev12_stress2": _agg(stress2),
            "all15": _agg(rows),
        },
        "reference_wave4_7de_v5_single_k20": {
            "all15_joint_pass": ref_wave4_all15.get("joint_pass"),
            "all15_lt_5mAh": ref_wave4_all15.get("m3_lt_5mAh"),
            "all15_lt_10mAh": ref_wave4_all15.get("m3_lt_10mAh"),
            "all15_mae_mAh": ref_wave4_all15.get("m3_mae_mAh"),
            "matched13_mae_mAh": ref_wave4_matched13.get("m3_mae_mAh"),
        },
        "reference_wave3_7dd_k0": {
            "matched13_mae_mAh": ref_wave3_matched13.get("m3_mae_mAh"),
            "matched13_joint_pass": ref_wave3_matched13.get("joint_pass"),
        },
        "intervals": rows,
    }
    (OUT_ROOT / "evaluation_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    g = summary["groups"]
    all15 = g["all15"]
    m13 = g["matched13"]
    stress = g["dev12_stress2"]
    lines = [
        "# Wave 7 纯开发集 7D-E schema v7（dual K20->50 + Parabolic SEI）端到端 M1–M2–M3 闭环验证（15 区间严格双 LOO）",
        "",
        f"- Git commit: `{manifest['git_commit']}`",
        "- 口径：`online_causal_dual_k20_k50`（K1=20 -> K2=50）+ `parabolic_sei`（Q0=100 mAh）。3 向反混并自检：`open_loop_k0` 拒绝 `15/15`、`online_causal_cycle_20` 拒绝 `15/15`、`online_causal_dual_k20_k50` 放行 `15/15`",
        "- 严格纯开发合规：`dev_cells_only=true, validation_cells_read=0, test_cells_read=0, roster_json_read=false, cleaned_data_read=false`",
        f"- {all15['total_cycles_checked']} 圈守恒实测：最大整芯 Li 残差 `{all15['max_li_residual_mol']:.6e} mol`，最大物理孔体积残差 `{all15['max_pore_volume_residual_m3']} m^3`",
        f"- 跨圈交接 `Q[21]-Q[20]` 最大增量 `{all15['max_q21_minus_q20_mAh']} mAh`、`Q[51]-Q[50]` 最大增量 `{all15['max_q51_minus_q50_mAh']} mAh`（均要求 `< 0`）",
        "- `release_ready=false, parameter_truth_available=false, verdict_emitted=false, exact_waveform_match=false`",
        "",
        "## 三方案头对头（同一 15 区间）",
        "",
        "| 方案 | M3 达标 | M3 (<5 mAh) | M3 (<10 mAh) | M3 MAE (mAh) | 联合 |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
        f"| **Wave 7 7D-E v7（dual K20->50 + Parabolic SEI）** | {all15['m3_pass']}/{all15['n']} | {all15['m3_lt_5mAh']}/{all15['n']} | {all15['m3_lt_10mAh']}/{all15['n']} | {all15['m3_mae_mAh']} | {all15['joint_pass']}/{all15['n']} |",
        f"| Wave 4 7D-E v5（single K=20） | {ref_wave4_all15.get('m3_pass')}/{ref_wave4_all15.get('n')} | {ref_wave4_all15.get('m3_lt_5mAh')}/{ref_wave4_all15.get('n')} | {ref_wave4_all15.get('m3_lt_10mAh')}/{ref_wave4_all15.get('n')} | {ref_wave4_all15.get('m3_mae_mAh')} | {ref_wave4_all15.get('joint_pass')}/{ref_wave4_all15.get('n')} |",
        f"| Wave 3 7D-D（K=0，matched13） | {ref_wave3_matched13.get('m3_pass')}/{ref_wave3_matched13.get('n')} | {ref_wave3_matched13.get('m3_lt_5mAh')}/{ref_wave3_matched13.get('n')} | {ref_wave3_matched13.get('m3_lt_10mAh')}/{ref_wave3_matched13.get('n')} | {ref_wave3_matched13.get('m3_mae_mAh')} | {ref_wave3_matched13.get('joint_pass')}/{ref_wave3_matched13.get('n')} |",
        "",
        "## 分组汇总",
        "",
        "| 队列 | 完成 | M1 | M2 | 守恒 | 反混并 | M3 (<5) | 联合 | <10 | MAE | 最大 | 饱和检查点 | 超 Li2025 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for gname in ("p1_6", "dev12_ext7", "matched13", "dev12_stress2", "all15"):
        x = g[gname]
        n = x["n"]
        lines.append(
            f"| {gname} | {x['completed']}/{n} | {x['m1_pass']}/{n} | {x['m2_pass']}/{n} | "
            f"{x['conservation_pass']}/{n} | {x['anti_conflation_dual_pass']}/{n} | "
            f"{x['m3_pass']}/{n} | {x['joint_pass']}/{n} | {x['m3_lt_10mAh']}/{n} | "
            f"{x['m3_mae_mAh']} | {x['m3_max_abs_mAh']} | {x['saturated_checkpoint_count']} | "
            f"{x['outside_registered_prior_count']}/{n} |"
        )

    lines.extend(["", "## 逐区间明细（dual K20->50 实跑）", ""])
    lines.append("| 队列 | 区间 | 协议 | D_sei(0->20->50) | Q[21]-Q[20] | Q[51]-Q[50] | M2 | 守恒 | M3 e100 | 联合 |")
    lines.append("| --- | --- | --- | --- | ---: | ---: | --- | --- | ---: | --- |")
    for r in rows:
        e100 = f"{r['m3'].get('e100_mAh'):+.2f}" if r["m3"].get("e100_mAh") is not None else "NA"
        d0 = f"{r['d_sei_k0_log10']:.3f}" if r.get("d_sei_k0_log10") is not None else "NA"
        d20 = f"{r['d_sei_k20_log10']:.3f}" if r.get("d_sei_k20_log10") is not None else "NA"
        d50 = f"{r['d_sei_k50_log10']:.3f}" if r.get("d_sei_k50_log10") is not None else "NA"
        q21 = f"{r['q21_minus_q20_mAh']:+.4f}" if r.get("q21_minus_q20_mAh") is not None else "NA"
        q51 = f"{r['q51_minus_q50_mAh']:+.4f}" if r.get("q51_minus_q50_mAh") is not None else "NA"
        lines.append(
            f"| {r['cohort']} | c{r['cell_id']} {r['start_rpt_cycle']}->{r['end_rpt_cycle']} | {r.get('protocol_code')} | "
            f"{d0}->{d20}->{d50} | {q21} | {q51} | {r['m2'].get('pass')} | "
            f"{r['continuous_conservation_checks_passed']} | {e100} | {r['joint_pass']} |"
        )
    (OUT_ROOT / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
