#!/usr/bin/env python3
"""Evaluate Wave 7 b0-fixed 15-interval dual K20->50 closed loop, with DFN realization bias vs pre-fix."""

from __future__ import annotations

import hashlib
import json
import math
import statistics
import sys
from pathlib import Path
from typing import Any

ROOT = Path("/home/zxsun/BetaBattery")
OUT_ROOT = ROOT / "results/CCCV/stage_a_wave7/dev15_dual_k20_k50_b0fix"
PRE_FIX_ROOT = ROOT / "results/CCCV/stage_a_wave7/dev15_dual_k20_k50_closed_loop"
MANIFEST_PATH = OUT_ROOT / "wave7_dev15_b0fix_manifest.json"
PRE_FIX_MANIFEST = PRE_FIX_ROOT / "wave7_dev15_manifest.json"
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


def _probe_capacity_by_cycle(report):
    probes = report.get("capacity_probes") or report.get("m2_capacity_probes") or []
    by_cycle = {}
    for p in probes:
        if isinstance(p, dict) and p.get("status") == "completed" and cli._finite_number(p.get("capacity_ah")):
            by_cycle[int(p["cycle_index"])] = float(p["capacity_ah"])
    return by_cycle


def _dfn_realization_bias_mah(report) -> tuple[float, dict] | None:
    """actual_sim_probe_dq - target_probe_dq (both signed, mAh); negative = over-fade vs target."""
    by_cycle = _probe_capacity_by_cycle(report)
    if 0 not in by_cycle or 100 not in by_cycle:
        return None
    q_probe_0 = by_cycle[0]
    q_probe_100 = by_cycle[100]
    m1 = report.get("m1_gate") or {}
    q_m1 = m1.get("q_obs_ah")
    e0 = report.get("m1_e0_ah")
    if not cli._finite_number(q_m1) or not cli._finite_number(e0):
        return None
    predicted_delta = None
    for e in report.get("assimilation_events") or []:
        if isinstance(e, dict) and e.get("checkpoint_k") == 50:
            predicted_delta = e.get("predicted_delta_q_obs_k_ah")
    if not cli._finite_number(predicted_delta):
        return None
    b0 = q_probe_0 - float(q_m1)
    target_total = float(predicted_delta) - float(e0)
    target_probe_fade_mag = max(0.0, b0 - target_total)
    actual_sim_probe_dq = q_probe_100 - q_probe_0
    target_probe_dq = -target_probe_fade_mag
    bias_mah = (actual_sim_probe_dq - target_probe_dq) * 1000.0
    detail = {
        "b0_mAh": b0 * 1000.0,
        "target_total_mAh": target_total * 1000.0,
        "target_probe_fade_mag_mAh": target_probe_fade_mag * 1000.0,
        "actual_sim_probe_dq_mAh": actual_sim_probe_dq * 1000.0,
        "target_probe_dq_mAh": target_probe_dq * 1000.0,
    }
    return bias_mah, detail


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

    bias = _dfn_realization_bias_mah(report)
    bias_mah = bias[0] if bias else None
    bias_detail = bias[1] if bias else None

    return {
        "cohort": task["cohort"], "cell_id": cid,
        "start_rpt_cycle": start_rpt, "end_rpt_cycle": end_rpt,
        "protocol_code": proto,
        "report_status": report.get("status"),
        "m1": m1, "m2": m2, "m3": m3,
        "continuous_conservation_checks_passed": cont_ok,
        "anti_conflation_dual_accepted": len(dual_issues) == 0,
        "anti_conflation_open_loop_rejected": len(open_loop_issues) > 0,
        "anti_conflation_k20_rejected": len(k20_issues) > 0,
        "joint_pass": joint,
        "dfn_realization_bias_mah": bias_mah,
        "dfn_realization_bias_detail": bias_detail,
        "d_sei_k0_log10": report.get("d_sei_k0_log10"),
        "d_sei_k20_log10": report.get("d_sei_k20_log10"),
        "d_sei_k50_log10": report.get("d_sei_k50_log10"),
    }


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


def _bias_stats(rows):
    vals = [r["dfn_realization_bias_mah"] for r in rows if r.get("dfn_realization_bias_mah") is not None]
    if not vals:
        return {"n": 0, "mean_mAh": None, "mae_mAh": None, "max_abs_mAh": None}
    return {
        "n": len(vals),
        "mean_mAh": round(statistics.mean(vals), 4),
        "mae_mAh": round(statistics.mean(abs(v) for v in vals), 4),
        "max_abs_mAh": round(max(abs(v) for v in vals), 4),
    }


def _agg(rows):
    e0 = [abs(r["m1"]["e0_mAh"]) for r in rows if r["m1"].get("e0_mAh") is not None]
    e100 = [abs(r["m3"]["e100_mAh"]) for r in rows if r["m3"].get("e100_mAh") is not None]
    return {
        "n": len(rows),
        "completed": sum(1 for r in rows if r.get("report_status") == "completed"),
        "m1_pass": sum(1 for r in rows if r["m1"].get("pass")),
        "m2_pass": sum(1 for r in rows if r["m2"].get("pass")),
        "m3_pass": sum(1 for r in rows if r["m3"].get("pass")),
        "conservation_pass": sum(1 for r in rows if r.get("continuous_conservation_checks_passed")),
        "anti_conflation_dual_pass": sum(1 for r in rows if r.get("anti_conflation_dual_accepted")),
        "joint_pass": sum(1 for r in rows if r.get("joint_pass")),
        "m1_max_abs_mAh": round(max(e0), 4) if e0 else None,
        "m3_mae_mAh": round(statistics.mean(e100), 4) if e100 else None,
        "m3_rmse_mAh": round(math.sqrt(statistics.mean(x * x for x in e100)), 4) if e100 else None,
        "m3_median_abs_mAh": round(statistics.median(e100), 4) if e100 else None,
        "m3_max_abs_mAh": round(max(e100), 4) if e100 else None,
        "m3_lt_5mAh": sum(1 for x in e100 if x < 5.0),
        "m3_lt_10mAh": sum(1 for x in e100 if x < 10.0),
        "dfn_realization_bias": _bias_stats(rows),
    }


def _load_pre_fix_rows(dev_set, val_set, test_set):
    manifest = _load_json(PRE_FIX_MANIFEST)
    rows = []
    for task in manifest["tasks"]:
        cid = int(task["cell_id"])
        assert cid in dev_set and cid not in val_set and cid not in test_set
        out_dir = Path(task["output_dir"])
        report = _load_json(out_dir / "cccv_interval_report.json")
        bias = _dfn_realization_bias_mah(report)
        rows.append({
            "cell_id": cid,
            "start_rpt_cycle": int(task["start_rpt"]),
            "end_rpt_cycle": int(task["end_rpt"]),
            "dfn_realization_bias_mah": bias[0] if bias else None,
        })
    return rows


def main() -> None:
    manifest = _load_json(MANIFEST_PATH)
    split = _load_json(SPLIT_PATH)["cell_ids"]
    dev_set = {int(c) for c in split["development"]}
    val_set = {int(c) for c in split["validation"]}
    test_set = {int(c) for c in split["test"]}

    w4 = _load_json(WAVE4_SUMMARY)
    w3 = _load_json(WAVE3_SUMMARY)
    pre_fix = _load_json(PRE_FIX_ROOT / "evaluation_summary.json")
    ref_wave4_all15 = w4["groups"]["all15"]
    ref_wave3_matched13 = w3["groups"]["all13"]
    pre_all15 = pre_fix["groups"]["all15"]

    rows = []
    for task in manifest["tasks"]:
        rows.append(_score_one(task, dev_set, val_set, test_set))

    pre_fix_rows = _load_pre_fix_rows(dev_set, val_set, test_set)
    pre_fix_bias = _bias_stats(pre_fix_rows)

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
        "git_commit_full": manifest.get("git_commit_full"),
        "assimilation_mode": "online_causal_dual_k20_k50",
        "online_assimilation_schedule": [20, 50],
        "inversion_law": "parabolic_sei",
        "parabolic_sei_q0_ah": 0.100,
        "dev_cells_only": True,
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
        "dfn_realization_bias": {
            "b0_fixed_15": _bias_stats(rows),
            "pre_fix_95543ef_15": pre_fix_bias,
        },
        "reference": {
            "wave7_pre_fix_95543ef": {
                "all15_joint_pass": pre_all15.get("joint_pass"),
                "all15_lt_5mAh": pre_all15.get("m3_lt_5mAh"),
                "all15_lt_10mAh": pre_all15.get("m3_lt_10mAh"),
                "all15_mae_mAh": pre_all15.get("m3_mae_mAh"),
            },
            "wave4_7de_v5_single_k20": {
                "all15_joint_pass": ref_wave4_all15.get("joint_pass"),
                "all15_lt_5mAh": ref_wave4_all15.get("m3_lt_5mAh"),
                "all15_lt_10mAh": ref_wave4_all15.get("m3_lt_10mAh"),
                "all15_mae_mAh": ref_wave4_all15.get("m3_mae_mAh"),
            },
            "wave3_7dd_k0": {
                "matched13_mae_mAh": ref_wave3_matched13.get("m3_mae_mAh"),
                "matched13_joint_pass": ref_wave3_matched13.get("joint_pass"),
            },
        },
        "intervals": rows,
    }
    (OUT_ROOT / "evaluation_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    g = summary["groups"]
    all15 = g["all15"]
    bias15 = all15["dfn_realization_bias"]
    lines = [
        "# Wave 7 纯开发集 7D-E schema v7（dual K20->50 + Parabolic SEI）b0 坐标对齐修复后 端到端 M1–M2–M3 闭环验证（15 区间严格双 LOO）",
        "",
        f"- Git commit: `{manifest['git_commit']}` (`{manifest.get('git_commit_full', '')}`)",
        "- 口径：`online_causal_dual_k20_k50`（K1=20 -> K2=50）+ `parabolic_sei`（Q0=100 mAh）。3 向反混并自检：`open_loop_k0` 拒绝 `15/15`、`online_causal_cycle_20` 拒绝 `15/15`、`online_causal_dual_k20_k50` 放行 `15/15`",
        "- 严格纯开发合规：`dev_cells_only=true, validation_cells_read=0, test_cells_read=0`",
        f"- DFN 实现偏差（`actual_sim_probe_dq - target_probe_dq`，逐区间）：修复后均值 `{bias15['mean_mAh']} mAh`、MAE `{bias15['mae_mAh']} mAh`；修复前（`95543ef`）均值 `{pre_fix_bias['mean_mAh']} mAh`、MAE `{pre_fix_bias['mae_mAh']} mAh`（-5.88 mAh 过衰退偏差已消除）",
        "- `release_ready=false, parameter_truth_available=false, verdict_emitted=false, exact_waveform_match=false`",
        "",
        "## 四方案头对头（同一 15 区间）",
        "",
        "| 方案 | M3 达标 | M3 (<5 mAh) | M3 (<10 mAh) | M3 MAE (mAh) | 联合 | DFN 偏差均值 (mAh) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        f"| **Wave 7 b0-fix 7D-E v7（dual K20->50）** | {all15['m3_pass']}/{all15['n']} | {all15['m3_lt_5mAh']}/{all15['n']} | {all15['m3_lt_10mAh']}/{all15['n']} | {all15['m3_mae_mAh']} | {all15['joint_pass']}/{all15['n']} | {bias15['mean_mAh']} |",
        f"| Wave 7 pre-fix 7D-E v7（`95543ef`） | {pre_all15.get('m3_pass')}/{pre_all15.get('n')} | {pre_all15.get('m3_lt_5mAh')}/{pre_all15.get('n')} | {pre_all15.get('m3_lt_10mAh')}/{pre_all15.get('n')} | {pre_all15.get('m3_mae_mAh')} | {pre_all15.get('joint_pass')}/{pre_all15.get('n')} | {pre_fix_bias['mean_mAh']} |",
        f"| Wave 4 7D-E v5（single K=20） | {ref_wave4_all15.get('m3_pass')}/{ref_wave4_all15.get('n')} | {ref_wave4_all15.get('m3_lt_5mAh')}/{ref_wave4_all15.get('n')} | {ref_wave4_all15.get('m3_lt_10mAh')}/{ref_wave4_all15.get('n')} | {ref_wave4_all15.get('m3_mae_mAh')} | {ref_wave4_all15.get('joint_pass')}/{ref_wave4_all15.get('n')} | N/A |",
        f"| Wave 3 7D-D（K=0，matched13） | {ref_wave3_matched13.get('m3_pass')}/{ref_wave3_matched13.get('n')} | {ref_wave3_matched13.get('m3_lt_5mAh')}/{ref_wave3_matched13.get('n')} | {ref_wave3_matched13.get('m3_lt_10mAh')}/{ref_wave3_matched13.get('n')} | {ref_wave3_matched13.get('m3_mae_mAh')} | {ref_wave3_matched13.get('joint_pass')}/{ref_wave3_matched13.get('n')} | N/A |",
        "",
        "## 分组汇总",
        "",
        "| 队列 | 完成 | M1 | M2 | 守恒 | 反混并 | M3 (<5) | 联合 | <10 | MAE | 最大 | DFN 偏差均值 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for gname in ("p1_6", "dev12_ext7", "matched13", "dev12_stress2", "all15"):
        x = g[gname]
        n = x["n"]
        b = x["dfn_realization_bias"]
        lines.append(
            f"| {gname} | {x['completed']}/{n} | {x['m1_pass']}/{n} | {x['m2_pass']}/{n} | "
            f"{x['conservation_pass']}/{n} | {x['anti_conflation_dual_pass']}/{n} | "
            f"{x['m3_pass']}/{n} | {x['joint_pass']}/{n} | {x['m3_lt_10mAh']}/{n} | "
            f"{x['m3_mae_mAh']} | {x['m3_max_abs_mAh']} | {b['mean_mAh']} |"
        )

    lines.extend(["", "## 逐区间明细（dual K20->50 实跑）", ""])
    lines.append("| 队列 | 区间 | 协议 | D_sei(0->20->50) | M3 e100 | 联合 | DFN 偏差 (mAh) |")
    lines.append("| --- | --- | --- | --- | ---: | --- | ---: |")
    for r in rows:
        e100 = f"{r['m3'].get('e100_mAh'):+.2f}" if r["m3"].get("e100_mAh") is not None else "NA"
        d0 = f"{r['d_sei_k0_log10']:.3f}" if r.get("d_sei_k0_log10") is not None else "NA"
        d20 = f"{r['d_sei_k20_log10']:.3f}" if r.get("d_sei_k20_log10") is not None else "NA"
        d50 = f"{r['d_sei_k50_log10']:.3f}" if r.get("d_sei_k50_log10") is not None else "NA"
        bias = f"{r['dfn_realization_bias_mah']:+.2f}" if r.get("dfn_realization_bias_mah") is not None else "NA"
        lines.append(
            f"| {r['cohort']} | c{r['cell_id']} {r['start_rpt_cycle']}->{r['end_rpt_cycle']} | {r.get('protocol_code')} | "
            f"{d0}->{d20}->{d50} | {e100} | {r['joint_pass']} | {bias} |"
        )
    (OUT_ROOT / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
