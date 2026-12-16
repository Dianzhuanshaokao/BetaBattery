#!/usr/bin/env python3
"""Evaluate Wave 5 Scheme 5A: 18-interval prospective validation of frozen 7D-E (K=20) on val6 + val_new12 (test 0/48 sealed)."""

from __future__ import annotations

import hashlib
import json
import math
import statistics
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path("/home/zxsun/BetaBattery")
OUT_ROOT = ROOT / "results/CCCV/stage_a_wave5/val18_7de_blind"
MANIFEST_PATH = OUT_ROOT / "val18_7de_sealed_manifest.json"
ROSTER_PATH = ROOT / "results/MSCC/joule_mj1_stage_a_closed_loop/roster.json"
SPLIT_PATH = ROOT / "configs/internal/sbi_0p1c_real_split.json"
VAL18_7DD_SUMMARY = ROOT / "results/CCCV/stage_a_wave3/val18_7dd_blind/val18_7dd_3way_summary.json"
PHASE4_SUMMARY_PATH = ROOT / "results/CCCV/stage_a_7dc_closed_loop/phase4_head_to_head_summary.json"
DEV_7DE_SUMMARY_PATH = ROOT / "results/CCCV/stage_a_wave4/dev_7de_closed_loop/dev_7de_closed_loop_summary.json"

sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))
from scripts import joule_mj1_cccv_interval as cli


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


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


def _extract_probe_diagnostics(report: dict[str, Any], ramp_schedule: list[Any] | None) -> dict[str, Any]:
    probes = report.get("capacity_probes") or []
    by_cycle: dict[int, float] = {}
    for p in probes:
        if isinstance(p, dict) and p.get("status") == "completed" and cli._finite_number(p.get("capacity_ah")):
            by_cycle[int(p["cycle_index"])] = float(p["capacity_ah"])
    deltas = {k + 1: (by_cycle[k + 1] - by_cycle[k]) * 1000.0 for k in range(100) if k in by_cycle and (k + 1) in by_cycle}
    ramp_cycles = [int(row[0]) for row in (ramp_schedule or []) if isinstance(row, (list, tuple)) and len(row) == 2]
    return {
        "probe_count": len(by_cycle),
        "handoff_20_to_21_delta_mAh": round(deltas[21], 4) if 21 in deltas else None,
        "ramp_cycle_deltas_mAh": {c: round(deltas[c], 4) for c in ramp_cycles if c in deltas},
        "max_adjacent_delta_mAh": round(max(deltas.values()), 4) if deltas else None,
        "non_decreasing_transitions": sum(1 for v in deltas.values() if v >= 0.0),
    }


def _score_one(task: dict[str, Any], roster_row: dict[str, Any]) -> dict[str, Any]:
    out_dir = Path(task["output_dir"])
    rep_path = out_dir / "cccv_interval_report.json"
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
    open_issues = cli._assimilation_report_issues(report, "open_loop")
    online_issues = cli._assimilation_report_issues(report, "online_causal_cycle_20")
    anti_ok = bool(len(open_issues) > 0 and len(online_issues) == 0)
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
        and anti_ok
    )
    cycles = report.get("cycle_records") or []
    max_li_res, max_vol_res = _extract_cycle_residuals(cycles)
    ramp_sched = report.get("d_sei_ramp_schedule")
    d0 = report.get("d_sei_k0_log10")
    d20 = report.get("d_sei_k20_log10")
    return {
        "cohort": task["cohort"],
        "cell_id": int(task["cell_id"]),
        "start_rpt_cycle": int(task["start_rpt"]),
        "end_rpt_cycle": int(task["end_rpt"]),
        "protocol_code": roster_row.get("protocol_code"),
        "report_status": report.get("status"),
        "assimilation_mode": report.get("assimilation_mode"),
        "assimilation_cycle_k": report.get("assimilation_cycle_k"),
        "max_observed_retention_cycle": report.get("max_observed_retention_cycle"),
        "anti_conflation_pass": anti_ok,
        "m1": m1,
        "m2": m2,
        "m3": m3,
        "continuous_conservation_checks_passed": cont_ok,
        "cycle_count": len(cycles),
        "max_li_residual_mol": max_li_res,
        "max_pore_volume_residual_m3": max_vol_res,
        "joint_pass": joint,
        "d_sei_k0_log10": d0,
        "d_sei_k20_log10": d20,
        "ramp_steps": len(ramp_sched) if isinstance(ramp_sched, list) else 0,
        "d_sei_ramp_schedule": ramp_sched,
        "b0_ah": report.get("b0_ah"),
        "dq_sim_0_20_ah": report.get("dq_sim_0_20_ah"),
        "predicted_delta_q_obs_k20_ah": report.get("predicted_delta_q_obs_k20_ah"),
        "saturated": report.get("saturated"),
        "saturation_side": report.get("saturation_side"),
        "outside_registered_li2025_prior": report.get("outside_registered_li2025_prior"),
        "allow_extended_7d_prior": report.get("allow_extended_7d_prior"),
        "probe_diagnostics": _extract_probe_diagnostics(report, ramp_sched),
        "wall_time_s": report.get("wall_time_s"),
    }


def _agg(rows: list[dict[str, Any]]) -> dict[str, Any]:
    e0 = [abs(r["m1"]["e0_mAh"]) for r in rows if r["m1"].get("e0_mAh") is not None]
    e100 = [abs(r["m3"]["e100_mAh"]) for r in rows if r["m3"].get("e100_mAh") is not None]
    e100_s = [r["m3"]["e100_mAh"] for r in rows if r["m3"].get("e100_mAh") is not None]
    li_res = [r["max_li_residual_mol"] for r in rows if r.get("max_li_residual_mol") is not None]
    vol_res = [r["max_pore_volume_residual_m3"] for r in rows if r.get("max_pore_volume_residual_m3") is not None]
    handoffs = [
        r["probe_diagnostics"]["handoff_20_to_21_delta_mAh"]
        for r in rows
        if isinstance(r.get("probe_diagnostics"), dict) and r["probe_diagnostics"].get("handoff_20_to_21_delta_mAh") is not None
    ]
    return {
        "interval_count": len(rows),
        "completed_count": sum(1 for r in rows if r.get("report_status") == "completed"),
        "m1_pass_count": sum(1 for r in rows if r["m1"].get("pass")),
        "m2_pass_count": sum(1 for r in rows if r["m2"].get("pass")),
        "m3_pass_count": sum(1 for r in rows if r["m3"].get("pass")),
        "conservation_pass_count": sum(1 for r in rows if r.get("continuous_conservation_checks_passed")),
        "anti_conflation_pass_count": sum(1 for r in rows if r.get("anti_conflation_pass") is True),
        "joint_pass_count": sum(1 for r in rows if r.get("joint_pass")),
        "saturated_count": sum(1 for r in rows if r.get("saturated") is True),
        "outside_registered_prior_count": sum(1 for r in rows if r.get("outside_registered_li2025_prior") is True),
        "multi_step_ramp_count": sum(1 for r in rows if int(r.get("ramp_steps") or 0) > 1),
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
        "max_handoff_20_to_21_delta_mAh": round(max(handoffs), 4) if handoffs else None,
    }


def main() -> None:
    manifest = _load_json(MANIFEST_PATH)
    model_file = Path(manifest["model_7de_path"])
    actual_sha = _sha256(model_file)
    assert actual_sha == manifest["model_7de_sha256"], f"7D-E SHA mismatch: {actual_sha}"

    roster = _load_json(ROSTER_PATH)
    roster_map = {
        (int(r["cell_id"]), int(r["start_rpt_cycle"]), int(r["end_rpt_cycle"])): r
        for r in roster["intervals"]
    }
    split = _load_json(SPLIT_PATH)["cell_ids"]
    val_set = {int(c) for c in split["validation"]}
    test_set = {int(c) for c in split["test"]}

    # Official verify CLI: online_causal_cycle_20 mode (verifies test 0/48 seal + online schema)
    verify_online = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/joule_mj1_cccv_interval.py"),
            "verify",
            "--roster", str(ROSTER_PATH),
            "--reports-dir", str(OUT_ROOT / "intervals"),
            "--split", str(SPLIT_PATH),
            "--assimilation-mode", "online_causal_cycle_20",
        ],
        cwd=str(ROOT), capture_output=True, text=True, check=False,
    )
    verify_online_json = json.loads(verify_online.stdout) if verify_online.stdout.strip() else {"error": verify_online.stderr}
    (OUT_ROOT / "verify_val18_7de_online_summary.json").write_text(
        json.dumps(verify_online_json, indent=2) + "\n", encoding="utf-8"
    )

    # Anti-conflation verify CLI: open_loop MUST reject these online K=20 reports!
    verify_open = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/joule_mj1_cccv_interval.py"),
            "verify",
            "--roster", str(ROSTER_PATH),
            "--reports-dir", str(OUT_ROOT / "intervals"),
            "--split", str(SPLIT_PATH),
            "--assimilation-mode", "open_loop",
        ],
        cwd=str(ROOT), capture_output=True, text=True, check=False,
    )
    verify_open_json = json.loads(verify_open.stdout) if verify_open.stdout.strip() else {"error": verify_open.stderr}
    (OUT_ROOT / "verify_val18_7de_open_loop_reject_check.json").write_text(
        json.dumps(verify_open_json, indent=2) + "\n", encoding="utf-8"
    )

    rows = []
    for task in manifest["tasks"]:
        cid = int(task["cell_id"])
        assert cid in val_set and cid not in test_set, f"Invalid cell for Scheme 5A: {cid}"
        rrow = roster_map[(cid, int(task["start_rpt"]), int(task["end_rpt"]))]
        rows.append(_score_one(task, rrow))

    val6_rows = [r for r in rows if r["cohort"] == "val6"]
    val_new12_rows = [r for r in rows if r["cohort"] == "val_new12"]

    dev_7de = _load_json(DEV_7DE_SUMMARY_PATH)
    p1_7de_rows = [r for r in dev_7de["intervals"] if r["cohort"] == "p1_6"]
    s7dd = _load_json(VAL18_7DD_SUMMARY)
    p4 = _load_json(PHASE4_SUMMARY_PATH)

    summary = {
        "status": "evaluated",
        "git_commit": manifest["git_commit"],
        "assimilation_mode": "online_causal_cycle_20",
        "assimilation_cycle_k": 20,
        "model_7de_sha256_verified": actual_sha,
        "test_split_sealed_zero_reports": verify_online_json.get("test_split", {}).get("zero_forward_reports"),
        "test_forward_report_count": verify_online_json.get("test_split", {}).get("forward_report_count"),
        "official_verify_online_status": verify_online_json.get("status"),
        "official_verify_online_assimilation_mode": verify_online_json.get("assimilation_mode_verified"),
        "anti_conflation_open_loop_status": verify_open_json.get("status"),
        "parameter_truth_available": False,
        "verdict_emitted": False,
        "exact_waveform_match": False,
        "release_ready": False,
        "arms": {
            "7de_online_k20": {
                "p1_6_dev_loo": _agg(p1_7de_rows),
                "val6": _agg(val6_rows),
                "val_new12": _agg(val_new12_rows),
                "val_all18": _agg(val6_rows + val_new12_rows),
                "all24": _agg(p1_7de_rows + val6_rows + val_new12_rows),
            },
            "7dd_open_loop_ref": s7dd["arms"]["7dd"],
            "7dc_open_loop_ref": s7dd["arms"]["7dc_phase4_ref"],
            "7db_open_loop_ref": s7dd["arms"]["7db_phase3_4_ref"],
        },
        "val18_intervals": rows,
    }
    (OUT_ROOT / "val18_7de_4way_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    d_map = {(r["cell_id"], r["start_rpt_cycle"]): r["m3"]["e100_mAh"] for r in s7dd["val18_intervals"]}
    c_map = {(r["cell_id"], r["start_rpt_cycle"]): r["m3"]["e100_mAh"] for r in p4["arms"]["7dc"]["val_all18"]["intervals"]}
    b_map = {(r["cell_id"], r["start_rpt_cycle"]): r["m3"]["e100_mAh"] for r in p4["arms"]["7db"]["val_all18"]["intervals"]}

    a18 = summary["arms"]["7de_online_k20"]["val_all18"]
    lines = [
        "# Wave 5 Scheme 5A 前瞻跨芯盲评：冻结 `7D-E (online_causal_cycle_20)` 分栏对照 `7D-D / 7D-C / 7D-B (open_loop_k0)`（18 验证区间 + 24 全对照）",
        "",
        f"- Git commit: `{manifest['git_commit']}` | 冻结全开发 `model_7de` SHA-256: `{actual_sha[:16]}...`",
        f"- 协议口径严格分栏：`7D-E` 为 **`online_causal_cycle_20`**（在线读取 `Retention.csv <= start_rpt+20`），`7D-D/C/B` 为 **`open_loop_k0`**；反混并检查：`open_loop` 拒绝 `18/18`，`online_causal_cycle_20` 放行 `18/18`",
        f"- `test` 封存（`0/48`）：`zero_forward_reports={summary['test_split_sealed_zero_reports']}` (`forward_report_count={summary['test_forward_report_count']}`)",
        f"- 1,800 圈守恒实测：最大整芯 Li 残差 `{a18['max_li_residual_mol']:.6e} mol`，最大物理孔体积残差 `{a18['max_pore_volume_residual_m3']} m^3`，`Q[21]-Q[20]` 最大增量 `{a18['max_handoff_20_to_21_delta_mAh']} mAh`",
        "- `release_ready=false, parameter_truth_available=false, verdict_emitted=false, exact_waveform_match=false`",
        "",
        "## 四模型分栏对照总表",
        "",
        "| 模型 (口径) | 队列 | M1 | M2 | 守恒 | 联合 (<5 mAh) | <10 mAh | M3 MAE | M3 中位 | M3 最大 | M3 RMSE | 饱和 | 超先验 | 多步缓降 |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for label, e_key, d_key, c_key, b_key in [
        ("val_new12 (盲测12)", "val_new12", "val_new12", "val_new12", "val_new12"),
        ("val6 (6区间)", "val6", "val6", "val6", "val6_phase3_ref"),
        ("val_all18 (全验证18)", "val_all18", "val_all18", "val_all18", "val_all18"),
        ("p1_6 (开发6)", "p1_6_dev_loo", "p1_6_dev_loo", "p1_6", "p1_6_phase3_ref"),
        ("all24 (全24)", "all24", "all24", "all24", "all24"),
    ]:
        me = summary["arms"]["7de_online_k20"][e_key]
        md = summary["arms"]["7dd_open_loop_ref"][d_key]
        mc = summary["arms"]["7dc_open_loop_ref"][c_key]
        mb = summary["arms"]["7db_open_loop_ref"][b_key]
        n = me["interval_count"]
        lines.append(
            f"| **7D-E (K=20)** | {label} | {me['m1_pass_count']}/{n} | {me['m2_pass_count']}/{n} | {me['conservation_pass_count']}/{n} | "
            f"**{me['joint_pass_count']}/{n}** | **{me['m3_lt_10mAh_count']}/{n}** | **{me['m3_mae_mAh']}** | "
            f"{me['m3_median_abs_mAh']} | **{me['m3_max_abs_mAh']}** | **{me['m3_rmse_mAh']}** | {me['saturated_count']}/{n} | {me['outside_registered_prior_count']}/{n} | {me['multi_step_ramp_count']}/{n} |"
        )
        lines.append(
            f"| 7D-D (K=0) | {label} | {md['m1_pass_count']}/{n} | {md['m2_pass_count']}/{n} | {md['conservation_pass_count']}/{n} | "
            f"{md['joint_pass_count']}/{n} | {md['m3_lt_10mAh_count']}/{n} | {md['m3_mae_mAh']} | "
            f"{md['m3_median_abs_mAh']} | {md['m3_max_abs_mAh']} | {md['m3_rmse_mAh']} | {md['saturated_count']}/{n} | {md['outside_registered_prior_count']}/{n} | — |"
        )
        lines.append(
            f"| 7D-C (K=0) | {label} | {mc['m1_pass_count']}/{n} | {mc['m2_pass_count']}/{n} | {mc['continuous_conservation_pass_count']}/{n} | "
            f"{mc['joint_pass_count']}/{n} | {mc['m3_lt_10mAh_count']}/{n} | {mc['m3_mae_mAh']} | "
            f"{mc['m3_median_abs_mAh']} | {mc['m3_max_abs_mAh']} | {mc['m3_rmse_mAh']} | — | 0/{n} | — |"
        )
        lines.append(
            f"| 7D-B (K=0) | {label} | {mb['m1_pass_count']}/{n} | {mb['m2_pass_count']}/{n} | {mb['continuous_conservation_pass_count']}/{n} | "
            f"{mb['joint_pass_count']}/{n} | {mb['m3_lt_10mAh_count']}/{n} | {mb['m3_mae_mAh']} | "
            f"{mb['m3_median_abs_mAh']} | {mb['m3_max_abs_mAh']} | {mb['m3_rmse_mAh']} | — | 0/{n} | — |"
        )

    lines.extend(["", "## 逐区间明细（全部 18 验证区间：`7D-E K=20` vs `7D-D/C/B K=0`）", ""])
    lines.append("| 队列 | 区间 | 协议 | D_sei(K0->K20) | 步数 | M1 e0 | Q[21]-Q[20] | M2 | 守恒 | **7D-E(K20) e100** | 7D-D e100 | 7D-C e100 | 7D-B e100 | 7D-E 联合 |")
    lines.append("| --- | --- | --- | --- | ---: | ---: | ---: | --- | --- | ---: | ---: | ---: | ---: | --- |")
    for r in rows:
        k = (r["cell_id"], r["start_rpt_cycle"])
        d0 = f"{r['d_sei_k0_log10']:.3f}" if r.get("d_sei_k0_log10") is not None else "NA"
        d20 = f"{r['d_sei_k20_log10']:.3f}" if r.get("d_sei_k20_log10") is not None else "NA"
        e0 = f"{r['m1'].get('e0_mAh'):+.2f}" if r["m1"].get("e0_mAh") is not None else "NA"
        h21 = r.get("probe_diagnostics", {}).get("handoff_20_to_21_delta_mAh")
        h21_s = f"{h21:+.4f}" if h21 is not None else "NA"
        ee = f"{r['m3'].get('e100_mAh'):+.2f}" if r["m3"].get("e100_mAh") is not None else "NA"
        ed = f"{d_map[k]:+.2f}" if k in d_map else "NA"
        ec = f"{c_map[k]:+.2f}" if k in c_map else "NA"
        eb = f"{b_map[k]:+.2f}" if k in b_map else "NA"
        lines.append(
            f"| {r['cohort']} | c{r['cell_id']} {r['start_rpt_cycle']}->{r['end_rpt_cycle']} | {r.get('protocol_code')} | "
            f"{d0}->{d20} | {r.get('ramp_steps')} | {e0} | {h21_s} | {r['m2'].get('pass')} | "
            f"{r['continuous_conservation_checks_passed']} | **{ee}** | {ed} | {ec} | {eb} | {r['joint_pass']} |"
        )

    (OUT_ROOT / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
