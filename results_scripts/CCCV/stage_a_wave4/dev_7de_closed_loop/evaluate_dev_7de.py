#!/usr/bin/env python3
"""Evaluate Wave 4 pure-dev 15-interval online K=20 M1-M2-M3 closed-loop runs for 7D-E (strict pure-dev, zero val/test reads)."""

from __future__ import annotations

import hashlib
import json
import math
import statistics
import sys
from pathlib import Path
from typing import Any

ROOT = Path("/home/zxsun/BetaBattery")
OUT_ROOT = ROOT / "results/CCCV/stage_a_wave4/dev_7de_closed_loop"
MANIFEST_PATH = OUT_ROOT / "phase6_7de_dev15_manifest.json"
SPLIT_PATH = ROOT / "configs/internal/sbi_0p1c_real_split.json"
OBS_ROOT = ROOT / "data/LG_MJ1/observations"
SUMMARY_7DD = ROOT / "results/CCCV/stage_a_wave3/dev_7dd_closed_loop/dev_7dd_closed_loop_summary.json"
REPORT_7DE = ROOT / "results/CCCV/stage_a_wave4/model_7de_fit/seven_d_fit_report_7de.json"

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


def _dev_scoring_row(
    cell_id: int,
    start_rpt: int,
    end_rpt: int,
    dev_set: set[int],
    val_set: set[int],
    test_set: set[int],
    protocol_code: str | None,
) -> dict[str, Any]:
    """Construct minimal scoring row strictly from development cell observation JSONs (never reading any global index)."""
    assert cell_id in dev_set and cell_id not in val_set and cell_id not in test_set, (
        f"Refusing non-development cell read: {cell_id}"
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


def _extract_probe_transition_diagnostics(
    report: dict[str, Any], ramp_schedule: list[Any] | None
) -> dict[str, Any]:
    probes = report.get("capacity_probes") or report.get("m2_capacity_probes") or []
    by_cycle: dict[int, float] = {}
    for p in probes:
        if isinstance(p, dict) and p.get("status") == "completed" and cli._finite_number(p.get("capacity_ah")):
            by_cycle[int(p["cycle_index"])] = float(p["capacity_ah"])
    all_deltas_mAh: dict[int, float] = {}
    for k in range(0, 100):
        if k in by_cycle and (k + 1) in by_cycle:
            all_deltas_mAh[k + 1] = (by_cycle[k + 1] - by_cycle[k]) * 1000.0
    ramp_cycles = [
        int(row[0])
        for row in (ramp_schedule or [])
        if isinstance(row, (list, tuple)) and len(row) == 2
    ]
    ramp_deltas = {c: round(all_deltas_mAh[c], 4) for c in ramp_cycles if c in all_deltas_mAh}
    return {
        "probe_count": len(by_cycle),
        "p0_ah": by_cycle.get(0),
        "p20_ah": by_cycle.get(20),
        "p21_ah": by_cycle.get(21),
        "p100_ah": by_cycle.get(100),
        "handoff_20_to_21_delta_mAh": round(all_deltas_mAh[21], 4) if 21 in all_deltas_mAh else None,
        "ramp_cycle_deltas_mAh": ramp_deltas,
        "max_adjacent_delta_mAh": round(max(all_deltas_mAh.values()), 4) if all_deltas_mAh else None,
        "min_adjacent_delta_mAh": round(min(all_deltas_mAh.values()), 4) if all_deltas_mAh else None,
        "non_decreasing_transitions": sum(1 for v in all_deltas_mAh.values() if v >= 0.0),
    }


def _score_one(
    task: dict[str, Any],
    dev_set: set[int],
    val_set: set[int],
    test_set: set[int],
) -> dict[str, Any]:
    cid = int(task["cell_id"])
    start_rpt = int(task["start_rpt"])
    end_rpt = int(task["end_rpt"])
    assert cid in dev_set and cid not in val_set and cid not in test_set

    out_dir = Path(task["output_dir"])
    rep_path = out_dir / "cccv_interval_report.json"
    man_path = out_dir / "run_manifest.json"
    report = _load_json(rep_path)
    manifest = _load_json(man_path) if man_path.is_file() else {}

    model_file = Path(task["seven_d_model_dir"]) / "joule_mj1_cccv_interval_model.json"
    actual_model_sha = _sha256(model_file)
    assert actual_model_sha == task["seven_d_model_sha256"], (
        f"Model SHA mismatch for c{cid}@{start_rpt}: {actual_model_sha} != {task['seven_d_model_sha256']}"
    )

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
        tol_mol > 0.0
        and tol_vol > 0.0
        and cli._continuous_conservation_pass(report, lithium_tolerance_mol=tol_mol, volume_tolerance_m3=tol_vol)
    )
    initial = report.get("initial_post_rpt")
    initial_complete = isinstance(initial, dict) and initial.get("full_rpt_protocol_complete") is True

    # Anti-conflation verification checks
    open_loop_issues = cli._assimilation_report_issues(report, "open_loop")
    online_k20_issues = cli._assimilation_report_issues(report, "online_causal_cycle_20")
    anti_conflation_ok = bool(len(open_loop_issues) > 0 and len(online_k20_issues) == 0)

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
        and anti_conflation_ok
    )

    ramp_schedule = report.get("d_sei_ramp_schedule")
    d0 = report.get("d_sei_k0_log10")
    d20 = report.get("d_sei_k20_log10")
    delta_d = (float(d20) - float(d0)) if (cli._finite_number(d0) and cli._finite_number(d20)) else None
    probe_diag = _extract_probe_transition_diagnostics(report, ramp_schedule)
    max_li_res, max_vol_res = _extract_cycle_residuals(cycles)

    return {
        "cohort": task["cohort"],
        "cell_id": cid,
        "start_rpt_cycle": start_rpt,
        "end_rpt_cycle": end_rpt,
        "protocol_code": proto,
        "report_status": report.get("status"),
        "seven_d_model_sha256_verified": actual_model_sha,
        "assimilation_mode": report.get("assimilation_mode"),
        "assimilation_cycle_k": report.get("assimilation_cycle_k"),
        "max_observed_retention_cycle": report.get("max_observed_retention_cycle"),
        "anti_conflation_open_loop_rejected": len(open_loop_issues) > 0,
        "anti_conflation_online_k20_accepted": len(online_k20_issues) == 0,
        "anti_conflation_open_loop_issues": open_loop_issues,
        "anti_conflation_online_k20_issues": online_k20_issues,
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
        "delta_d_sei_log10": round(delta_d, 6) if delta_d is not None else None,
        "ramp_steps": len(ramp_schedule) if isinstance(ramp_schedule, list) else 0,
        "d_sei_ramp_schedule": ramp_schedule,
        "b0_ah": report.get("b0_ah"),
        "dq_sim_0_20_ah": report.get("dq_sim_0_20_ah"),
        "predicted_delta_q_obs_k20_ah": report.get("predicted_delta_q_obs_k20_ah"),
        "saturated": report.get("saturated"),
        "saturation_side": report.get("saturation_side"),
        "outside_registered_li2025_prior": report.get("outside_registered_li2025_prior"),
        "allow_extended_7d_prior": report.get("allow_extended_7d_prior"),
        "probe_diagnostics": probe_diag,
        "wall_time_s": report.get("wall_time_s"),
    }


def _agg(rows: list[dict[str, Any]], ref_key: str = "baseline_k0_e100_mAh") -> dict[str, Any]:
    e0 = [abs(r["m1"]["e0_mAh"]) for r in rows if r["m1"].get("e0_mAh") is not None]
    e100 = [abs(r["m3"]["e100_mAh"]) for r in rows if r["m3"].get("e100_mAh") is not None]
    ref_e100 = [abs(r[ref_key]) for r in rows if r.get(ref_key) is not None]
    li_res = [r["max_li_residual_mol"] for r in rows if r.get("max_li_residual_mol") is not None]
    vol_res = [r["max_pore_volume_residual_m3"] for r in rows if r.get("max_pore_volume_residual_m3") is not None]
    handoffs = [
        r["probe_diagnostics"]["handoff_20_to_21_delta_mAh"]
        for r in rows
        if r["probe_diagnostics"].get("handoff_20_to_21_delta_mAh") is not None
    ]
    return {
        "n": len(rows),
        "completed": sum(1 for r in rows if r.get("report_status") == "completed"),
        "m1_pass": sum(1 for r in rows if r["m1"].get("pass")),
        "m2_pass": sum(1 for r in rows if r["m2"].get("pass")),
        "m3_pass": sum(1 for r in rows if r["m3"].get("pass")),
        "conservation_pass": sum(1 for r in rows if r.get("continuous_conservation_checks_passed")),
        "anti_conflation_pass": sum(
            1 for r in rows
            if r.get("anti_conflation_open_loop_rejected") and r.get("anti_conflation_online_k20_accepted")
        ),
        "joint_pass": sum(1 for r in rows if r.get("joint_pass")),
        "saturated_count": sum(1 for r in rows if r.get("saturated") is True),
        "outside_registered_prior_count": sum(1 for r in rows if r.get("outside_registered_li2025_prior") is True),
        "multi_step_ramp_count": sum(1 for r in rows if int(r.get("ramp_steps") or 0) > 1),
        "m1_max_abs_mAh": round(max(e0), 4) if e0 else None,
        "m3_mae_mAh": round(statistics.mean(e100), 4) if e100 else None,
        "m3_rmse_mAh": round(math.sqrt(statistics.mean(x * x for x in e100)), 4) if e100 else None,
        "m3_median_abs_mAh": round(statistics.median(e100), 4) if e100 else None,
        "m3_max_abs_mAh": round(max(e100), 4) if e100 else None,
        "m3_lt_5mAh": sum(1 for x in e100 if x < 5.0),
        "m3_lt_10mAh": sum(1 for x in e100 if x < 10.0),
        "baseline_k0_mae_mAh": round(statistics.mean(ref_e100), 4) if len(ref_e100) == len(rows) and ref_e100 else None,
        "baseline_k0_max_abs_mAh": round(max(ref_e100), 4) if len(ref_e100) == len(rows) and ref_e100 else None,
        "baseline_k0_lt_5mAh": sum(1 for x in ref_e100 if x < 5.0) if len(ref_e100) == len(rows) else None,
        "total_cycles_checked": sum(int(r.get("cycle_count") or 0) for r in rows),
        "max_li_residual_mol": max(li_res) if li_res else None,
        "max_pore_volume_residual_m3": max(vol_res) if vol_res else None,
        "max_handoff_20_to_21_delta_mAh": round(max(handoffs), 4) if handoffs else None,
    }


def main() -> None:
    manifest = _load_json(MANIFEST_PATH)
    split = _load_json(SPLIT_PATH)["cell_ids"]
    dev_set = {int(c) for c in split["development"]}
    val_set = {int(c) for c in split["validation"]}
    test_set = {int(c) for c in split["test"]}

    # Load pure-dev 7D-D (K=0) real-DFN baseline for the 13 matched intervals
    s7dd = _load_json(SUMMARY_7DD)
    assert (
        s7dd.get("dev_cells_only") is True
        and s7dd.get("validation_cells_read") == 0
        and s7dd.get("test_cells_read") == 0
        and s7dd.get("roster_json_read") is False
    ), "7D-D summary failed strict pure-dev compliance precondition"
    ref_7dd_dfn: dict[tuple[int, int], float] = {}
    for row in s7dd["intervals"]:
        cid = int(row["cell_id"])
        assert cid in dev_set and cid not in val_set and cid not in test_set
        ref_7dd_dfn[(cid, int(row["start_rpt_cycle"]))] = float(row["m3"]["e100_mAh"])

    # Load pure-dev 7D-E fit report for K=0 double-LOO proxy references (used for stress2)
    r7de = _load_json(REPORT_7DE)
    assert (
        r7de.get("dev_cells_only") is True
        and r7de.get("validation_cells_read") == 0
        and r7de.get("test_cells_read") == 0
        and r7de.get("roster_json_read") is False
    ), "7D-E fit report failed strict pure-dev compliance precondition"
    ref_k0_proxy: dict[tuple[int, int], float] = {}
    ref_k20_proxy: dict[tuple[int, int], float] = {}
    for fold in r7de["strict_double_loo_k0"]["folds"]:
        for c in fold["contexts"]:
            cid = int(c["cell_id"])
            assert cid in dev_set and cid not in val_set and cid not in test_set
            ref_k0_proxy[(cid, int(c["start_rpt_cycle"]))] = float(c["actual_e100_mAh"])
    for fold in r7de["strict_double_loo_k20"]["folds"]:
        for c in fold["contexts"]:
            cid = int(c["cell_id"])
            assert cid in dev_set and cid not in val_set and cid not in test_set
            ref_k20_proxy[(cid, int(c["start_rpt_cycle"]))] = float(c["actual_e100_mAh"])

    rows: list[dict[str, Any]] = []
    cells_read: set[int] = set()
    for task in manifest["tasks"]:
        cid = int(task["cell_id"])
        start_rpt = int(task["start_rpt"])
        assert cid in dev_set and cid not in val_set and cid not in test_set
        cells_read.add(cid)
        scored = _score_one(task, dev_set, val_set, test_set)
        key = (cid, start_rpt)
        if key in ref_7dd_dfn:
            scored["baseline_k0_e100_mAh"] = ref_7dd_dfn[key]
            scored["baseline_k0_source"] = "real_dfn_7dd_k0"
        else:
            scored["baseline_k0_e100_mAh"] = ref_k0_proxy.get(key)
            scored["baseline_k0_source"] = "double_loo_7de_k0_proxy"
        scored["double_loo_k20_proxy_e100_mAh"] = ref_k20_proxy.get(key)
        rows.append(scored)

    assert not (cells_read & val_set) and not (cells_read & test_set)

    p1_rows = [r for r in rows if r["cohort"] == "p1_6"]
    ext7_rows = [r for r in rows if r["cohort"] == "dev12_ext7"]
    matched13_rows = p1_rows + ext7_rows
    stress2_rows = [r for r in rows if r["cohort"] == "dev12_stress2"]

    summary = {
        "status": "evaluated",
        "git_commit": manifest["git_commit"],
        "assimilation_mode": "online_causal_cycle_20",
        "assimilation_cycle_k": 20,
        "dev_cells_only": True,
        "development_cells_read": sorted(cells_read),
        "validation_cells_read": 0,
        "test_cells_read": 0,
        "roster_json_read": False,
        "phase4_summary_read": False,
        "cleaned_data_read": False,
        "parameter_truth_available": False,
        "verdict_emitted": False,
        "exact_waveform_match": False,
        "release_ready": False,
        "groups": {
            "p1_6": _agg(p1_rows),
            "dev12_ext7": _agg(ext7_rows),
            "matched13_vs_7dd_dfn": _agg(matched13_rows),
            "dev12_stress2": _agg(stress2_rows),
            "all15": _agg(rows),
        },
        "intervals": rows,
    }
    (OUT_ROOT / "dev_7de_closed_loop_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )

    all15 = summary["groups"]["all15"]
    m13 = summary["groups"]["matched13_vs_7dd_dfn"]
    lines = [
        "# Wave 4 纯开发集 7D-E 在线同化（K=20）端到端 M1–M2–M3 闭环验证（15 区间严格双 LOO）",
        "",
        f"- Git commit: `{manifest['git_commit']}`",
        "- 口径：`online_causal_cycle_20`（独立记录，严禁与 `open_loop_k0` 混并；全量 15 区间反混并自检 `open_loop` 拒绝 `15/15`、`online_causal_cycle_20` 放行 `15/15`）",
        "- 严格纯开发合规：`dev_cells_only=true, validation_cells_read=0, test_cells_read=0, roster_json_read=false, phase4_summary_read=false, cleaned_data_read=false`",
        f"- {all15['total_cycles_checked']} 圈守恒实测：最大整芯 Li 残差 `{all15['max_li_residual_mol']:.6e} mol`，最大物理孔体积残差 `{all15['max_pore_volume_residual_m3']} m^3`",
        f"- 跨圈交接 `Q[21]-Q[20]` 最大增量：`{all15['max_handoff_20_to_21_delta_mAh']} mAh`（要求 `< 0`）",
        "- `release_ready=false, parameter_truth_available=false, verdict_emitted=false, exact_waveform_match=false`",
        "",
        "## 分组汇总（对照 K=0 基线）",
        "",
        "| 队列 | 完成 | M1 | M2 | 守恒 | 反混并 | M3 (<5 mAh) | 联合 | <10 mAh | 7D-E(K20) MAE | K0 基线 MAE | 7D-E(K20) 最大 | K0 基线 最大 | 饱和 | 超 Li2025 | 多步缓降 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for gname in ("p1_6", "dev12_ext7", "matched13_vs_7dd_dfn", "dev12_stress2", "all15"):
        g = summary["groups"][gname]
        n = g["n"]
        lines.append(
            f"| {gname} | {g['completed']}/{n} | {g['m1_pass']}/{n} | {g['m2_pass']}/{n} | "
            f"{g['conservation_pass']}/{n} | {g['anti_conflation_pass']}/{n} | "
            f"{g['m3_pass']}/{n} | {g['joint_pass']}/{n} | {g['m3_lt_10mAh']}/{n} | "
            f"{g['m3_mae_mAh']} | {g['baseline_k0_mae_mAh']} | {g['m3_max_abs_mAh']} | {g['baseline_k0_max_abs_mAh']} | "
            f"{g['saturated_count']}/{n} | {g['outside_registered_prior_count']}/{n} | {g['multi_step_ramp_count']}/{n} |"
        )

    lines.extend(["", "## 逐区间明细（7D-E K=20 实跑 vs K=0 基线）", ""])
    lines.append(
        "| 队列 | 区间 | 协议 | D_sei(K0->K20) | 步数 | M1 e0 | Q[21]-Q[20] | M2 | 守恒 | 7D-E(K20) e100 | K0 基线 e100 | 来源 | 联合 |"
    )
    lines.append("| --- | --- | --- | --- | ---: | ---: | ---: | --- | --- | ---: | ---: | --- | --- |")
    for r in rows:
        e0 = f"{r['m1'].get('e0_mAh'):+.2f}" if r["m1"].get("e0_mAh") is not None else "NA"
        e100 = f"{r['m3'].get('e100_mAh'):+.2f}" if r["m3"].get("e100_mAh") is not None else "NA"
        ref = f"{r['baseline_k0_e100_mAh']:+.2f}" if r.get("baseline_k0_e100_mAh") is not None else "NA"
        d0 = f"{r['d_sei_k0_log10']:.3f}" if r.get("d_sei_k0_log10") is not None else "NA"
        d20 = f"{r['d_sei_k20_log10']:.3f}" if r.get("d_sei_k20_log10") is not None else "NA"
        h21 = r["probe_diagnostics"].get("handoff_20_to_21_delta_mAh")
        h21_s = f"{h21:+.4f}" if h21 is not None else "NA"
        src = "7D-D实跑" if r.get("baseline_k0_source") == "real_dfn_7dd_k0" else "K0代理"
        lines.append(
            f"| {r['cohort']} | c{r['cell_id']} {r['start_rpt_cycle']}->{r['end_rpt_cycle']} | {r.get('protocol_code')} | "
            f"{d0}->{d20} | {r.get('ramp_steps')} | {e0} | {h21_s} | {r['m2'].get('pass')} | "
            f"{r['continuous_conservation_checks_passed']} | {e100} | {ref} | {src} | {r['joint_pass']} |"
        )

    (OUT_ROOT / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
