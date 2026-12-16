"""Evaluate Phase 4 36-interval closed-loop runs (7D-C 24 intervals + 7D-B 12 val_new12 head-to-head)."""

from __future__ import annotations

import json
import math
import statistics
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path("/home/zxsun/BetaBattery")
OUT_ROOT = ROOT / "results/CCCV/stage_a_7dc_closed_loop"
ROSTER_PATH = ROOT / "results/MSCC/joule_mj1_stage_a_closed_loop/roster.json"
PHASE3_VERIFY_PATH = ROOT / "results/MSCC/joule_mj1_stage_a_closed_loop/verify_summary.json"
MANIFEST_PATH = OUT_ROOT / "phase4_sealed_manifest.json"
SPLIT_PATH = ROOT / "configs/internal/sbi_0p1c_real_split.json"


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _score_single_report(report_path: Path, roster_row: dict[str, Any]) -> dict[str, Any]:
    sys.path.insert(0, str(ROOT / "src"))
    sys.path.insert(0, str(ROOT))
    from scripts import joule_mj1_cccv_interval as cli

    if not report_path.is_file():
        return {
            "cell_id": roster_row["cell_id"],
            "start_rpt_cycle": roster_row["start_rpt_cycle"],
            "end_rpt_cycle": roster_row["end_rpt_cycle"],
            "report_status": "missing_report",
            "m1": {"pass": False},
            "m2": {"pass": False},
            "m3": {"pass": False},
            "continuous_conservation_checks_passed": False,
            "joint_pass": False,
        }
    report = _load_json(report_path)
    tolerance = report.get("conservation_tolerances", {})
    tol_mol = tolerance.get("lithium_mol") if isinstance(tolerance, dict) else None
    if not cli._finite_number(tol_mol) or float(tol_mol) <= 0:
        tol_mol = 0.0
    m1 = cli._raw_m1(report, roster_row, float(tol_mol))
    m2 = cli._raw_m2(report, int(roster_row["start_rpt_cycle"]))
    m3 = cli._raw_m3(report, roster_row, int(roster_row["end_rpt_cycle"]))
    cont_ok = bool(
        isinstance(tol_mol, (float, int))
        and float(tol_mol) > 0
        and isinstance(tolerance, dict)
        and cli._finite_number(tolerance.get("pore_volume_m3"))
        and float(tolerance["pore_volume_m3"]) > 0
        and cli._continuous_conservation_pass(
            report,
            lithium_tolerance_mol=float(tol_mol),
            volume_tolerance_m3=float(tolerance["pore_volume_m3"]),
        )
    )
    initial = report.get("initial_post_rpt")
    initial_complete = isinstance(initial, dict) and initial.get("full_rpt_protocol_complete") is True
    joint = (
        report.get("status") == "completed"
        and report.get("m1_only") is not True
        and report.get("is_counterfactual") is not True
        and report.get("protocol_mode") in (None, "nominal_cccv")
        and initial_complete
        and bool(m1.get("pass"))
        and bool(m2.get("pass"))
        and bool(m3.get("pass"))
        and bool(cont_ok)
    )
    seven_d_block = report.get("seven_d_selection") or report.get("seven_d") or {}
    return {
        "cell_id": roster_row["cell_id"],
        "start_rpt_cycle": roster_row["start_rpt_cycle"],
        "end_rpt_cycle": roster_row["end_rpt_cycle"],
        "protocol_code": roster_row.get("protocol_code"),
        "report_status": report.get("status"),
        "m1": m1,
        "m2": m2,
        "m3": m3,
        "continuous_conservation_checks_passed": bool(cont_ok),
        "joint_pass": bool(joint),
        "seven_d_saturated": seven_d_block.get("saturated"),
        "seven_d_d_sei_log10": seven_d_block.get("d_sei_log10"),
        "seven_d_u_raw": seven_d_block.get("u_raw"),
        "seven_d_u_clamped": seven_d_block.get("u_clamped"),
    }


def _cohort_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    e0_abs = [abs(r["m1"]["e0_mAh"]) for r in rows if r["m1"].get("e0_mAh") is not None]
    e100_abs = [abs(r["m3"]["e100_mAh"]) for r in rows if r["m3"].get("e100_mAh") is not None]
    e100_signed = [r["m3"]["e100_mAh"] for r in rows if r["m3"].get("e100_mAh") is not None]
    return {
        "interval_count": len(rows),
        "completed_count": sum(1 for r in rows if r.get("report_status") == "completed"),
        "m1_pass_count": sum(1 for r in rows if r["m1"].get("pass")),
        "m2_pass_count": sum(1 for r in rows if r["m2"].get("pass")),
        "m3_pass_count": sum(1 for r in rows if r["m3"].get("pass")),
        "continuous_conservation_pass_count": sum(1 for r in rows if r.get("continuous_conservation_checks_passed")),
        "joint_pass_count": sum(1 for r in rows if r.get("joint_pass")),
        "m1_mae_mAh": round(statistics.mean(e0_abs), 4) if e0_abs else None,
        "m3_mae_mAh": round(statistics.mean(e100_abs), 4) if e100_abs else None,
        "m3_median_abs_mAh": round(statistics.median(e100_abs), 4) if e100_abs else None,
        "m3_max_abs_mAh": round(max(e100_abs), 4) if e100_abs else None,
        "m3_rmse_mAh": round(math.sqrt(statistics.mean(x * x for x in e100_signed)), 4) if e100_signed else None,
        "m3_lt_5mAh_count": sum(1 for x in e100_abs if x < 5.0),
        "m3_lt_10mAh_count": sum(1 for x in e100_abs if x < 10.0),
        "intervals": rows,
    }


def main() -> None:
    manifest = _load_json(MANIFEST_PATH)
    roster = _load_json(ROSTER_PATH)
    roster_map = {
        (int(r["cell_id"]), int(r["start_rpt_cycle"]), int(r["end_rpt_cycle"])): r
        for r in roster["intervals"]
    }
    split = _load_json(SPLIT_PATH)["cell_ids"]
    test_cells = set(split["test"])

    # 1. Run official verify CLI on intervals_7dc
    verify_proc = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/joule_mj1_cccv_interval.py"),
            "verify",
            "--roster",
            str(ROSTER_PATH),
            "--reports-dir",
            str(OUT_ROOT / "intervals_7dc"),
            "--split",
            str(SPLIT_PATH),
        ],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    verify_out_path = OUT_ROOT / "verify_7dc_raw_stdout.txt"
    verify_out_path.write_text(verify_proc.stdout, encoding="utf-8")
    if verify_proc.stderr:
        (OUT_ROOT / "verify_7dc_stderr.txt").write_text(verify_proc.stderr, encoding="utf-8")
    verify_json = json.loads(verify_proc.stdout) if verify_proc.stdout.strip() else {"error": verify_proc.stderr}
    (OUT_ROOT / "verify_7dc_summary.json").write_text(
        json.dumps(verify_json, indent=2) + "\n", encoding="utf-8"
    )

    # 2. Score all 36 tasks cleanly from raw reports
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {
        ("7dc", "p1_6"): [],
        ("7dc", "val6"): [],
        ("7dc", "val_new12"): [],
        ("7db", "val_new12"): [],
    }
    for task in manifest["tasks"]:
        cid, rpt, end = int(task["cell_id"]), int(task["start_rpt"]), int(task["end_rpt"])
        assert cid not in test_cells, f"Test cell leak detected: {cid}"
        rrow = roster_map[(cid, rpt, end)]
        report_path = Path(task["output_dir"]) / "cccv_interval_report.json"
        scored = _score_single_report(report_path, rrow)
        scored["arm"] = task["arm"]
        scored["cohort"] = task["cohort"]
        scored["seven_d_model_role"] = task["seven_d_model_role"]
        grouped[(task["arm"], task["cohort"])].append(scored)

    # Load Phase 3 7D-B reference for p1_6 and val6
    p3_verify = _load_json(PHASE3_VERIFY_PATH)
    p3_p1 = p3_verify["groups"]["p1_6"]["intervals"]
    p3_val6 = p3_verify["groups"]["val6"]["intervals"]

    summary = {
        "status": "evaluated",
        "git_commit": manifest["git_commit"],
        "official_verify_7dc_status": verify_json.get("status"),
        "official_verify_7dc_returncode": verify_proc.returncode,
        "test_split_sealed_zero_reports": verify_json.get("test_split", {}).get("zero_forward_reports"),
        "fixed_denominator_expected": 324,
        "parameter_truth_available": False,
        "verdict_emitted": False,
        "exact_waveform_match": False,
        "release_ready": False,
        "arms": {
            "7dc": {
                "p1_6": _cohort_metrics(grouped[("7dc", "p1_6")]),
                "val6": _cohort_metrics(grouped[("7dc", "val6")]),
                "val_new12": _cohort_metrics(grouped[("7dc", "val_new12")]),
                "val_all18": _cohort_metrics(grouped[("7dc", "val6")] + grouped[("7dc", "val_new12")]),
                "all24": _cohort_metrics(
                    grouped[("7dc", "p1_6")] + grouped[("7dc", "val6")] + grouped[("7dc", "val_new12")]
                ),
            },
            "7db": {
                "p1_6_phase3_ref": _cohort_metrics(p3_p1),
                "val6_phase3_ref": _cohort_metrics(p3_val6),
                "val_new12": _cohort_metrics(grouped[("7db", "val_new12")]),
                "val_all18": _cohort_metrics(p3_val6 + grouped[("7db", "val_new12")]),
                "all24": _cohort_metrics(p3_p1 + p3_val6 + grouped[("7db", "val_new12")]),
            },
        },
    }
    (OUT_ROOT / "phase4_head_to_head_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )

    # Write concise human-readable markdown table
    lines = [
        "# Stage A Phase 4 M1–M2–M3 闭环验证与 7D-B vs 7D-C 盲测对照",
        "",
        f"- Git commit: `{manifest['git_commit']}`",
        f"- Official `verify` (7D-C `p1_6 + val6`): `{summary['official_verify_7dc_status']}` (rc={verify_proc.returncode})",
        f"- Test split sealed (`0/48`): `{summary['test_split_sealed_zero_reports']}`",
        "- `release_ready=false, parameter_truth_available=false, verdict_emitted=false, exact_waveform_match=false`",
        "",
        "## 汇总对照",
        "",
        "| 模型 | 队列 | 完成 | M1 | M2 | M3 (<5 mAh) | 联合达标 | M3 MAE (mAh) | M3 中位 (mAh) | M3 最大 (mAh) | <10 mAh |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for arm_name, cohorts in [
        ("7D-C", [("p1_6", "p1_6"), ("val6", "val6"), ("val_new12 (blind)", "val_new12"), ("val_all18", "val_all18"), ("all24", "all24")]),
        ("7D-B", [("p1_6 (P3)", "p1_6_phase3_ref"), ("val6 (P3)", "val6_phase3_ref"), ("val_new12 (blind)", "val_new12"), ("val_all18", "val_all18"), ("all24", "all24")]),
    ]:
        for label, key in cohorts:
            m = summary["arms"][arm_name.lower().replace("-", "")][key]
            n = m["interval_count"]
            lines.append(
                f"| {arm_name} | {label} | {m['completed_count']}/{n} | {m['m1_pass_count']}/{n} | "
                f"{m['m2_pass_count']}/{n} | {m['m3_pass_count']}/{n} | {m['joint_pass_count']}/{n} | "
                f"{m['m3_mae_mAh']} | {m['m3_median_abs_mAh']} | {m['m3_max_abs_mAh']} | {m['m3_lt_10mAh_count']}/{n} |"
            )

    lines.extend(["", "## 逐区间明细（val_new12 完全盲测 12 区间：7D-C vs 7D-B）", ""])
    lines.append("| 区间 | 协议 | 7D-C e0 | 7D-C M2 | 7D-C e100 | 7D-C 联合 | 7D-B e0 | 7D-B M2 | 7D-B e100 | 7D-B 联合 |")
    lines.append("| --- | --- | ---: | --- | ---: | --- | ---: | --- | ---: | --- |")
    b_map = {(r["cell_id"], r["start_rpt_cycle"]): r for r in grouped[("7db", "val_new12")]}
    for r_c in grouped[("7dc", "val_new12")]:
        r_b = b_map[(r_c["cell_id"], r_c["start_rpt_cycle"])]
        c_e0 = f"{r_c['m1'].get('e0_mAh', float('nan')):+.2f}" if r_c["m1"].get("e0_mAh") is not None else "NA"
        c_e100 = f"{r_c['m3'].get('e100_mAh', float('nan')):+.2f}" if r_c["m3"].get("e100_mAh") is not None else "NA"
        b_e0 = f"{r_b['m1'].get('e0_mAh', float('nan')):+.2f}" if r_b["m1"].get("e0_mAh") is not None else "NA"
        b_e100 = f"{r_b['m3'].get('e100_mAh', float('nan')):+.2f}" if r_b["m3"].get("e100_mAh") is not None else "NA"
        lines.append(
            f"| c{r_c['cell_id']} {r_c['start_rpt_cycle']}->{r_c['end_rpt_cycle']} | {r_c.get('protocol_code')} | "
            f"{c_e0} | {r_c['m2'].get('pass')} | {c_e100} | {r_c['joint_pass']} | "
            f"{b_e0} | {r_b['m2'].get('pass')} | {b_e100} | {r_b['joint_pass']} |"
        )

    lines.extend(["", "## 逐区间明细（p1_6 + val6：7D-C 实跑）", ""])
    lines.append("| 队列 | 区间 | 协议 | e0 (mAh) | M2 | e100 (mAh) | 守恒 | 联合 |")
    lines.append("| --- | --- | --- | ---: | --- | ---: | --- | --- |")
    for r in grouped[("7dc", "p1_6")] + grouped[("7dc", "val6")]:
        e0 = f"{r['m1'].get('e0_mAh', float('nan')):+.2f}" if r["m1"].get("e0_mAh") is not None else "NA"
        e100 = f"{r['m3'].get('e100_mAh', float('nan')):+.2f}" if r["m3"].get("e100_mAh") is not None else "NA"
        lines.append(
            f"| {r['cohort']} | c{r['cell_id']} {r['start_rpt_cycle']}->{r['end_rpt_cycle']} | {r.get('protocol_code')} | "
            f"{e0} | {r['m2'].get('pass')} | {e100} | {r['continuous_conservation_checks_passed']} | {r['joint_pass']} |"
        )

    (OUT_ROOT / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[:35]))


if __name__ == "__main__":
    main()
