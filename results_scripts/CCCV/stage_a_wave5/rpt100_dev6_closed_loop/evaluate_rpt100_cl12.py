#!/usr/bin/env python3
"""Evaluate Wave 5 Scheme 5B-2: 6-cell strict-LOO pure-dev RPT100->200 closed-loop verification (K=0 and K=20)."""

from __future__ import annotations

import json
import math
import statistics
from pathlib import Path
from typing import Any

ROOT = Path("/home/zxsun/BetaBattery")
OUT_ROOT = ROOT / "results/CCCV/stage_a_wave5/rpt100_dev6_closed_loop"
MANIFEST_PATH = OUT_ROOT / "rpt100_cl12_manifest.json"
SPLIT_PATH = ROOT / "configs/internal/sbi_0p1c_real_split.json"


def _agg(rows: list[dict[str, Any]]) -> dict[str, Any]:
    e0 = [abs(float(r["m1_e0_mAh"])) for r in rows]
    e100 = [abs(float(r["m3_e100_mAh"])) for r in rows]
    h21 = [float(r["handoff_20_to_21_delta_mAh"]) for r in rows if r.get("handoff_20_to_21_delta_mAh") is not None]
    return {
        "n": len(rows),
        "completed": sum(1 for r in rows if r.get("status") == "completed"),
        "m1_pass": sum(1 for r in rows if r.get("m1_pass")),
        "m2_pass": sum(1 for r in rows if (r.get("m2") or {}).get("pass")),
        "m3_pass": sum(1 for r in rows if r.get("m3_pass")),
        "conservation_pass": sum(1 for r in rows if r.get("continuous_conservation_checks_passed")),
        "joint_pass": sum(1 for r in rows if r.get("joint_pass")),
        "m3_lt_10mAh": sum(1 for x in e100 if x < 10.0),
        "outside_registered_prior": sum(1 for r in rows if r.get("outside_registered_li2025_prior")),
        "m1_max_abs_mAh": round(max(e0), 4) if e0 else None,
        "m3_mae_mAh": round(statistics.mean(e100), 4) if e100 else None,
        "m3_rmse_mAh": round(math.sqrt(statistics.mean(x * x for x in e100)), 4) if e100 else None,
        "m3_max_abs_mAh": round(max(e100), 4) if e100 else None,
        "max_handoff_20_to_21_delta_mAh": round(max(h21), 4) if h21 else None,
        "total_cycles": sum(int(r.get("cycle_count") or 0) for r in rows),
        "max_li_residual_mol": max(float(r["max_li_residual_mol"]) for r in rows),
        "max_pore_volume_residual_m3": max(float(r["max_pore_volume_residual_m3"]) for r in rows),
    }


def main() -> None:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    split = json.loads(SPLIT_PATH.read_text(encoding="utf-8"))["cell_ids"]
    dev_set = {int(c) for c in split["development"]}
    val_set = {int(c) for c in split["validation"]}
    test_set = {int(c) for c in split["test"]}

    rows = []
    cells_read: set[int] = set()
    for t in manifest["tasks"]:
        cid = int(t["cell_id"])
        assert cid in dev_set and cid not in val_set and cid not in test_set
        cells_read.add(cid)
        rec = json.loads((Path(t["output_dir"]) / "rpt100_cl_summary.json").read_text(encoding="utf-8"))
        rows.append(rec)
    assert not (cells_read & val_set) and not (cells_read & test_set)

    k0_rows = [r for r in rows if r["arm"] == "open_loop_k0"]
    k20_rows = [r for r in rows if r["arm"] == "online_causal_cycle_20"]
    summary = {
        "status": "evaluated",
        "git_commit": manifest["git_commit"],
        "dev_cells_only": True,
        "development_cells_read": sorted(cells_read),
        "validation_cells_read": 0,
        "test_cells_read": 0,
        "roster_json_read": False,
        "arms": {
            "open_loop_k0": _agg(k0_rows),
            "online_causal_cycle_20": _agg(k20_rows),
        },
        "intervals": rows,
        "parameter_truth_available": False,
        "verdict_emitted": False,
        "exact_waveform_match": False,
        "release_ready": False,
    }
    (OUT_ROOT / "rpt100_cl12_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    lines = [
        "# Wave 5 Scheme 5B-2 纯开发集 `RPT100 → 200` 6 芯严格留一端到端闭环验证（`K=0` 与 `K=20` 分栏）",
        "",
        "- 严格双留一：Stage-1 来自 `seven_d_loo_models_7de/cell_<cid>`（排除该芯的 55 芯拟合），Stage-2 `cubic_u` 与 `alpha_20_net` 仅用其余 5 芯 20 路锚点拟合；100% 位于注册 Li2025 先验内（`[-18.25, -17.00]`）",
        "- 合规：`dev_cells_only=true, validation_cells_read=0, test_cells_read=0, roster_json_read=false`",
        "- `release_ready=false, parameter_truth_available=false, verdict_emitted=false, exact_waveform_match=false`",
        "",
        "## 分栏汇总",
        "",
        "| 口径 | 完成 | M1 | M2 | 守恒 | 联合 (<5 mAh) | <10 mAh | MAE (mAh) | RMSE | Max (mAh) | max Li 残差 (mol) | 孔体积 | Q[21]-Q[20] max | 超 Li2025 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for arm_name in ("open_loop_k0", "online_causal_cycle_20"):
        g = summary["arms"][arm_name]
        n = g["n"]
        lines.append(
            f"| {arm_name} | {g['completed']}/{n} | {g['m1_pass']}/{n} | {g['m2_pass']}/{n} | {g['conservation_pass']}/{n} | "
            f"**{g['joint_pass']}/{n}** | {g['m3_lt_10mAh']}/{n} | **{g['m3_mae_mAh']}** | {g['m3_rmse_mAh']} | {g['m3_max_abs_mAh']} | "
            f"{g['max_li_residual_mol']:.3e} | {g['max_pore_volume_residual_m3']} | {g['max_handoff_20_to_21_delta_mAh']} | {g['outside_registered_prior']}/{n} |"
        )
    lines.extend(["", "## 逐芯明细", "", "| 口径 | 电芯 | 协议 | D_sei(K0->K20) | M1 e0 | Q[21]-Q[20] | M2 | 守恒 | M3 e100 (mAh) | 联合 |", "| --- | --- | --- | --- | ---: | ---: | --- | --- | ---: | --- |"])
    for r in rows:
        a = r["assimilation"]
        dstr = f"{a['d_sei_k0_log10']:.3f}" if r["arm"] == "open_loop_k0" else f"{a['d_sei_k0_log10']:.3f}->{a['d_sei_k20_log10']:.3f}"
        lines.append(
            f"| {r['arm']} | c{r['cell_id']} | {r['protocol_code']} | {dstr} | {r['m1_e0_mAh']:+.2f} | "
            f"{r['handoff_20_to_21_delta_mAh']:+.4f} | {(r['m2'] or {}).get('pass')} | {r['continuous_conservation_checks_passed']} | "
            f"**{r['m3_e100_mAh']:+.2f}** | {r['joint_pass']} |"
        )
    (OUT_ROOT / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
