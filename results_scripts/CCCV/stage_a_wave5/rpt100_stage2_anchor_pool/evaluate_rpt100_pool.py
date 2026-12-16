#!/usr/bin/env python3
"""Evaluate Wave 5 Scheme 5B pure-dev 6x4 RPT100 Stage-2 anchor pool (strict pure-dev, zero val/test reads)."""

from __future__ import annotations

import json
import statistics
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path("/home/zxsun/BetaBattery")
OUT_ROOT = ROOT / "results/CCCV/stage_a_wave5/rpt100_stage2_anchor_pool"
MANIFEST_PATH = OUT_ROOT / "rpt100_anchor_pool_manifest.json"
SPLIT_PATH = ROOT / "configs/internal/sbi_0p1c_real_split.json"


def _design_row(u: float, proto: str, q_start: float, poly: str = "quad") -> list[float]:
    is_d = 1.0 if proto == "D" else 0.0
    is_h = 1.0 if proto == "H" else 0.0
    if poly == "quad":
        return [1.0, is_d, is_h, q_start, u, u * is_d, u * is_h, u * u, u * u * is_d, u * u * is_h]
    return [1.0, is_d, is_h, q_start, u, u * is_d, u * is_h, u * u, u * u * is_d, u * u * is_h, u * u * u]


def _fit_ridge(X: np.ndarray, y: np.ndarray, lam: float) -> np.ndarray:
    p = X.shape[1]
    reg = np.eye(p, dtype=np.float64) * lam
    reg[0, 0] = 0.0
    return np.linalg.solve(X.T @ X + reg, X.T @ y)


def main() -> None:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    split = json.loads(SPLIT_PATH.read_text(encoding="utf-8"))["cell_ids"]
    dev_set = {int(c) for c in split["development"]}
    val_set = {int(c) for c in split["validation"]}
    test_set = {int(c) for c in split["test"]}

    anchors = [float(v) for v in manifest["anchor_d_sei_log10"]]
    d_lo, d_hi = min(anchors), max(anchors)

    rows: list[dict[str, Any]] = []
    cells_read: set[int] = set()
    for t in manifest["tasks"]:
        cid = int(t["cell_id"])
        assert cid in dev_set and cid not in val_set and cid not in test_set
        cells_read.add(cid)
        rec = json.loads((Path(t["output_dir"]) / "rpt100_anchor_summary.json").read_text(encoding="utf-8"))
        rows.append(rec)
    assert not (cells_read & val_set) and not (cells_read & test_set)

    # Check coverage, monotonicity, conservation, alpha_20
    completed = sum(1 for r in rows if r.get("status") == "completed")
    m2_ok = sum(1 for r in rows if (r.get("m2") or {}).get("pass") is True)
    cons_ok = sum(1 for r in rows if r.get("continuous_conservation_checks_passed") is True)
    max_li = max(float(r["max_li_residual_mol"]) for r in rows if r.get("max_li_residual_mol") is not None)
    max_vol = max(float(r["max_pore_volume_residual_m3"]) for r in rows if r.get("max_pore_volume_residual_m3") is not None)
    min_wf = min(float(r["wetted_fraction_min"]) for r in rows if r.get("wetted_fraction_min") is not None)
    alpha_nets = [float(r["alpha_20_net"]) for r in rows if r.get("alpha_20_net") is not None]
    alpha_raws = [float(r["alpha_20_raw"]) for r in rows if r.get("alpha_20_raw") is not None]
    b0s = [float(r["b0_ah"]) * 1000.0 for r in rows]

    # 6-cell Leave-One-Cell-Out Stage-2 polynomial fit benchmark
    unique_cells = sorted(cells_read)
    loo_results: dict[str, Any] = {}
    for poly in ("quad", "cubic"):
        best_lam = None
        best_mae = 1e9
        best_max = 1e9
        for lam in (1e-8, 1e-6, 1e-4, 1e-3, 1e-2, 1e-1):
            errs = []
            for hold_cid in unique_cells:
                tr = [r for r in rows if r["cell_id"] != hold_cid]
                te = [r for r in rows if r["cell_id"] == hold_cid]
                Xtr = np.asarray([_design_row((r["d_sei_log10"] - d_lo) / (d_hi - d_lo), r["protocol_code"], r["q_rpt100_sim_ah"], poly) for r in tr])
                ytr = np.asarray([r["delta_q_sim_ah"] for r in tr])
                w = _fit_ridge(Xtr, ytr, lam)
                for r in te:
                    x = np.asarray(_design_row((r["d_sei_log10"] - d_lo) / (d_hi - d_lo), r["protocol_code"], r["q_rpt100_sim_ah"], poly))
                    pred = float(x @ w)
                    errs.append(abs(pred - r["delta_q_sim_ah"]) * 1000.0)
            mae = statistics.mean(errs)
            if mae < best_mae:
                best_mae = mae
                best_max = max(errs)
                best_lam = lam
        loo_results[poly] = {"best_lambda": best_lam, "loo_mae_mAh": round(best_mae, 4), "loo_max_mAh": round(best_max, 4)}

    # Check per-cell fade span (min/max across 4 anchors)
    by_cell: dict[int, list[dict[str, Any]]] = {cid: sorted([r for r in rows if r["cell_id"] == cid], key=lambda x: x["d_sei_log10"]) for cid in unique_cells}
    span_summary = {}
    for cid, cr in by_cell.items():
        dqs = [round(r["delta_q_sim_ah"] * 1000.0, 2) for r in cr]
        monotone_in_d = all(dqs[i + 1] < dqs[i] for i in range(len(dqs) - 1))
        span_summary[str(cid)] = {
            "protocol_code": cr[0]["protocol_code"],
            "dq_obs_mAh": round(cr[0]["delta_q_obs_ah"] * 1000.0, 2),
            "dq_sim_by_anchor_mAh": dqs,
            "strictly_monotone_in_d_sei": monotone_in_d,
            "obs_inside_anchor_span": bool(min(dqs) <= cr[0]["delta_q_obs_ah"] * 1000.0 <= max(dqs)),
            "alpha_20_net_by_anchor": [round(r["alpha_20_net"], 4) for r in cr],
        }

    summary = {
        "status": "evaluated",
        "git_commit": manifest["git_commit"],
        "dev_cells_only": True,
        "development_cells_read": unique_cells,
        "validation_cells_read": 0,
        "test_cells_read": 0,
        "roster_json_read": False,
        "anchor_d_sei_log10": anchors,
        "n_runs": len(rows),
        "completed": completed,
        "m2_pass": m2_ok,
        "conservation_pass": cons_ok,
        "total_cycles_checked": sum(int(r["cycle_count"]) for r in rows),
        "max_li_residual_mol": max_li,
        "max_pore_volume_residual_m3": max_vol,
        "wetted_fraction_min": min_wf,
        "b0_mAh_mean": round(statistics.mean(b0s), 4),
        "b0_mAh_range": [round(min(b0s), 4), round(max(b0s), 4)],
        "alpha_20_net_mean": round(statistics.mean(alpha_nets), 6),
        "alpha_20_net_median": round(statistics.median(alpha_nets), 6),
        "alpha_20_net_range": [round(min(alpha_nets), 6), round(max(alpha_nets), 6)],
        "alpha_20_raw_mean": round(statistics.mean(alpha_raws), 6),
        "stage2_6cell_loo": loo_results,
        "per_cell_span": span_summary,
        "parameter_truth_available": False,
        "verdict_emitted": False,
        "exact_waveform_match": False,
        "release_ready": False,
    }
    (OUT_ROOT / "rpt100_pool_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    lines = [
        "# Wave 5 Scheme 5B 纯开发集 `RPT100 -> 200` 6×4 同域锚点池汇总",
        "",
        f"- 锚点网格（100% 注册 Li2025 先验内）：`log10(D_sei) = {anchors}`",
        f"- 合规：`dev_cells_only=true, validation_cells_read=0, test_cells_read=0, roster_json_read=false`",
        f"- 工程与守恒：完成 **`{completed}/{len(rows)}`**，M2 **`{m2_ok}/{len(rows)}`**，连续守恒 **`{cons_ok}/{len(rows)}`**（{summary['total_cycles_checked']} 圈 max Li `{max_li:.3e} mol`，孔体积 `{max_vol} m^3`，`wetted_fraction_min={min_wf:.4f}`）",
        f"- K=20 标度校准：`alpha_20_net` 均值 **`{summary['alpha_20_net_mean']}`**（中位 `{summary['alpha_20_net_median']}`，范围 `{summary['alpha_20_net_range']}`），`b0` 范围 `{summary['b0_mAh_range']} mAh`",
        f"- Stage-2 6 芯留一代理误差：`quad` MAE **`{loo_results['quad']['loo_mae_mAh']} mAh`** (max `{loo_results['quad']['loo_max_mAh']}`)，`cubic` MAE **`{loo_results['cubic']['loo_mae_mAh']} mAh`** (max `{loo_results['cubic']['loo_max_mAh']}`)",
        "",
        "## 逐芯衰减覆盖表（mAh）",
        "",
        "| 电芯 | 协议 | 实测 fade | D=-18.25 | D=-17.85 | D=-17.45 | D=-17.00 | 单调 | 覆盖实测 | alpha_20_net |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |",
    ]
    for cid in unique_cells:
        sp = span_summary[str(cid)]
        dqs = sp["dq_sim_by_anchor_mAh"]
        lines.append(
            f"| c{cid} | {sp['protocol_code']} | {sp['dq_obs_mAh']:+.2f} | {dqs[0]:+.2f} | {dqs[1]:+.2f} | {dqs[2]:+.2f} | {dqs[3]:+.2f} | "
            f"{sp['strictly_monotone_in_d_sei']} | {sp['obs_inside_anchor_span']} | {sp['alpha_20_net_by_anchor']} |"
        )
    (OUT_ROOT / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
