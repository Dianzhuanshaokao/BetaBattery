#!/usr/bin/env python3
"""Wave 7A additive follow-up: test ADDING compact post-transient tail features
and converged Huber+ET residual stacking ON TOP OF a0_base across K={20,30,40,50}.
Strictly pure-dev (57 dev cells, val=0, test=0, zero new DFN solves).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import HuberRegressor, Ridge

ROOT = Path("/home/zxsun/BetaBattery")
OUT_DIR = ROOT / "results/CCCV/stage_a_wave7/stage1_knee_horizon_study"
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(OUT_DIR))

import run_study as S  # noqa: E402

TC4_NAMES = ("tc_drift_slope", "tc_tail_slope", "tc_tail_accel", "tc_knee_onset")
RIDGE_ALPHAS = (0.1, 1.0, 10.0, 100.0, 1000.0)
HUBER_GRID = (
    {"epsilon": 1.35, "alpha": 0.1},
    {"epsilon": 1.35, "alpha": 1.0},
    {"epsilon": 1.35, "alpha": 10.0},
    {"epsilon": 1.75, "alpha": 1.0},
    {"epsilon": 1.75, "alpha": 10.0},
)
ET_PARAMS = {
    "criterion": "absolute_error",
    "n_estimators": 60,
    "max_depth": 8,
    "min_samples_leaf": 2,
    "max_features": 0.6,
    "random_state": 0,
    "n_jobs": 1,
}


def build_matrix(rows: list[dict[str, Any]], K: int, mode: str) -> tuple[np.ndarray, list[str]]:
    x_base, n_base = S.feature_matrix(rows, K, "base")
    if mode == "base":
        return x_base, n_base
    if mode == "base_tc4":
        extra = np.vstack([[r["_tc"][K][n] for n in TC4_NAMES] for r in rows])
        return np.hstack([x_base, extra]), n_base + list(TC4_NAMES)
    if mode == "base_tc8":
        extra = np.vstack([[r["_tc"][K][n] for n in S.TC_FEATURE_NAMES] for r in rows])
        return np.hstack([x_base, extra]), n_base + list(S.TC_FEATURE_NAMES)
    if mode == "base_qv3":
        extra = np.vstack([[r["_qv_tail"][n] for n in S.QV_TAIL_NAMES] for r in rows])
        return np.hstack([x_base, extra]), n_base + list(S.QV_TAIL_NAMES)
    raise ValueError(mode)


def _standardize_fit(Xtr: np.ndarray, w: np.ndarray):
    mu = np.sum(Xtr * w[:, None], axis=0)
    sd = np.sqrt(np.sum(((Xtr - mu) ** 2) * w[:, None], axis=0))
    sd = np.where(sd > 1e-12, sd, 1.0)
    return mu, sd


def _nested_ridge_et(Xtr: np.ndarray, ytr: np.ndarray, ctr: np.ndarray, Xva: np.ndarray) -> np.ndarray:
    # Inner 5-fold cell-group CV for ridge alpha
    uniq = sorted(set(int(c) for c in ctr))
    folds = [set(uniq[i::5]) for i in range(5)]
    best_a, best_mae = 10.0, float("inf")
    for alpha in RIDGE_ALPHAS:
        preds = np.zeros_like(ytr)
        for fcells in folds:
            m_va = np.isin(ctr, list(fcells))
            m_tr = ~m_va
            w = S._cell_weights(ctr[m_tr])
            mu, sd = _standardize_fit(Xtr[m_tr], w)
            r = Ridge(alpha=alpha)
            r.fit((Xtr[m_tr] - mu) / sd, ytr[m_tr], sample_weight=w)
            preds[m_va] = r.predict((Xtr[m_va] - mu) / sd)
        mae = float(np.mean(np.abs(preds - ytr)))
        if mae < best_mae:
            best_mae, best_a = mae, alpha
    w = S._cell_weights(ctr)
    mu, sd = _standardize_fit(Xtr, w)
    Ztr = (Xtr - mu) / sd
    Zva = (Xva - mu) / sd
    r = Ridge(alpha=best_a)
    r.fit(Ztr, ytr, sample_weight=w)
    resid = ytr - r.predict(Ztr)
    et = ExtraTreesRegressor(**ET_PARAMS)
    et.fit(Ztr, resid, sample_weight=w)
    return r.predict(Zva) + et.predict(Zva)


def _nested_huber_et(Xtr: np.ndarray, ytr: np.ndarray, ctr: np.ndarray, Xva: np.ndarray) -> np.ndarray:
    uniq = sorted(set(int(c) for c in ctr))
    folds = [set(uniq[i::5]) for i in range(5)]
    best_hp, best_mae = HUBER_GRID[1], float("inf")
    for hp in HUBER_GRID:
        preds = np.zeros_like(ytr)
        for fcells in folds:
            m_va = np.isin(ctr, list(fcells))
            m_tr = ~m_va
            w = S._cell_weights(ctr[m_tr])
            mu, sd = _standardize_fit(Xtr[m_tr], w)
            h = HuberRegressor(epsilon=hp["epsilon"], alpha=hp["alpha"], max_iter=1000)
            h.fit((Xtr[m_tr] - mu) / sd, ytr[m_tr], sample_weight=w * len(w))
            preds[m_va] = h.predict((Xtr[m_va] - mu) / sd)
        mae = float(np.mean(np.abs(preds - ytr)))
        if mae < best_mae:
            best_mae, best_hp = mae, hp
    w = S._cell_weights(ctr)
    mu, sd = _standardize_fit(Xtr, w)
    Ztr = (Xtr - mu) / sd
    Zva = (Xva - mu) / sd
    h = HuberRegressor(epsilon=best_hp["epsilon"], alpha=best_hp["alpha"], max_iter=1000)
    h.fit(Ztr, ytr, sample_weight=w * len(w))
    resid = ytr - h.predict(Ztr)
    et = ExtraTreesRegressor(**ET_PARAMS)
    et.fit(Ztr, resid, sample_weight=w)
    return h.predict(Zva) + et.predict(Zva)


def run_loo(rows: list[dict[str, Any]], K: int, mode: str, target: str, model: str) -> dict[str, Any]:
    X, names = build_matrix(rows, K, mode)
    y, offset = S.target_and_offset(rows, K, target)
    cells = np.asarray([int(r["cell_id"]) for r in rows], dtype=int)
    starts = np.asarray([int(r["start_rpt_cycle"]) for r in rows], dtype=int)
    dq_obs = np.asarray([float(r["delta_q_obs_ah"]) for r in rows], dtype=np.float64)
    pred_dq = np.zeros(len(rows), dtype=np.float64)
    fn = _nested_ridge_et if model == "ridge_et" else _nested_huber_et
    for cid in sorted(set(int(c) for c in cells)):
        va = cells == cid
        tr = ~va
        pred_y = fn(X[tr], y[tr], cells[tr], X[va])
        pred_dq[va] = pred_y - offset[va]
    err_mah = (pred_dq - dq_obs) * 1000.0
    sm = S.slice_metrics(err_mah, cells, starts, dq_obs)
    return {
        "n_features": len(names),
        "metrics": sm,
        "err_mah": err_mah,
        "pred_map": {(int(r["cell_id"]), int(r["start_rpt_cycle"])): float(pred_dq[i]) for i, r in enumerate(rows)},
    }


def main() -> int:
    t0 = time.time()
    rows, skipped = S.build_stage1_rows()
    assert len(rows) == 170
    arms = [
        ("a0_base_ridge_et", "base", "resid", "ridge_et"),
        ("b1_base_tc4_ridge_et", "base_tc4", "resid", "ridge_et"),
        ("b2_base_tc8_ridge_et", "base_tc8", "resid", "ridge_et"),
        ("b3_base_huber_et", "base", "resid", "huber_et"),
        ("b4_base_tc4_huber_et", "base_tc4", "resid", "huber_et"),
        ("b5_base_qv3_ridge_et", "base_qv3", "resid", "ridge_et"),
        ("b6_base_tc4_1c_ridge_et", "base_tc4", "1c", "ridge_et"),
    ]
    out: dict[str, Any] = {
        "dev_cells_only": True,
        "validation_cells_read": 0,
        "test_cells_read": 0,
        "roster_json_read": False,
        "cleaned_data_read": False,
        "zero_new_dfn_solves": True,
        "n_intervals": len(rows),
        "by_K": {},
    }
    base_k20_err = None
    for K in (20, 30, 40, 50):
        out["by_K"][str(K)] = {}
        same_k_base = None
        for arm_name, mode, target, model in arms:
            res = run_loo(rows, K, mode, target, model)
            if K == 20 and arm_name == "a0_base_ridge_et":
                base_k20_err = res["err_mah"]
            if arm_name == "a0_base_ridge_et":
                same_k_base = res["err_mah"]
            p_k20 = S._wilcoxon_paired(np.abs(res["err_mah"]), np.abs(base_k20_err)) if base_k20_err is not None else None
            p_same = S._wilcoxon_paired(np.abs(res["err_mah"]), np.abs(same_k_base)) if (same_k_base is not None and arm_name != "a0_base_ridge_et") else None
            m = res["metrics"]["all_170"]
            km = res["metrics"]["knee"]
            em = res["metrics"]["dev12_ext7"]
            rec = {
                "n_features": res["n_features"],
                "all_170": m,
                "knee": km,
                "normal": res["metrics"]["normal"],
                "dev12_ext7": em,
                "wilcoxon_p_vs_base_k20": p_k20,
                "wilcoxon_p_vs_same_K_base": p_same,
                "pred_dq_ah_by_key": {f"{c}_{s}": v for (c, s), v in res["pred_map"].items()},
            }
            out["by_K"][str(K)][arm_name] = rec
            print(
                f"K={K:2d} {arm_name:24s} MAE={m['mae_mah']:.3f} RMSE={m['rmse_mah']:.3f} "
                f"P90={m['p90_mah']:.2f} Max={m['max_mah']:.2f} <5={m['lt_5mAh']}/170 "
                f"<10={m['lt_10mAh']}/170 knee={km['mae_mah']:.3f} ext7={em['mae_mah']:.2f} "
                f"p_same={p_same if p_same is None else round(p_same, 4)}",
                flush=True,
            )
    out["elapsed_s"] = round(time.time() - t0, 2)
    (OUT_DIR / "additive_followup_report.json").write_text(json.dumps(out, indent=2))
    print(f"DONE in {out['elapsed_s']}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
