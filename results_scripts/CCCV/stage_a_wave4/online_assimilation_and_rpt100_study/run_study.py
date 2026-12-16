#!/usr/bin/env python3
"""Wave 4 Track 4A: Pure-Dev Online Early-Cycle Assimilation Horizon Curve
& Dedicated Causal RPT100 -> RPT200 Start Study.

Strictly pure-development.  ZERO validation/test cells, ZERO cleaned/, ZERO
roster.json read, ZERO future-cycle lookahead beyond the declared horizon K.

Part 1 -- RPT200-400 (170 dev intervals, 57 cells):
  For K in {0,5,10,15,20,25,30,40,50}, augment the promoted 7D-C anchor feature
  set F_curated23 with strictly causal online 1C features read from
  Retention.csv cycles start_rpt+1 .. start_rpt+K.  At K=0 the exact 7D-C anchor
  (F_curated23 | resid | ExtraTrees, MAE 6.757 mAh, <5mAh 98/170) is reproduced.
  Model families per K: Ridge, Huber, ExtraTrees (resid), GBR(absolute_error),
  and Ridge+ExtraTrees residual stacking.  All under a strict 57-cell
  leave-one-cell-out outer loop with inner 5-fold GroupKFold (groups = whole
  cell) restricted to the 56 training cells ONLY.

Part 2 -- RPT100 -> RPT200 (56 encodable dev cells, cell_75@100 excluded):
  Build a clean zero-fabricated-RPT0 causal feature set F_rpt100 (start RPT100
  Q-V stats + Retention.csv cycles 1..100 + nominal protocol 0->100/100->200)
  plus online features cycles 101..100+K.  Evaluate Ridge/Huber, ExtraTrees, GBR
  under a strict 56-cell outer LOO for K in {0,10,20,25,30,50}.

This module is read-only w.r.t. src/, configs/, model/, tests/: it imports the
existing identification_7d module for the shared causal readers/feature helpers
but never edits them.  All outputs land in this directory.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from identification_7d.cccv_interval_model import (
    DEFAULT_LAMBDAS,
    NOMINAL_CAPACITY_AH,
    STAGE1_7DC_EXTRA_TREES_GRID,
    STAGE1_7DC_FEATURE_NAMES,
    _band_capacity,
    _csv_field,
    _load_observation_qv,
    _read_observed_capacity,
    _single_qv_stats,
    load_development_experimental_fade_dataset_7dc,
)

STUDY_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = STUDY_DIR.parents[3]
DATA_DIR = PROJECT_ROOT / "data"
SPLIT_PATH = PROJECT_ROOT / "configs" / "internal" / "sbi_0p1c_real_split.json"
ANCHOR_REPORT = (
    PROJECT_ROOT
    / "results"
    / "CCCV"
    / "stage_a_7dc_closed_loop"
    / "seven_d_fit_report_7dc.json"
)

# ---- Fixed roster groups (copied verbatim from scripts/joule_mj1_cccv_interval.py) ----
P1_6 = (
    (60, 200, 300), (77, 200, 300), (33, 300, 400),
    (47, 300, 400), (8, 400, 500), (21, 400, 500),
)
# The seven knee intervals that drive the 7D-D high-fade pool (per Task 4A spec).
DEV12_EXT7 = (
    (9, 300), (10, 300), (29, 300),
    (69, 200), (69, 400), (80, 300), (80, 400),
)
_P1_6_KEYS = frozenset((c, s) for c, s, e in P1_6)
_DEV12_EXT7_KEYS = frozenset((c, s) for c, s in DEV12_EXT7)

# ---- Model hyperparameter grids (identical to the promoted 7D-C / Wave 3 study) ----
RIDGE_ALPHAS = tuple(float(v) for v in DEFAULT_LAMBDAS)
HUBER_GRID = tuple(
    {"alpha": a, "epsilon": e}
    for a in (1e-4, 1e-3, 1e-2)
    for e in (1.35, 2.0)
)
GBR_GRID = tuple(
    {"max_depth": d, "learning_rate": lr}
    for d in (2, 3)
    for lr in (0.05, 0.1)
)
GBR_BASE = {"n_estimators": 100, "min_samples_leaf": 2, "subsample": 1.0, "random_state": 0}


# --------------------------------------------------------------------------- #
# Causal readers
# --------------------------------------------------------------------------- #
def _load_retention_cell(
    retention_path: Path, *, cell_id: int, max_cycle: int
) -> tuple[str, dict[int, float]]:
    """Read Retention.csv header + protocol history + cycles 1..max_cycle for one cell."""
    with retention_path.open("r", encoding="utf-8-sig", newline="") as handle:
        first = handle.readline()
        second = handle.readline()
        if not first or not second:
            raise ValueError(f"Retention.csv is missing registered headers: {retention_path}")
        if _csv_field(first, cell_id) != str(cell_id):
            raise ValueError(f"Retention.csv cell column {cell_id} is not registered in column order")
        history = _csv_field(second, cell_id)
        if not history or any(code not in "MDH" for code in history):
            raise ValueError(f"Retention.csv has an invalid protocol-history column for cell {cell_id}")
        values: dict[int, float] = {}
        for expected_cycle in range(1, max_cycle + 1):
            line = handle.readline()
            if not line:
                raise ValueError(
                    f"Retention.csv ends before cell {cell_id} reaches cycle {expected_cycle}"
                )
            cycle = int(_csv_field(line, 0))
            if cycle != expected_cycle:
                raise ValueError(
                    f"Retention.csv cycle sequence breaks at {expected_cycle}: found {cycle}"
                )
            value = float(_csv_field(line, cell_id))
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"invalid 1C retention capacity at cell {cell_id}, cycle {cycle}")
            values[cycle] = value
    return history, values


@dataclass
class RetentionCache:
    """Per-(cell, max_cycle) cached retention reads (values + full protocol history)."""

    data: dict[tuple[int, int], tuple[str, dict[int, float]]] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.data is None:
            self.data = {}

    def get(self, ret: Path, cell_id: int, max_cycle: int) -> tuple[str, dict[int, float]]:
        key = (cell_id, max_cycle)
        if key not in self.data:
            self.data[key] = _load_retention_cell(ret, cell_id=cell_id, max_cycle=max_cycle)
        return self.data[key]


# --------------------------------------------------------------------------- #
# Part 1: online early-cycle features (cycles start_rpt+1 .. start_rpt+K)
# --------------------------------------------------------------------------- #
def online_feature_names(K: int) -> tuple[str, ...]:
    names = [
        "q1c_r_plus_1",
        "q1c_r_plus_K",
        "jump_J",
        "early_fade_1_to_K",
        "early_fade_r_to_K",
        "online_slope5",
        "online_extrap_lin_drop",
        "online_extrap_quad_drop",
        "online_slope_ratio",
        "q1c_r_plus_K_over_qstart",
    ]
    if K >= 10:
        names.append("online_curv")
    if K >= 15:
        names.append("online_slope10")
    return tuple(names)


def _slope(xs: np.ndarray, ys: np.ndarray) -> float:
    return float(np.polyfit(xs, ys, 1)[0])


def compute_online_features(
    retention: Mapping[int, float], start_rpt: int, K: int, q_start_0p1c: float,
) -> list[float]:
    """Causal 1C online features over cycles start_rpt+1 .. start_rpt+K."""
    if K <= 0:
        return []
    r = start_rpt

    def q(c: int) -> float:
        return float(retention[c])

    q_r = q(r)
    q_1 = q(r + 1)
    q_K = q(r + K)

    a5 = min(5, K // 2)
    xs5 = np.arange(r + a5, r + K + 1, dtype=np.float64)
    ys5 = np.asarray([q(int(x)) for x in xs5], dtype=np.float64)
    slope5 = _slope(xs5, ys5)

    extrap_lin_drop = -slope5 * float(100 - a5)
    quad = np.polyfit(xs5, ys5, 2)
    f_quad = np.poly1d(quad)
    extrap_quad_drop = float(f_quad(r + a5) - f_quad(r + 100))

    # ratio: current-block post-transient slope / previous-block tail slope [r-80..r]
    xs_prev = np.arange(r - 80, r + 1, dtype=np.float64)
    ys_prev = np.asarray([q(int(x)) for x in xs_prev], dtype=np.float64)
    prev_slope = _slope(xs_prev, ys_prev)
    slope_ratio = (slope5 / prev_slope) if abs(prev_slope) > 1e-12 else 0.0

    out = [
        q_1,
        q_K,
        q_1 - q_r,
        q_1 - q_K,
        q_r - q_K,
        slope5,
        extrap_lin_drop,
        extrap_quad_drop,
        slope_ratio,
        q_K / q_start_0p1c,
    ]
    if K >= 10:
        half = K // 2
        xs_late = np.arange(r + half, r + K + 1, dtype=np.float64)
        ys_late = np.asarray([q(int(x)) for x in xs_late], dtype=np.float64)
        xs_early = np.arange(r + 1, r + half + 1, dtype=np.float64)
        ys_early = np.asarray([q(int(x)) for x in xs_early], dtype=np.float64)
        out.append(_slope(xs_late, ys_late) - _slope(xs_early, ys_early))
    if K >= 15:
        a10 = min(10, K // 2)
        xs10 = np.arange(r + a10, r + K + 1, dtype=np.float64)
        ys10 = np.asarray([q(int(x)) for x in xs10], dtype=np.float64)
        out.append(_slope(xs10, ys10))
    return out


# --------------------------------------------------------------------------- #
# Part 2: RPT100 -> RPT200 base feature set F_rpt100
# --------------------------------------------------------------------------- #
RPT100_BASE_FEATURE_NAMES = (
    "q_start_0p1c",
    "v_q10", "v_q50", "v_q80", "v_q95",
    "band_high", "band_mid", "band_low",
    "ic_max", "ic_v",
    "q1c_1", "q1c_10", "q1c_50", "q1c_100",
    "fade_1c_1_to_100",
    "slope_1c_20_100",
    "curv_1c_late_early",
    "pol_gap_0p1c_minus_1c",
    "is_D", "is_H", "prev_is_D", "prev_is_H", "sev_delta",
)


def compute_rpt100_base_features(
    q100: np.ndarray, v100: np.ndarray, cap100: float,
    history: str, retention: Mapping[int, float],
) -> dict[str, float]:
    stats = _single_qv_stats(q100, v100)
    band_high = _band_capacity(q100, v100, 3.85, 4.20)
    band_mid = _band_capacity(q100, v100, 3.55, 3.85)
    band_low = _band_capacity(q100, v100, 2.50, 3.55)

    q1c_1 = float(retention[1])
    q1c_10 = float(retention[10])
    q1c_50 = float(retention[50])
    q1c_100 = float(retention[100])
    fade = q1c_1 - q1c_100

    xs_20_100 = np.arange(20, 101, dtype=np.float64)
    ys_20_100 = np.asarray([float(retention[int(x)]) for x in xs_20_100], dtype=np.float64)
    slope_20_100 = _slope(xs_20_100, ys_20_100)

    xs_20_60 = np.arange(20, 61, dtype=np.float64)
    ys_20_60 = np.asarray([float(retention[int(x)]) for x in xs_20_60], dtype=np.float64)
    xs_60_100 = np.arange(60, 101, dtype=np.float64)
    ys_60_100 = np.asarray([float(retention[int(x)]) for x in xs_60_100], dtype=np.float64)
    curv = _slope(xs_60_100, ys_60_100) - _slope(xs_20_60, ys_20_60)

    pol_gap = cap100 - q1c_100

    sev_map = {"M": 0.0, "D": 1.0, "H": 2.0}
    prev_code = history[0]   # block 0 -> 100
    curr_code = history[1]   # block 100 -> 200
    sev_delta = sev_map[curr_code] - sev_map[prev_code]

    features = {
        "q_start_0p1c": cap100,
        "v_q10": float(stats["v_q10"]),
        "v_q50": float(stats["v_q50"]),
        "v_q80": float(stats["v_q80"]),
        "v_q95": float(stats["v_q95"]),
        "band_high": float(band_high),
        "band_mid": float(band_mid),
        "band_low": float(band_low),
        "ic_max": float(stats["ic_max"]),
        "ic_v": float(stats["ic_v"]),
        "q1c_1": q1c_1,
        "q1c_10": q1c_10,
        "q1c_50": q1c_50,
        "q1c_100": q1c_100,
        "fade_1c_1_to_100": float(fade),
        "slope_1c_20_100": float(slope_20_100),
        "curv_1c_late_early": float(curv),
        "pol_gap_0p1c_minus_1c": float(pol_gap),
        "is_D": float(curr_code == "D"),
        "is_H": float(curr_code == "H"),
        "prev_is_D": float(prev_code == "D"),
        "prev_is_H": float(prev_code == "H"),
        "sev_delta": float(sev_delta),
    }
    assert tuple(features) == RPT100_BASE_FEATURE_NAMES
    if not all(math.isfinite(v) for v in features.values()):
        raise ValueError("non-finite RPT100 base feature")
    return features


# --------------------------------------------------------------------------- #
# Model fitting (copied verbatim from the Wave 3 pure-dev Stage-1 study)
# --------------------------------------------------------------------------- #
def _cell_weights(cell_ids: np.ndarray) -> np.ndarray:
    counts: dict[int, int] = {}
    for cid in cell_ids:
        counts[int(cid)] = counts.get(int(cid), 0) + 1
    n_cells = len(counts)
    return np.asarray(
        [1.0 / (n_cells * counts[int(cid)]) for cid in cell_ids], dtype=np.float64
    )


def _group_folds(cell_ids: np.ndarray, n_splits: int = 5) -> list[tuple[np.ndarray, np.ndarray]]:
    from sklearn.model_selection import GroupKFold

    return list(GroupKFold(n_splits=n_splits).split(
        np.arange(len(cell_ids)), np.zeros(len(cell_ids)), groups=cell_ids
    ))


def _cell_weighted_mae(y_true: np.ndarray, y_pred: np.ndarray, cell_ids: np.ndarray) -> float:
    by_cell: dict[int, list[float]] = {}
    for t, p, cid in zip(y_true, y_pred, cell_ids, strict=True):
        by_cell.setdefault(int(cid), []).append(abs(float(p) - float(t)))
    return float(np.mean([np.mean(vals) for vals in by_cell.values()]))


def _standardize(X: np.ndarray, cell_ids: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    weights = _cell_weights(cell_ids)
    center = np.sum(X * weights[:, None], axis=0)
    variance = np.sum(((X - center) ** 2) * weights[:, None], axis=0)
    scale = np.sqrt(variance)
    scale[variance == 0.0] = 1.0
    Xs = (X - center) / scale
    Xs[:, variance == 0.0] = 0.0
    return center, scale, Xs


def _standardize_target(y: np.ndarray, cell_ids: np.ndarray) -> tuple[float, float, np.ndarray]:
    w = _cell_weights(cell_ids)
    center = float(np.sum(y * w))
    variance = float(np.sum(((y - center) ** 2) * w))
    scale = math.sqrt(variance) if variance > 0.0 else 1.0
    return center, scale, (y - center) / scale


def _fit_extra_trees(X: np.ndarray, y: np.ndarray, cell_ids: np.ndarray) -> tuple[Any, dict[str, Any]]:
    from sklearn.ensemble import ExtraTreesRegressor

    folds = _group_folds(cell_ids)
    scores: list[dict[str, Any]] = []
    for params in STAGE1_7DC_EXTRA_TREES_GRID:
        oof = np.full(y.shape, np.nan)
        for tr_idx, va_idx in folds:
            tr_cells = cell_ids[tr_idx]
            w = _cell_weights(tr_cells)
            est = ExtraTreesRegressor(**params)
            est.fit(X[tr_idx], y[tr_idx], sample_weight=w)
            oof[va_idx] = est.predict(X[va_idx])
        scores.append({"params": dict(params), "cell_weighted_mae_ah": _cell_weighted_mae(y, oof, cell_ids)})
    selected = min(scores, key=lambda row: row["cell_weighted_mae_ah"])
    final_params = {**selected["params"], "n_estimators": 200}
    w = _cell_weights(cell_ids)
    final = ExtraTreesRegressor(**final_params)
    final.fit(X, y, sample_weight=w)

    def predict(Xnew: np.ndarray) -> np.ndarray:
        return final.predict(Xnew)

    return predict, {"selected_params": final_params, "inner_scores": scores}


def _fit_ridge(X: np.ndarray, y: np.ndarray, cell_ids: np.ndarray) -> tuple[Any, dict[str, Any]]:
    from sklearn.linear_model import Ridge

    folds = _group_folds(cell_ids)
    scores: list[dict[str, Any]] = []
    for alpha in RIDGE_ALPHAS:
        oof = np.full(y.shape, np.nan)
        for tr_idx, va_idx in folds:
            center, scale, Xs_tr = _standardize(X[tr_idx], cell_ids[tr_idx])
            w = _cell_weights(cell_ids[tr_idx])
            est = Ridge(alpha=alpha)
            est.fit(Xs_tr, y[tr_idx], sample_weight=w)
            Xs_va = (X[va_idx] - center) / scale
            oof[va_idx] = est.predict(Xs_va)
        scores.append({"alpha": alpha, "cell_weighted_mae_ah": _cell_weighted_mae(y, oof, cell_ids)})
    selected = min(scores, key=lambda row: (row["cell_weighted_mae_ah"], -row["alpha"]))
    center, scale, Xs = _standardize(X, cell_ids)
    w = _cell_weights(cell_ids)
    final = Ridge(alpha=selected["alpha"])
    final.fit(Xs, y, sample_weight=w)

    def predict(Xnew: np.ndarray) -> np.ndarray:
        return final.predict((Xnew - center) / scale)

    return predict, {"selected_params": {"alpha": selected["alpha"]}, "inner_scores": scores}


def _fit_huber(X: np.ndarray, y: np.ndarray, cell_ids: np.ndarray) -> tuple[Any, dict[str, Any]]:
    from sklearn.linear_model import HuberRegressor

    folds = _group_folds(cell_ids)
    scores: list[dict[str, Any]] = []
    for params in HUBER_GRID:
        oof = np.full(y.shape, np.nan)
        for tr_idx, va_idx in folds:
            center, scale, Xs_tr = _standardize(X[tr_idx], cell_ids[tr_idx])
            yc, ys, ystd_tr = _standardize_target(y[tr_idx], cell_ids[tr_idx])
            est = HuberRegressor(**params)
            est.fit(Xs_tr, ystd_tr)
            Xs_va = (X[va_idx] - center) / scale
            oof[va_idx] = yc + est.predict(Xs_va) * ys
        scores.append({"params": dict(params), "cell_weighted_mae_ah": _cell_weighted_mae(y, oof, cell_ids)})
    selected = min(scores, key=lambda row: row["cell_weighted_mae_ah"])
    center, scale, Xs = _standardize(X, cell_ids)
    yc, ys, ystd = _standardize_target(y, cell_ids)
    final = HuberRegressor(**selected["params"])
    final.fit(Xs, ystd)

    def predict(Xnew: np.ndarray) -> np.ndarray:
        return yc + final.predict((Xnew - center) / scale) * ys

    return predict, {"selected_params": selected["params"], "inner_scores": scores}


def _fit_gbr(X: np.ndarray, y: np.ndarray, cell_ids: np.ndarray, loss: str) -> tuple[Any, dict[str, Any]]:
    from sklearn.ensemble import GradientBoostingRegressor

    folds = _group_folds(cell_ids)
    scores: list[dict[str, Any]] = []
    for gparams in GBR_GRID:
        params = {**GBR_BASE, "loss": loss, **gparams}
        oof = np.full(y.shape, np.nan)
        for tr_idx, va_idx in folds:
            w = _cell_weights(cell_ids[tr_idx])
            est = GradientBoostingRegressor(**params)
            est.fit(X[tr_idx], y[tr_idx], sample_weight=w)
            oof[va_idx] = est.predict(X[va_idx])
        scores.append({"params": dict(params), "cell_weighted_mae_ah": _cell_weighted_mae(y, oof, cell_ids)})
    selected = min(scores, key=lambda row: row["cell_weighted_mae_ah"])
    w = _cell_weights(cell_ids)
    final = GradientBoostingRegressor(**selected["params"])
    final.fit(X, y, sample_weight=w)

    def predict(Xnew: np.ndarray) -> np.ndarray:
        return final.predict(Xnew)

    return predict, {"selected_params": selected["params"], "inner_scores": scores}


def _oof_predict(
    fit_fn: Callable[[np.ndarray, np.ndarray, np.ndarray], tuple[Any, Any]],
    X: np.ndarray, y: np.ndarray, cell_ids: np.ndarray,
) -> np.ndarray:
    folds = _group_folds(cell_ids)
    oof = np.full(y.shape, np.nan)
    for tr_idx, va_idx in folds:
        predictor, _ = fit_fn(X[tr_idx], y[tr_idx], cell_ids[tr_idx])
        oof[va_idx] = predictor(X[va_idx])
    return oof


def _fit_stack(
    X: np.ndarray, y: np.ndarray, cell_ids: np.ndarray, linear_kind: str, tree_kind: str,
) -> tuple[Any, dict[str, Any]]:
    if linear_kind == "ridge":
        base_fn = _fit_ridge
    else:
        raise ValueError(linear_kind)
    base_predictor, base_params = base_fn(X, y, cell_ids)
    oof_base = _oof_predict(base_fn, X, y, cell_ids)
    resid = y - oof_base
    if tree_kind == "et":
        tree_predictor, tree_params = _fit_extra_trees(X, resid, cell_ids)
    else:
        raise ValueError(tree_kind)

    def predict(Xnew: np.ndarray) -> np.ndarray:
        return base_predictor(Xnew) + tree_predictor(Xnew)

    return predict, {
        "linear_kind": linear_kind,
        "tree_kind": tree_kind,
        "linear_params": base_params,
        "tree_params": tree_params,
    }


def _fit_model(
    model_key: str, X: np.ndarray, y: np.ndarray, cell_ids: np.ndarray,
) -> tuple[Any, dict[str, Any]]:
    if model_key == "et":
        p, m = _fit_extra_trees(X, y, cell_ids)
        return p, {**m, "target": "resid"}
    if model_key == "ridge":
        p, m = _fit_ridge(X, y, cell_ids)
        return p, {**m, "target": "resid"}
    if model_key == "huber":
        p, m = _fit_huber(X, y, cell_ids)
        return p, {**m, "target": "resid"}
    if model_key == "gbr_lad":
        p, m = _fit_gbr(X, y, cell_ids, "absolute_error")
        return p, {**m, "target": "resid"}
    if model_key == "stack_ridge_et":
        p, m = _fit_stack(X, y, cell_ids, "ridge", "et")
        return p, {**m, "target": "resid"}
    raise ValueError(f"unknown model_key {model_key!r}")


# --------------------------------------------------------------------------- #
# LOO driver
# --------------------------------------------------------------------------- #
def _fold_task(payload: dict[str, Any]) -> dict[str, Any]:
    model_key = payload["model_key"]
    X = payload["X"]
    y = payload["y"]
    cell_ids = payload["cell_ids"]
    prior_fade = payload["prior_fade"]
    heldout_cell = payload["heldout_cell"]
    target = payload["target"]

    tr = cell_ids != heldout_cell
    va = cell_ids == heldout_cell
    predictor, meta = _fit_model(model_key, X[tr], y[tr], cell_ids[tr])

    raw = np.asarray(predictor(X[va]), dtype=np.float64)
    if target == "resid":
        pred_delta = raw - prior_fade[va]
    else:
        pred_delta = raw

    return {
        "heldout_cell": int(heldout_cell),
        "positions": np.where(va)[0].astype(int).tolist(),
        "pred_delta_ah": pred_delta.tolist(),
        "selected_params": meta.get("selected_params"),
    }


def evaluate_loo(
    model_key: str,
    X: np.ndarray,
    y: np.ndarray,
    cell_ids: np.ndarray,
    prior_fade: np.ndarray,
    *,
    target: str,
    n_jobs: int = 8,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    cells = sorted({int(c) for c in cell_ids})
    payloads = [
        {
            "model_key": model_key,
            "X": X,
            "y": y,
            "cell_ids": cell_ids,
            "prior_fade": prior_fade,
            "heldout_cell": c,
            "target": target,
        }
        for c in cells
    ]
    pred_delta = np.full(len(y), np.nan, dtype=np.float64)
    fold_records: list[dict[str, Any]] = []
    if n_jobs <= 1 or len(cells) == 1:
        results = [_fold_task(p) for p in payloads]
    else:
        with ProcessPoolExecutor(max_workers=n_jobs) as ex:
            results = list(ex.map(_fold_task, payloads))
    for res in results:
        pos = res["positions"]
        pred_delta[pos] = res["pred_delta_ah"]
        fold_records.append({
            "heldout_cell": res["heldout_cell"],
            "selected_params": res["selected_params"],
        })
    return pred_delta, fold_records


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def _metrics(errors_mah: np.ndarray, cell_ids: np.ndarray) -> dict[str, Any]:
    abs_err = np.abs(errors_mah)
    by_cell: dict[int, list[float]] = {}
    for e, cid in zip(abs_err, cell_ids, strict=True):
        by_cell.setdefault(int(cid), []).append(float(e))
    return {
        "n": int(errors_mah.size),
        "mae_mah": float(np.mean(abs_err)),
        "cell_weighted_mae_mah": float(np.mean([np.mean(v) for v in by_cell.values()])),
        "median_abs_mah": float(np.median(abs_err)),
        "p90_abs_mah": float(np.percentile(abs_err, 90)),
        "rmse_mah": float(np.sqrt(np.mean(errors_mah**2))),
        "lt_5mah_count": int(np.sum(abs_err < 5.0)),
        "lt_5mah_rate": float(np.mean(abs_err < 5.0)),
        "lt_10mah_count": int(np.sum(abs_err < 10.0)),
        "lt_10mah_rate": float(np.mean(abs_err < 10.0)),
    }


def _slice_metrics_part1(
    errors_mah: np.ndarray, cell_ids: np.ndarray, start_rpts: np.ndarray,
) -> dict[str, Any]:
    keys = np.asarray([(int(c), int(s)) for c, s in zip(cell_ids, start_rpts, strict=True)])
    p1 = np.asarray([(c, s) in _P1_6_KEYS for c, s in keys])
    ext7 = np.asarray([(c, s) in _DEV12_EXT7_KEYS for c, s in keys])

    out: dict[str, Any] = {"all_170": _metrics(errors_mah, cell_ids)}
    if p1.any():
        p1m = _metrics(errors_mah[p1], cell_ids[p1])
        per_interval = {}
        for c, s in _P1_6_KEYS:
            idx = np.where((cell_ids == c) & (start_rpts == s))[0]
            if idx.size:
                per_interval[f"c{c}@{s}"] = float(errors_mah[idx[0]])
        p1m["per_interval_mAh"] = per_interval
        out["p1_6"] = p1m
    if ext7.any():
        e7 = errors_mah[ext7]
        out["dev12_ext7"] = {
            "mae_mah": float(np.mean(np.abs(e7))),
            "max_abs_mah": float(np.max(np.abs(e7))),
            "lt_5mah_count": int(np.sum(np.abs(e7) < 5.0)),
            "n": int(e7.size),
        }
    return out


def _slice_metrics_part2(errors_mah: np.ndarray, cell_ids: np.ndarray) -> dict[str, Any]:
    return {"all_56": _metrics(errors_mah, cell_ids)}


# --------------------------------------------------------------------------- #
# Part 1 feature-matrix assembly
# --------------------------------------------------------------------------- #
def build_part1_rows() -> tuple[list[dict[str, Any]], np.ndarray]:
    dataset = load_development_experimental_fade_dataset_7dc(
        str(DATA_DIR), split_path=str(SPLIT_PATH)
    )
    rows = dataset["rows"]
    assert len(rows) == 170, f"expected 170 dev intervals, got {len(rows)}"
    base = np.vstack(
        [np.asarray([float(r["features_23"][n]) for n in STAGE1_7DC_FEATURE_NAMES]) for r in rows]
    )
    return rows, base


def build_part1_matrix(rows: list[dict[str, Any]], base: np.ndarray, K: int) -> tuple[np.ndarray, list[str]]:
    if K == 0:
        return base, list(STAGE1_7DC_FEATURE_NAMES)
    obs = DATA_DIR / "LG_MJ1" / "observations"
    ret = DATA_DIR / "LG_MJ1" / "raw" / "retention" / "Retention.csv"
    cache = RetentionCache()
    onames = online_feature_names(K)
    online = np.zeros((len(rows), len(onames)), dtype=np.float64)
    for i, r in enumerate(rows):
        cell_id = int(r["cell_id"])
        start_rpt = int(r["start_rpt_cycle"])
        max_cycle = start_rpt + K
        _, retention = cache.get(ret, cell_id, max_cycle)
        q_start_0p1c = _read_observed_capacity(obs, cell_id=cell_id, rpt_cycle=start_rpt)
        assert q_start_0p1c is not None
        online[i] = compute_online_features(retention, start_rpt, K, q_start_0p1c)
    mat = np.hstack([base, online])
    if not np.isfinite(mat).all():
        raise ValueError(f"non-finite Part-1 feature matrix at K={K}")
    return mat, list(STAGE1_7DC_FEATURE_NAMES) + list(onames)


# --------------------------------------------------------------------------- #
# Part 2 row assembly
# --------------------------------------------------------------------------- #
def build_part2_rows() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    split = json.loads(SPLIT_PATH.read_text(encoding="utf-8"))
    dev_ids = sorted({int(v) for v in split["cell_ids"]["development"]})
    assert len(dev_ids) == 57
    obs = DATA_DIR / "LG_MJ1" / "observations"
    ret = DATA_DIR / "LG_MJ1" / "raw" / "retention" / "Retention.csv"

    rows: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    for cell_id in dev_ids:
        cap100 = _read_observed_capacity(obs, cell_id=cell_id, rpt_cycle=100)
        cap200 = _read_observed_capacity(obs, cell_id=cell_id, rpt_cycle=200)
        if cap100 is None or cap200 is None:
            skipped.append({"cell_id": cell_id, "start_rpt_cycle": 100,
                            "end_rpt_cycle": 200, "reason": "missing_or_unencodable_observation_capacity"})
            continue
        q100, v100, cap100_qv = _load_observation_qv(obs, cell_id=cell_id, rpt_cycle=100)
        assert abs(cap100_qv - cap100) < 1e-9
        history, retention100 = _load_retention_cell(ret, cell_id=cell_id, max_cycle=100)
        base_features = compute_rpt100_base_features(q100, v100, cap100, history, retention100)
        delta_q = float(cap200 - cap100)
        rows.append({
            "cell_id": cell_id,
            "start_rpt_cycle": 100,
            "end_rpt_cycle": 200,
            "base_features": base_features,
            "delta_q_obs_ah": delta_q,
        })
    meta = {
        "dev_cell_count": len(dev_ids),
        "interval_count": len(rows),
        "skipped_intervals": skipped,
    }
    return rows, meta


def build_part2_matrix(rows: list[dict[str, Any]], K: int) -> tuple[np.ndarray, list[str]]:
    base = np.vstack(
        [np.asarray([r["base_features"][n] for n in RPT100_BASE_FEATURE_NAMES]) for r in rows]
    )
    if K == 0:
        return base, list(RPT100_BASE_FEATURE_NAMES)
    obs = DATA_DIR / "LG_MJ1" / "observations"
    ret = DATA_DIR / "LG_MJ1" / "raw" / "retention" / "Retention.csv"
    cache = RetentionCache()
    onames = online_feature_names(K)
    online = np.zeros((len(rows), len(onames)), dtype=np.float64)
    for i, r in enumerate(rows):
        cell_id = int(r["cell_id"])
        _, retention = cache.get(ret, cell_id, 100 + K)
        q_start_0p1c = float(r["base_features"]["q_start_0p1c"])
        online[i] = compute_online_features(retention, 100, K, q_start_0p1c)
    mat = np.hstack([base, online])
    if not np.isfinite(mat).all():
        raise ValueError(f"non-finite Part-2 feature matrix at K={K}")
    return mat, list(RPT100_BASE_FEATURE_NAMES) + list(onames)


# --------------------------------------------------------------------------- #
# Anchor reference
# --------------------------------------------------------------------------- #
def load_anchor_reference() -> dict[str, Any]:
    report = json.loads(ANCHOR_REPORT.read_text(encoding="utf-8"))
    s1 = report["stage1_loo"]
    ref = {(int(c["cell_id"]), int(c["start_rpt_cycle"])): float(c["error_mAh"]) for c in s1["contexts"]}
    return {"mae_mah": float(s1["mae_mah"]), "lt_5mah_count": int(s1["lt_5mah_count"]),
            "lt_5mah_rate": float(s1["lt_5mah_rate"]), "contexts": ref}


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--n-jobs", type=int, default=8)
    ap.add_argument("--part", type=int, choices=(1, 2), default=0, help="0 = both")
    ap.add_argument("--out", type=str, default=str(STUDY_DIR / "study_report.json"))
    args = ap.parse_args()

    PART1_KS = (0, 5, 10, 15, 20, 25, 30, 40, 50)
    PART1_MODELS = ("ridge", "huber", "et", "gbr_lad", "stack_ridge_et")
    PART2_KS = (0, 10, 20, 25, 30, 50)
    PART2_MODELS = ("ridge", "huber", "et", "gbr_lad")

    anchor_ref = load_anchor_reference()

    # ---- Part 1 rows ----
    part1_rows, part1_base = build_part1_rows()
    p1_cell_ids = np.asarray([int(r["cell_id"]) for r in part1_rows], dtype=np.int64)
    p1_start_rpts = np.asarray([int(r["start_rpt_cycle"]) for r in part1_rows], dtype=np.int64)
    p1_y_resid = np.asarray([float(r["target_residual_ah"]) for r in part1_rows], dtype=np.float64)
    p1_y_dq = np.asarray([float(r["delta_q_obs_ah"]) for r in part1_rows], dtype=np.float64)
    p1_prior_fade = np.asarray([float(r["prior_fade_ah"]) for r in part1_rows], dtype=np.float64)

    # ---- Part 2 rows ----
    part2_rows, part2_meta = build_part2_rows()
    p2_cell_ids = np.asarray([int(r["cell_id"]) for r in part2_rows], dtype=np.int64)
    p2_y_dq = np.asarray([float(r["delta_q_obs_ah"]) for r in part2_rows], dtype=np.float64)
    p2_prior_fade = np.zeros(len(part2_rows), dtype=np.float64)

    if args.smoke:
        print("[smoke] part1 rows:", len(part1_rows), "cells:", len(set(p1_cell_ids.tolist())))
        print("[smoke] part2 rows:", len(part2_rows), "cells:", len(set(p2_cell_ids.tolist())))
        print("[smoke] part2 skipped:", part2_meta["skipped_intervals"])
        for K in (0, 5, 10, 15):
            mat, names = build_part1_matrix(part1_rows, part1_base, K)
            print(f"[smoke] part1 K={K}: shape={mat.shape} n_features={len(names)}")
        for K in (0, 10, 50):
            mat, names = build_part2_matrix(part2_rows, K)
            print(f"[smoke] part2 K={K}: shape={mat.shape} n_features={len(names)}")
        # tiny LOO smoke on 6 cells, K=0, ET only
        sub = np.isin(p1_cell_ids, [1, 2, 3, 4, 8, 9])
        X = part1_base[sub]
        pred, _ = evaluate_loo("et", X, p1_y_resid[sub], p1_cell_ids[sub],
                               p1_prior_fade[sub], target="resid", n_jobs=1)
        err = (pred - p1_y_dq[sub]) * 1000.0
        print("[smoke] et/F23 subset MAE mAh =", round(float(np.mean(np.abs(err))), 4))
        return

    report: dict[str, Any] = {
        "study": "wave4_track4a_online_assimilation_and_rpt100_study",
        "schema_version": 1,
        "compliance": {
            "dev_cells_only": True,
            "validation_cells_read": 0,
            "test_cells_read": 0,
            "cleaned_used": False,
            "roster_json_read": False,
            "max_cycle_read_eq_start_plus_K": True,
            "parameter_truth_available": False,
            "verdict_emitted": False,
        },
        "data": {
            "development_cell_count": 57,
            "part1_interval_count": len(part1_rows),
            "part1_skipped_intervals": [
                {"cell_id": 75, "start_rpt_cycle": 200, "end_rpt_cycle": 300,
                 "reason": "missing_or_unencodable_observation_capacity"},
            ],
            "part2_interval_count": len(part2_rows),
            "part2_skipped_intervals": part2_meta["skipped_intervals"],
            "source_observations": str(DATA_DIR / "LG_MJ1" / "observations"),
            "source_retention": str(DATA_DIR / "LG_MJ1" / "raw" / "retention" / "Retention.csv"),
        },
        "anchor_reference": {
            "mae_mah": anchor_ref["mae_mah"],
            "lt_5mah_count": anchor_ref["lt_5mah_count"],
            "lt_5mah_rate": anchor_ref["lt_5mah_rate"],
            "report_path": str(ANCHOR_REPORT),
        },
        "part1": {},
        "part2": {},
    }

    if args.part in (0, 1):
        for K in PART1_KS:
            mat, names = build_part1_matrix(part1_rows, part1_base, K)
            for model in PART1_MODELS:
                pred_delta, _ = evaluate_loo(
                    model, mat, p1_y_resid, p1_cell_ids, p1_prior_fade,
                    target="resid", n_jobs=args.n_jobs,
                )
                errors_mah = (pred_delta - p1_y_dq) * 1000.0
                slices = _slice_metrics_part1(errors_mah, p1_cell_ids, p1_start_rpts)
                entry = {
                    "model": model,
                    "K": K,
                    "n_features": int(mat.shape[1]),
                    "feature_names": names,
                    "target": "resid",
                    "metrics": slices,
                }
                if model == "et" and K == 0:
                    entry["anchor_reproduction"] = {
                        "reference_mae_mah": anchor_ref["mae_mah"],
                        "reproduced_mae_mah": slices["all_170"]["mae_mah"],
                        "delta_mah": float(slices["all_170"]["mae_mah"] - anchor_ref["mae_mah"]),
                    }
                report["part1"].setdefault(str(K), []).append(entry)
                print(f"[part1] K={K:2d} {model:14s} nf={mat.shape[1]:2d} "
                      f"MAE={slices['all_170']['mae_mah']:.4f} "
                      f"<5mAh={slices['all_170']['lt_5mah_count']}/170 "
                      f"p1_6={slices.get('p1_6', {}).get('mae_mah', float('nan')):.4f} "
                      f"ext7={slices.get('dev12_ext7', {}).get('mae_mah', float('nan')):.4f}",
                      flush=True)

    if args.part in (0, 2):
        for K in PART2_KS:
            mat, names = build_part2_matrix(part2_rows, K)
            for model in PART2_MODELS:
                pred_delta, _ = evaluate_loo(
                    model, mat, p2_y_dq, p2_cell_ids, p2_prior_fade,
                    target="dq", n_jobs=args.n_jobs,
                )
                errors_mah = (pred_delta - p2_y_dq) * 1000.0
                slices = _slice_metrics_part2(errors_mah, p2_cell_ids)
                entry = {
                    "model": model,
                    "K": K,
                    "n_features": int(mat.shape[1]),
                    "feature_names": names,
                    "target": "dq",
                    "metrics": slices,
                }
                report["part2"].setdefault(str(K), []).append(entry)
                print(f"[part2] K={K:2d} {model:8s} nf={mat.shape[1]:2d} "
                      f"MAE={slices['all_56']['mae_mah']:.4f} "
                      f"<5mAh={slices['all_56']['lt_5mah_count']}/56",
                      flush=True)

    out_path = Path(args.out)
    pending = out_path.with_name(f".{out_path.name}.pending")
    pending.write_text(json.dumps(report, indent=2, default=str, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(pending, out_path)
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
