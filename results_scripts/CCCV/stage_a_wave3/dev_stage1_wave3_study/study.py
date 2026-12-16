#!/usr/bin/env python3
"""Wave 3 Track 3B: Pure-Dev Stage-1 Causal Upgrade Study.

Strictly pure-development (57 cells / 170 intervals). Zero validation/test cells,
zero cleaned/, zero lookahead. Three causal hypotheses are tested against the
promoted 7D-C baseline (F_curated23 | resid | ExtraTrees):

  1. F_accel     -- multi-RPT 2nd-order fade acceleration (reads Q(r-200)).
  2. F_ica_1c    -- causal 0.1C voltage-window + dQ/dV degradation, plus
                    within-block 1C acceleration ([r-40,r] vs [r-90,r-50]).
  3. Hybrid      -- Ridge/Huber/GBR, residual-boosting stacks, convex blends.

All models use a strict 57-cell leave-one-cell-out outer loop with inner 5-fold
GroupKFold (groups = whole cell) restricted to the 56 training cells ONLY.

This module is read-only w.r.t. src/, configs/, model/, tests/: it imports the
existing identification_7d module for the shared causal readers/feature helpers
but never edits them. All outputs land in this directory.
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
    _load_observation_qv,
    _load_retention_prefix,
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
DEV12 = tuple(
    [(cell_id, 200, 300) for cell_id in (9, 10, 14, 29, 48, 55, 69, 79)]
    + [(cell_id, 300, 400) for cell_id in (9, 10, 13, 29, 36, 48, 50, 80)]
    + [(cell_id, 400, 500) for cell_id in (13, 14, 36, 50, 55, 69, 79, 80)]
)
_CONTEXT30_KEYS = frozenset((c, s) for c, s, e in (*P1_6, *DEV12))
_P1_6_KEYS = frozenset((c, s) for c, s, e in P1_6)

# ---- New causal feature definitions ----
F_ACCEL_NAMES = (
    "fade_prev2",
    "fade_accel",
    "fade_accel_ratio",
    "prev2_is_D",
    "prev2_is_H",
    "cum_fade_200",
    "has_prev2",
)
F_ICA_NAMES = (
    "ica_d_high",
    "ica_d_mid",
    "ica_d_low",
    "ica_high_share",
    "ica_mid_share",
    "ica_low_share",
    "ica_low_high_ratio",
    "ica_dv_peak",
    "ica_h_peak_ratio",
    "ica_1c_block_accel",
    "ica_1c_late_slope",
    "ica_1c_early_slope",
)

# ---- Model hyperparameter grids ----
RIDGE_ALPHAS = tuple(float(v) for v in DEFAULT_LAMBDAS)  # (1e-3 ... 1e3)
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
BLEND_WS = tuple(round(v, 3) for v in np.linspace(0.0, 1.0, 21))


def _sev_map() -> dict[str, float]:
    return {"M": 0.0, "D": 1.0, "H": 2.0}


def _band_stats(q: np.ndarray, v: np.ndarray) -> dict[str, float]:
    return {
        "high": _band_capacity(q, v, 3.85, 4.20),
        "mid": _band_capacity(q, v, 3.55, 3.85),
        "low": _band_capacity(q, v, 2.50, 3.55),
    }


@dataclass
class CellCache:
    """Per-cell cached causal readers (observations Q-V + retention prefixes)."""

    qv_stats: dict[tuple[int, int], dict[str, float]] = None  # type: ignore[assignment]
    band: dict[tuple[int, int], dict[str, float]] = None  # type: ignore[assignment]
    capacity: dict[tuple[int, int], float] = None  # type: ignore[assignment]
    retention: dict[tuple[int, int], dict[int, float]] = None  # type: ignore[assignment]
    history: dict[tuple[int, int], str] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.qv_stats is None:
            self.qv_stats = {}
            self.band = {}
            self.capacity = {}
            self.retention = {}
            self.history = {}


def _get_qv_stats(cache: CellCache, obs: Path, cell_id: int, rpt: int) -> dict[str, float]:
    key = (cell_id, rpt)
    if key not in cache.qv_stats:
        q, v, cap = _load_observation_qv(obs, cell_id=cell_id, rpt_cycle=rpt)
        cache.qv_stats[key] = _single_qv_stats(q, v)
        cache.band[key] = _band_stats(q, v)
        cache.capacity[key] = float(cap)
    return cache.qv_stats[key]


def _get_capacity(cache: CellCache, obs: Path, cell_id: int, rpt: int) -> float | None:
    if rpt <= 0:
        return None
    key = (cell_id, rpt)
    if key not in cache.capacity:
        cache.capacity[key] = _read_observed_capacity(obs, cell_id=cell_id, rpt_cycle=rpt)
    return cache.capacity[key]


def _get_retention(
    cache: CellCache, ret: Path, cell_id: int, start_rpt: int
) -> tuple[str, dict[int, float]]:
    key = (cell_id, start_rpt)
    if key not in cache.retention:
        history, values = _load_retention_prefix(ret, cell_id=cell_id, start_rpt_cycle=start_rpt)
        cache.retention[key] = values
        cache.history[key] = history
    return cache.history[key], cache.retention[key]


def _compute_accel_features(
    cache: CellCache, obs: Path, ret: Path, cell_id: int, start_rpt: int,
    prior_fade_ah: float,
) -> dict[str, float]:
    """7 causal 2nd-order fade-acceleration features. Q(r-200) read causally.

    Neutral fallback (has_prev2=0) when Q(r-200) is unavailable (start_rpt==200 or
    a genuinely missing RPT). No future imputation.
    """
    q_prev2 = _get_capacity(cache, obs, cell_id, start_rpt - 200)
    history, _ = _get_retention(cache, ret, cell_id, start_rpt)
    stage_index = start_rpt // 100
    has_prev2 = 1.0 if q_prev2 is not None else 0.0
    fade_prev1 = float(prior_fade_ah)

    if q_prev2 is not None and stage_index >= 2:
        q_prev1 = _get_capacity(cache, obs, cell_id, start_rpt - 100)
        assert q_prev1 is not None
        fade_prev2 = float(q_prev1 - q_prev2)
        prev2_protocol = history[stage_index - 2]
        prev2_is_D = float(prev2_protocol == "D")
        prev2_is_H = float(prev2_protocol == "H")
        cum_fade_200 = float(q_prev2 - _get_capacity(cache, obs, cell_id, start_rpt))  # type: ignore[operator]
    else:
        fade_prev2 = fade_prev1
        prev2_is_D = 0.0
        prev2_is_H = 0.0
        cum_fade_200 = fade_prev1

    fade_accel = fade_prev1 - fade_prev2
    fade_accel_ratio = fade_prev1 / max(fade_prev2, 0.005)
    return {
        "fade_prev2": fade_prev2,
        "fade_accel": fade_accel,
        "fade_accel_ratio": fade_accel_ratio,
        "prev2_is_D": prev2_is_D,
        "prev2_is_H": prev2_is_H,
        "cum_fade_200": cum_fade_200,
        "has_prev2": has_prev2,
    }


def _compute_ica_features(
    cache: CellCache, obs: Path, ret: Path, cell_id: int, start_rpt: int,
) -> dict[str, float]:
    """12 causal voltage-window / dQ/dV / within-block-1C-acceleration features."""
    qv_r = _get_qv_stats(cache, obs, cell_id, start_rpt)
    qv_p = _get_qv_stats(cache, obs, cell_id, start_rpt - 100)
    band_r = cache.band[(cell_id, start_rpt)]
    band_p = cache.band[(cell_id, start_rpt - 100)]
    cap_r = cache.capacity[(cell_id, start_rpt)]
    cap_p = cache.capacity[(cell_id, start_rpt - 100)]

    d_high = band_r["high"] - band_p["high"]
    d_mid = band_r["mid"] - band_p["mid"]
    d_low = band_r["low"] - band_p["low"]
    total_fade = max(cap_p - cap_r, 1e-4)

    history, retention = _get_retention(cache, ret, cell_id, start_rpt)
    q_r = retention[start_rpt]
    q_r40 = retention[start_rpt - 40]
    q_r50 = retention[start_rpt - 50]
    q_r90 = retention[start_rpt - 90]
    late_slope = (q_r - q_r40) / 40.0
    early_slope = (q_r50 - q_r90) / 40.0

    return {
        "ica_d_high": d_high,
        "ica_d_mid": d_mid,
        "ica_d_low": d_low,
        "ica_high_share": d_high / total_fade,
        "ica_mid_share": d_mid / total_fade,
        "ica_low_share": d_low / total_fade,
        "ica_low_high_ratio": d_low / max(abs(d_high), 1e-4),
        "ica_dv_peak": float(qv_r["ic_v"] - qv_p["ic_v"]),
        "ica_h_peak_ratio": float(qv_r["ic_max"] / qv_p["ic_max"]),
        "ica_1c_block_accel": late_slope - early_slope,
        "ica_1c_late_slope": late_slope,
        "ica_1c_early_slope": early_slope,
    }


# --------------------------------------------------------------------------- #
# Feature-matrix assembly
# --------------------------------------------------------------------------- #
def load_rows() -> list[dict[str, Any]]:
    dataset = load_development_experimental_fade_dataset_7dc(
        str(DATA_DIR), split_path=str(SPLIT_PATH)
    )
    return dataset["rows"]


def build_all_features(rows: Sequence[Mapping[str, Any]]) -> dict[str, np.ndarray]:
    """Return dict of feature matrices, each aligned to ``rows`` order."""
    obs = DATA_DIR / "LG_MJ1" / "observations"
    ret = DATA_DIR / "LG_MJ1" / "raw" / "retention" / "Retention.csv"
    cache = CellCache()

    base = np.vstack(
        [np.asarray([float(r["features_23"][n]) for n in STAGE1_7DC_FEATURE_NAMES]) for r in rows]
    )
    accel = np.zeros((len(rows), len(F_ACCEL_NAMES)), dtype=np.float64)
    ica = np.zeros((len(rows), len(F_ICA_NAMES)), dtype=np.float64)

    for i, r in enumerate(rows):
        cell_id = int(r["cell_id"])
        start_rpt = int(r["start_rpt_cycle"])
        prior_fade_ah = float(r["prior_fade_ah"])
        a = _compute_accel_features(cache, obs, ret, cell_id, start_rpt, prior_fade_ah)
        accel[i] = [a[n] for n in F_ACCEL_NAMES]
        c = _compute_ica_features(cache, obs, ret, cell_id, start_rpt)
        ica[i] = [c[n] for n in F_ICA_NAMES]

    f23 = base
    f23_accel = np.hstack([base, accel])
    f23_ica = np.hstack([base, ica])
    f23_accel_ica = np.hstack([base, accel, ica])

    for mat in (f23, f23_accel, f23_ica, f23_accel_ica):
        if not np.isfinite(mat).all():
            raise ValueError("non-finite feature matrix encountered")

    return {
        "F_curated23": f23,
        "F23_accel": f23_accel,
        "F23_ica": f23_ica,
        "F23_accel_ica": f23_accel_ica,
    }


# --------------------------------------------------------------------------- #
# Linear / tree / hybrid model fitting (all with inner GroupKFold(5) by cell)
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


def _fit_extra_trees(X: np.ndarray, y: np.ndarray, cell_ids: np.ndarray) -> tuple[Any, dict[str, Any]]:
    """Mirror the promoted 7D-C ExtraTrees inner-CV + refit exactly."""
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


def _standardize_target(y: np.ndarray, cell_ids: np.ndarray) -> tuple[float, float, np.ndarray]:
    w = _cell_weights(cell_ids)
    center = float(np.sum(y * w))
    variance = float(np.sum(((y - center) ** 2) * w))
    scale = math.sqrt(variance) if variance > 0.0 else 1.0
    return center, scale, (y - center) / scale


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
    """Out-of-fold predictions via the SAME GroupKFold(5) split, for stacking/blend."""
    folds = _group_folds(cell_ids)
    oof = np.full(y.shape, np.nan)
    for tr_idx, va_idx in folds:
        predictor, _ = fit_fn(X[tr_idx], y[tr_idx], cell_ids[tr_idx])
        oof[va_idx] = predictor(X[va_idx])
    return oof


def _fit_extra_trees_fixed(
    X: np.ndarray, y: np.ndarray, cell_ids: np.ndarray, params: dict[str, Any],
) -> tuple[Any, dict[str, Any]]:
    from sklearn.ensemble import ExtraTreesRegressor

    w = _cell_weights(cell_ids)
    final = ExtraTreesRegressor(**params)
    final.fit(X, y, sample_weight=w)

    def predict(Xnew: np.ndarray) -> np.ndarray:
        return final.predict(Xnew)

    return predict, {"params": dict(params)}


def _fit_ridge_fixed(
    X: np.ndarray, y: np.ndarray, cell_ids: np.ndarray, alpha: float,
) -> tuple[Any, dict[str, Any]]:
    from sklearn.linear_model import Ridge

    center, scale, Xs = _standardize(X, cell_ids)
    w = _cell_weights(cell_ids)
    final = Ridge(alpha=alpha)
    final.fit(Xs, y, sample_weight=w)

    def predict(Xnew: np.ndarray) -> np.ndarray:
        return final.predict((Xnew - center) / scale)

    return predict, {"alpha": alpha}


def _fit_huber_fixed(
    X: np.ndarray, y: np.ndarray, cell_ids: np.ndarray, params: dict[str, Any],
) -> tuple[Any, dict[str, Any]]:
    from sklearn.linear_model import HuberRegressor

    center, scale, Xs = _standardize(X, cell_ids)
    yc, ys, ystd = _standardize_target(y, cell_ids)
    final = HuberRegressor(**params)
    final.fit(Xs, ystd)

    def predict(Xnew: np.ndarray) -> np.ndarray:
        return yc + final.predict((Xnew - center) / scale) * ys

    return predict, {"params": dict(params)}


def _fit_stack(
    X: np.ndarray, y: np.ndarray, cell_ids: np.ndarray, linear_kind: str, tree_kind: str,
) -> tuple[Any, dict[str, Any]]:
    """Two-stage additive residual model: linear base + tree on OOF residuals."""
    if linear_kind == "ridge":
        base_fn = _fit_ridge
    elif linear_kind == "huber":
        base_fn = _fit_huber
    else:
        raise ValueError(linear_kind)
    base_predictor, base_params = base_fn(X, y, cell_ids)
    oof_base = _oof_predict(base_fn, X, y, cell_ids)
    resid = y - oof_base
    if tree_kind == "et":
        tree_predictor, tree_params = _fit_extra_trees(X, resid, cell_ids)
    elif tree_kind == "gbr":
        tree_predictor, tree_params = _fit_gbr(X, resid, cell_ids, "absolute_error")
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


def _fit_blend(
    X: np.ndarray, y: np.ndarray, cell_ids: np.ndarray, linear_kind: str,
) -> tuple[Any, dict[str, Any]]:
    """Nested-CV convex blend w*Linear + (1-w)*ExtraTrees, w selected on inner GroupKFold(5)."""
    if linear_kind == "ridge":
        linear_fn = _fit_ridge
    elif linear_kind == "huber":
        linear_fn = _fit_huber
    else:
        raise ValueError(linear_kind)
    linear_predictor, linear_params = linear_fn(X, y, cell_ids)
    tree_predictor, tree_params = _fit_extra_trees(X, y, cell_ids)

    # OOF predictions with FIXED (already selected) hyperparameters -- the blend
    # weight is the only thing swept on the inner GroupKFold(5).
    selected_et_params = dict(tree_params["selected_params"])
    if linear_kind == "ridge":
        selected_alpha = float(linear_params["selected_params"]["alpha"])
        oof_linear = _oof_predict(
            lambda Xtr, ytr, ctr: _fit_ridge_fixed(Xtr, ytr, ctr, selected_alpha),
            X, y, cell_ids,
        )
    else:
        selected_linear_params = dict(linear_params["selected_params"])
        oof_linear = _oof_predict(
            lambda Xtr, ytr, ctr: _fit_huber_fixed(Xtr, ytr, ctr, selected_linear_params),
            X, y, cell_ids,
        )
    oof_tree = _oof_predict(
        lambda Xtr, ytr, ctr: _fit_extra_trees_fixed(Xtr, ytr, ctr, selected_et_params),
        X, y, cell_ids,
    )

    best_w, best_score = 1.0, math.inf
    for w in BLEND_WS:
        blended = w * oof_linear + (1.0 - w) * oof_tree
        score = _cell_weighted_mae(y, blended, cell_ids)
        if score < best_score:
            best_w, best_score = float(w), float(score)

    def predict(Xnew: np.ndarray) -> np.ndarray:
        return best_w * linear_predictor(Xnew) + (1.0 - best_w) * tree_predictor(Xnew)

    return predict, {
        "linear_kind": linear_kind,
        "best_w": best_w,
        "linear_params": linear_params,
        "tree_params": tree_params,
    }


def _fit_model(
    model_key: str, X: np.ndarray, y: np.ndarray, cell_ids: np.ndarray,
) -> tuple[Any, dict[str, Any]]:
    """Return (predictor, meta). ``target`` tells how to recover delta_q."""
    if model_key == "et":
        predictor, meta = _fit_extra_trees(X, y, cell_ids)
        return predictor, {**meta, "target": "resid"}
    if model_key == "ridge_resid":
        p, m = _fit_ridge(X, y, cell_ids)
        return p, {**m, "target": "resid"}
    if model_key == "ridge_dq":
        p, m = _fit_ridge(X, y, cell_ids)
        return p, {**m, "target": "dq"}
    if model_key == "huber_resid":
        p, m = _fit_huber(X, y, cell_ids)
        return p, {**m, "target": "resid"}
    if model_key == "huber_dq":
        p, m = _fit_huber(X, y, cell_ids)
        return p, {**m, "target": "dq"}
    if model_key == "gbr_lad":
        p, m = _fit_gbr(X, y, cell_ids, "absolute_error")
        return p, {**m, "target": "resid"}
    if model_key == "gbr_huber":
        p, m = _fit_gbr(X, y, cell_ids, "huber")
        return p, {**m, "target": "resid"}
    if model_key == "stack_ridge_et":
        p, m = _fit_stack(X, y, cell_ids, "ridge", "et")
        return p, {**m, "target": "resid"}
    if model_key == "stack_huber_et":
        p, m = _fit_stack(X, y, cell_ids, "huber", "et")
        return p, {**m, "target": "resid"}
    if model_key == "stack_ridge_gbr":
        p, m = _fit_stack(X, y, cell_ids, "ridge", "gbr")
        return p, {**m, "target": "resid"}
    if model_key == "blend_ridge_et":
        p, m = _fit_blend(X, y, cell_ids, "ridge")
        return p, {**m, "target": "resid"}
    if model_key == "blend_huber_et":
        p, m = _fit_blend(X, y, cell_ids, "huber")
        return p, {**m, "target": "resid"}
    raise ValueError(f"unknown model_key {model_key!r}")


def _fit_topk_et(
    X: np.ndarray, y: np.ndarray, cell_ids: np.ndarray, top_k: int,
) -> tuple[Any, dict[str, Any]]:
    """Per-fold top-K feature pruning by ExtraTrees importance, then ET(resid)."""
    from sklearn.ensemble import ExtraTreesRegressor

    w = _cell_weights(cell_ids)
    probe = ExtraTreesRegressor(
        criterion="absolute_error", n_estimators=60, random_state=0, n_jobs=1,
        max_depth=None, min_samples_leaf=2, max_features=1.0,
    )
    probe.fit(X, y, sample_weight=w)
    order = np.argsort(probe.feature_importances_)[::-1]
    keep = np.sort(order[:top_k])
    predictor, meta = _fit_extra_trees(X[:, keep], y, cell_ids)

    def predict(Xnew: np.ndarray) -> np.ndarray:
        return predictor(Xnew[:, keep])

    return predict, {**meta, "target": "resid", "top_k": top_k, "kept_features": keep.tolist()}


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
    top_k = payload.get("top_k")

    tr = cell_ids != heldout_cell
    va = cell_ids == heldout_cell
    if top_k is not None:
        predictor, meta = _fit_topk_et(X[tr], y[tr], cell_ids[tr], top_k)
    else:
        predictor, meta = _fit_model(model_key, X[tr], y[tr], cell_ids[tr])

    raw = np.asarray(predictor(X[va]), dtype=np.float64)
    if meta["target"] == "resid":
        pred_delta = raw - prior_fade[va]
    else:
        pred_delta = raw

    val_positions = np.where(va)[0].astype(int).tolist()
    return {
        "heldout_cell": int(heldout_cell),
        "positions": val_positions,
        "pred_delta_ah": pred_delta.tolist(),
        "selected_params": meta.get("selected_params"),
        "meta_keys": sorted(meta.keys()),
    }


def evaluate_loo(
    model_key: str,
    X: np.ndarray,
    y: np.ndarray,
    cell_ids: np.ndarray,
    prior_fade: np.ndarray,
    *,
    top_k: int | None = None,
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
            "top_k": top_k,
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


def _slice_metrics(
    errors_mah: np.ndarray, cell_ids: np.ndarray, start_rpts: np.ndarray, dq_ah: np.ndarray,
) -> dict[str, Any]:
    keys = np.asarray([(int(c), int(s)) for c, s in zip(cell_ids, start_rpts, strict=True)])
    ctx30 = np.asarray([(c, s) in _CONTEXT30_KEYS for c, s in keys])
    p1 = np.asarray([(c, s) in _P1_6_KEYS for c, s in keys])
    knee = np.abs(dq_ah) * 1000.0 >= 60.0

    out: dict[str, Any] = {}
    out["all_170"] = _metrics(errors_mah, cell_ids)
    if ctx30.any():
        out["context30"] = _metrics(errors_mah[ctx30], cell_ids[ctx30])
    if p1.any():
        p1m = _metrics(errors_mah[p1], cell_ids[p1])
        p1_errors = {}
        for c, s in _P1_6_KEYS:
            idx = np.where((cell_ids == c) & (start_rpts == s))[0]
            if idx.size:
                p1_errors[f"c{c}@{s}"] = float(errors_mah[idx[0]])
        p1m["per_interval_mAh"] = p1_errors
        out["p1_6"] = p1m
    if knee.any():
        out["knee_ge60"] = _metrics(errors_mah[knee], cell_ids[knee])
        out["knee_max_abs_mah"] = float(np.max(np.abs(errors_mah[knee])))
    return out


# --------------------------------------------------------------------------- #
# Anchor reproduction check
# --------------------------------------------------------------------------- #
def load_anchor_reference() -> dict[str, float]:
    report = json.loads(ANCHOR_REPORT.read_text(encoding="utf-8"))
    ctx = report["stage1_loo"]["contexts"]
    ref = {(int(c["cell_id"]), int(c["start_rpt_cycle"])): float(c["error_mAh"]) for c in ctx}
    return ref


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="tiny local smoke run (few cells)")
    ap.add_argument("--n-jobs", type=int, default=8)
    ap.add_argument("--out", type=str, default=str(STUDY_DIR / "study_report.json"))
    args = ap.parse_args()

    rows = load_rows()
    cell_ids = np.asarray([int(r["cell_id"]) for r in rows], dtype=np.int64)
    start_rpts = np.asarray([int(r["start_rpt_cycle"]) for r in rows], dtype=np.int64)
    y_resid = np.asarray([float(r["target_residual_ah"]) for r in rows], dtype=np.float64)
    y_dq = np.asarray([float(r["delta_q_obs_ah"]) for r in rows], dtype=np.float64)
    prior_fade = np.asarray([float(r["prior_fade_ah"]) for r in rows], dtype=np.float64)

    feature_matrices = build_all_features(rows)

    anchor_ref = load_anchor_reference()
    anchor_keys = {(int(r["cell_id"]), int(r["start_rpt_cycle"])) for r in rows}
    assert anchor_keys == set(anchor_ref), "anchor reference key mismatch"

    runs: list[dict[str, Any]] = []

    def run_model(model_key: str, feat_name: str, X: np.ndarray, y: np.ndarray,
                  top_k: int | None = None) -> None:
        pred_delta, folds = evaluate_loo(
            model_key, X, y, cell_ids, prior_fade, top_k=top_k, n_jobs=args.n_jobs,
        )
        errors_mah = (pred_delta - y_dq) * 1000.0
        slices = _slice_metrics(errors_mah, cell_ids, start_rpts, y_dq)
        runs.append({
            "model": model_key,
            "feature_set": feat_name,
            "n_features": int(X.shape[1]),
            "target": "resid" if top_k is None and "dq" not in model_key else (
                "dq" if "dq" in model_key else "resid"
            ),
            "top_k": top_k,
            "metrics": slices,
            "fold_count": len(folds),
        })
        print(
            f"[run] {model_key:16s} {feat_name:16s} n_feat={X.shape[1]:2d} "
            f"MAE={slices['all_170']['mae_mah']:.4f} "
            f"p1_6={slices.get('p1_6', {}).get('mae_mah', float('nan')):.4f}",
            flush=True,
        )

    # Determine run set.
    if args.smoke:
        # Small smoke: anchor ET + ridge on F23, limited to a few held-out cells.
        cells = sorted({int(c) for c in cell_ids})[:8]
        smoke_mask = np.isin(cell_ids, cells)
        X = feature_matrices["F_curated23"][smoke_mask]
        y = y_resid[smoke_mask]
        cid = cell_ids[smoke_mask]
        pf = prior_fade[smoke_mask]
        pred_delta, _ = evaluate_loo("et", X, y, cid, pf, n_jobs=1)
        err = (pred_delta - y_dq[smoke_mask]) * 1000.0
        print("[smoke] et/F23 MAE over", len(err), "intervals =", round(float(np.mean(np.abs(err))), 4))
        print("[smoke] feature matrix shapes:",
              {k: v.shape for k, v in feature_matrices.items()})
        print("[smoke] anchor reference n =", len(anchor_ref))
        return

    # 1. ExtraTrees (resid) across all feature sets (core ablation + anchor).
    for feat_name, X in feature_matrices.items():
        run_model("et", feat_name, X, y_resid)

    # 2. Compact top-K pruned subset (<=25) on the full 42-feature matrix.
    run_model("et", "F_top25", feature_matrices["F23_accel_ica"], y_resid, top_k=25)

    # 3. Linear + GBR + hybrid models on F23 and F23_accel_ica.
    for feat_name in ("F_curated23", "F23_accel_ica"):
        X = feature_matrices[feat_name]
        for model_key in (
            "ridge_resid", "ridge_dq", "huber_resid", "huber_dq",
            "gbr_lad", "gbr_huber",
            "stack_ridge_et", "stack_huber_et", "stack_ridge_gbr",
            "blend_ridge_et", "blend_huber_et",
        ):
            run_model(model_key, feat_name, X, y_resid if "dq" not in model_key else y_dq)

    # Reproduction check for the anchor.
    anchor_run = next(r for r in runs if r["model"] == "et" and r["feature_set"] == "F_curated23")
    repro_mae = anchor_run["metrics"]["all_170"]["mae_mah"]
    ref_mae = float(np.mean([abs(v) for v in anchor_ref.values()]))
    anchor_run["reproduction"] = {
        "reference_report_mae_mah": ref_mae,
        "reproduced_mae_mah": repro_mae,
        "delta_mah": float(repro_mae - ref_mae),
    }

    report = {
        "study": "wave3_track3b_dev_stage1_causal_upgrade",
        "schema_version": 1,
        "compliance": {
            "dev_cells_only": True,
            "validation_cells_read": 0,
            "test_cells_read": 0,
            "cleaned_used": False,
            "future_cycles_gt_start_rpt_used": False,
            "parameter_truth_available": False,
            "verdict_emitted": False,
        },
        "data": {
            "development_cell_count": int(len(set(cell_ids))),
            "interval_count": int(len(rows)),
            "skipped_intervals": [
                {"cell_id": 75, "start_rpt_cycle": 200, "end_rpt_cycle": 300,
                 "reason": "missing_or_unencodable_observation_capacity"},
            ],
            "context30_count": int(np.sum([(int(r["cell_id"]), int(r["start_rpt_cycle"])) in _CONTEXT30_KEYS for r in rows])),
            "p1_6_count": int(np.sum([(int(r["cell_id"]), int(r["start_rpt_cycle"])) in _P1_6_KEYS for r in rows])),
            "knee_ge60_count": int(np.sum(np.abs(y_dq) * 1000.0 >= 60.0)),
            "source_observations": str(DATA_DIR / "LG_MJ1" / "observations"),
            "source_retention": str(DATA_DIR / "LG_MJ1" / "raw" / "retention" / "Retention.csv"),
        },
        "feature_names": {
            "base": list(STAGE1_7DC_FEATURE_NAMES),
            "accel": list(F_ACCEL_NAMES),
            "ica": list(F_ICA_NAMES),
        },
        "anchor_reference": {
            "mae_mah": ref_mae,
            "report_path": str(ANCHOR_REPORT),
        },
        "runs": runs,
    }

    out_path = Path(args.out)
    pending = out_path.with_name(f".{out_path.name}.pending")
    pending.write_text(
        json.dumps(report, indent=2, default=str, allow_nan=False) + "\n", encoding="utf-8"
    )
    os.replace(pending, out_path)
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
