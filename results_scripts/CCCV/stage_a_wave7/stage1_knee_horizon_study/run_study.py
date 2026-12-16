#!/usr/bin/env python3
"""Wave 7 Track 7A -- Pure-Dev Stage-1 Knee Representation & Online Horizon /
Dual-Checkpoint Study.

Investigate why ``7D-E (K=20)`` still misses late-onset knee intervals
(20/170 pure-dev intervals >10 mAh, max 31.77 mAh, knee MAE 5.29 mAh), and test
principled, compact, strictly causal pure-dev upgrades:

  Part 1 -- Error anatomy of the ``7D-E (K=20)`` baseline (170 intervals, 57 cells).
  Part 2 -- Compact feature / target / model ablation across K in {20,30,40,50}
            under a strict 57-cell nested Group-LOO (paired Wilcoxon vs baseline).
  Part 3 -- Offline Stage-2 control-authority / saturation / dual-checkpoint
            feasibility on the cached pure-dev 30-context 6-anchor DFN pool.
  Part 4 -- Continuous multi-interval rollout (56 cells, scored at RPT500).

STRICT COMPLIANCE
  * Read ONLY the 57 development cells of configs/internal/sbi_0p1c_real_split.json.
  * NEVER read validation/test cells, roster.json, or cleaned/.
  * Model features read Retention.csv only through ``start_rpt + K`` (asserted).
    Part 1's *diagnostic* error-anatomy table additionally reads the full 100-cycle
    interval retention to report the true post-K 1C drops -- it feeds NO model and
    is explicitly flagged (``diagnostic_lookahead_read``), exactly as the observed
    ``delta_q_obs_ah`` (the RPT+100 endpoint) is itself future data used for scoring.
  * Nested Group-LOO: all scaling / OOF residual / hyperparameters inside the 56
    training cells of each fold (zero leakage across folds).
  * Zero new DFN / PyBaMM solves.

This module is read-only w.r.t. src/, configs/, model/, Workthrough.md, Achieve.md.
All outputs land in this directory.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[4]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

DATA_DIR = Path(os.environ.get("BETABATTERY_DATA_DIR", REPO_ROOT / "data"))
RESULTS_DIR = Path(os.environ.get("BETABATTERY_RESULTS_DIR", REPO_ROOT / "results"))
SPLIT_PATH = REPO_ROOT / "configs" / "internal" / "sbi_0p1c_real_split.json"
FIT_REPORT_7DE = (
    RESULTS_DIR / "CCCV" / "stage_a_wave4" / "model_7de_fit" / "seven_d_fit_report_7de.json"
)
WAVE4_REPORT = (
    RESULTS_DIR / "CCCV" / "stage_a_wave4" / "online_assimilation_and_rpt100_study"
    / "study_report.json"
)
WAVE6_REPORT = (
    RESULTS_DIR / "CCCV" / "stage_a_wave6" / "track_bd_diagnostic_and_rollout"
    / "study_report.json"
)
OUT_DIR = RESULTS_DIR / "CCCV" / "stage_a_wave7" / "stage1_knee_horizon_study"

from identification_7d import cccv_interval_model as M  # noqa: E402

NOM = M.NOMINAL_CAPACITY_AH
CURATED23 = list(M.STAGE1_7DC_FEATURE_NAMES)
KNEE_MAH = 45.0  # |delta_q_obs| >= 45 mAh / 100 cycles => knee segment

P1_6 = (
    (60, 200, 300), (77, 200, 300), (33, 300, 400),
    (47, 300, 400), (8, 400, 500), (21, 400, 500),
)
DEV12_EXT7 = (
    (9, 300), (10, 300), (29, 300),
    (69, 200), (69, 400), (80, 300), (80, 400),
)
_P1_6_KEYS = frozenset((c, s) for c, s, e in P1_6)
_DEV12_EXT7_KEYS = frozenset((c, s) for c, s in DEV12_EXT7)

# Fixed hyperparameters (identical to Wave 6 Track BD baseline so the only thing
# that varies across arms is the feature / target / base-learner, not tuning).
RIDGE_ALPHA = 0.01
ET_RES = {"criterion": "absolute_error", "n_estimators": 200, "random_state": 0,
          "n_jobs": 1, "max_depth": None, "min_samples_leaf": 2, "max_features": 1.0}
ET_K0 = {"criterion": "absolute_error", "n_estimators": 200, "random_state": 0,
         "n_jobs": 1, "max_depth": None, "min_samples_leaf": 2, "max_features": 1.0}
ET_RPT100_K0 = {"criterion": "absolute_error", "n_estimators": 200, "random_state": 0,
                "n_jobs": 1, "max_depth": 8, "min_samples_leaf": 2, "max_features": 1.0}
ET_RPT100_K20 = {"criterion": "absolute_error", "n_estimators": 200, "random_state": 0,
                 "n_jobs": 1, "max_depth": 4, "min_samples_leaf": 2, "max_features": 0.6}
HUBER_PARAMS = {"alpha": 1e-2, "epsilon": 1.35}
GBR_L1 = {"loss": "absolute_error", "n_estimators": 100, "max_depth": 3,
          "learning_rate": 0.1, "min_samples_leaf": 2, "subsample": 1.0, "random_state": 0}

KS = (20, 30, 40, 50)


# --------------------------------------------------------------------------- #
# Small helpers
# --------------------------------------------------------------------------- #
def _read_observed_capacity(obs_dir: Path, cell_id: int, rpt: int) -> float | None:
    return M._read_observed_capacity(obs_dir, cell_id=cell_id, rpt_cycle=rpt)


def _cell_weights(cells: np.ndarray) -> np.ndarray:
    counts = {int(c): int(np.sum(cells == c)) for c in np.unique(cells)}
    return np.asarray([1.0 / (len(counts) * counts[int(c)]) for c in cells], dtype=np.float64)


def _metrics(errors_mah: np.ndarray) -> dict[str, Any]:
    e = np.abs(np.asarray(errors_mah, dtype=np.float64))
    if e.size == 0:
        return {"n": 0}
    return {
        "n": int(e.size),
        "mae_mah": float(np.mean(e)),
        "rmse_mah": float(np.sqrt(np.mean(e ** 2))),
        "median_mah": float(np.median(e)),
        "p90_mah": float(np.percentile(e, 90)),
        "max_mah": float(np.max(e)),
        "lt_5mAh": int(np.sum(e < 5)),
        "lt_5mAh_rate": float(np.mean(e < 5)),
        "lt_10mAh": int(np.sum(e < 10)),
        "lt_10mAh_rate": float(np.mean(e < 10)),
    }


def _wilcoxon_paired(a: np.ndarray, b: np.ndarray) -> float | None:
    try:
        from scipy.stats import wilcoxon
        diff = np.abs(np.asarray(a, dtype=np.float64)) - np.abs(np.asarray(b, dtype=np.float64))
        diff = diff[np.isfinite(diff)]
        if diff.size < 3 or np.all(diff == 0):
            return None
        return float(wilcoxon(diff).pvalue)
    except Exception:
        return None


# --------------------------------------------------------------------------- #
# Causal readers
# --------------------------------------------------------------------------- #
class RetentionCache:
    def __init__(self) -> None:
        self.data: dict[tuple[int, int], dict[int, float]] = {}
        self.ret = DATA_DIR / "LG_MJ1" / "raw" / "retention" / "Retention.csv"

    def get(self, cell_id: int, max_cycle: int) -> dict[int, float]:
        key = (cell_id, max_cycle)
        if key not in self.data:
            _hist, values, max_read = M._load_retention_through_cycle(
                self.ret, cell_id=cell_id, max_cycle=max_cycle
            )
            if max_read > max_cycle:
                raise AssertionError("retention reader crossed its causal horizon")
            self.data[key] = values
        return self.data[key]


def _load_retention_diagnostic(cell_id: int, max_cycle: int) -> dict[int, float]:
    """Diagnostic-only full-interval retention reader (feeds NO model)."""
    ret = DATA_DIR / "LG_MJ1" / "raw" / "retention" / "Retention.csv"
    with ret.open("r", encoding="utf-8-sig", newline="") as handle:
        first = handle.readline()
        second = handle.readline()
        if not first or not second:
            raise ValueError(f"Retention.csv missing headers: {ret}")
        if M._csv_field(first, cell_id) != str(cell_id):
            raise ValueError(f"cell column {cell_id} not registered")
        values: dict[int, float] = {}
        for expected in range(1, max_cycle + 1):
            line = handle.readline()
            if not line:
                raise ValueError(f"Retention.csv ends before cycle {expected}")
            values[expected] = float(M._csv_field(line, cell_id))
    return values


# --------------------------------------------------------------------------- #
# Transient-clean feature engineering (compact, <=8 features)
# --------------------------------------------------------------------------- #
TC_FEATURE_NAMES = (
    "tc_transient_1_10",   # reversible post-RPT transient magnitude (q[r+1]-q[r+10])
    "tc_drift_slope",      # irreversible post-transient drift slope over [r+10..r+K]
    "tc_mid_slope",        # mid-window slope [r+10 .. r+10+(K-10)//2]
    "tc_tail_slope",       # late-tail slope [r+max(10,K-12) .. r+K]
    "tc_tail_accel",       # tail_slope - mid_slope  (late-onset acceleration)
    "tc_extrap_lin",       # damped linear tail extrapolation (non-concave-up)
    "tc_slope_ratio_prior",# drift_slope / previous-block tail slope [r-80..r]
    "tc_knee_onset",       # max(0, -tail_accel) non-negative knee-onset indicator
)


def _slope(xs: np.ndarray, ys: np.ndarray) -> float:
    return float(np.polyfit(xs, ys, 1)[0])


def compute_transient_clean_features(
    retention: Mapping[int, float], start_rpt: int, K: int
) -> dict[str, float]:
    r = start_rpt

    def q(c: int) -> float:
        return float(retention[c])

    transient = q(r + 1) - q(r + 10)
    xs_drift = np.arange(r + 10, r + K + 1, dtype=np.float64)
    drift_slope = _slope(xs_drift, np.asarray([q(int(x)) for x in xs_drift]))

    mid_end = r + 10 + (K - 10) // 2
    xs_mid = np.arange(r + 10, mid_end + 1, dtype=np.float64)
    mid_slope = _slope(xs_mid, np.asarray([q(int(x)) for x in xs_mid]))

    tail_start = r + max(10, K - 12)
    xs_tail = np.arange(tail_start, r + K + 1, dtype=np.float64)
    tail_slope = _slope(xs_tail, np.asarray([q(int(x)) for x in xs_tail]))

    tail_accel = tail_slope - mid_slope
    extrap_lin = -drift_slope * float(100 - 10)

    xs_prior = np.arange(r - 80, r + 1, dtype=np.float64)
    prior_slope = _slope(xs_prior, np.asarray([q(int(x)) for x in xs_prior]))
    slope_ratio = drift_slope / prior_slope if abs(prior_slope) > 1e-12 else 0.0

    out = {
        "tc_transient_1_10": transient,
        "tc_drift_slope": drift_slope,
        "tc_mid_slope": mid_slope,
        "tc_tail_slope": tail_slope,
        "tc_tail_accel": tail_accel,
        "tc_extrap_lin": extrap_lin,
        "tc_slope_ratio_prior": slope_ratio,
        "tc_knee_onset": float(max(0.0, -tail_accel)),
    }
    assert tuple(out) == TC_FEATURE_NAMES
    if not all(math.isfinite(v) for v in out.values()):
        raise ValueError("non-finite transient-clean feature")
    return out


# --------------------------------------------------------------------------- #
# 0.1C Q-V low-V tail features (compact, 3 features)
# --------------------------------------------------------------------------- #
QV_TAIL_NAMES = ("qv_tail_band_low", "qv_tail_dqdv_max", "qv_tail_v_at_peak")


def compute_qv_tail_features(q: np.ndarray, v: np.ndarray) -> dict[str, float]:
    band_low = M._band_capacity(q, v, 2.5, 3.0)
    v_grid = np.linspace(2.55, 3.30, 76)
    q_grid = np.interp(v_grid, v[::-1], q[::-1])
    dqdv = np.gradient(q_grid, v_grid[1] - v_grid[0])
    idx = int(np.argmax(dqdv))
    out = {
        "qv_tail_band_low": float(band_low),
        "qv_tail_dqdv_max": float(dqdv[idx]),
        "qv_tail_v_at_peak": float(v_grid[idx]),
    }
    assert tuple(out) == QV_TAIL_NAMES
    if not all(math.isfinite(v) for v in out.values()):
        raise ValueError("non-finite Q-V tail feature")
    return out


# --------------------------------------------------------------------------- #
# Dataset assembly (170 dev intervals + feature cache)
# --------------------------------------------------------------------------- #
def build_stage1_rows() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    ds = M.load_development_experimental_fade_dataset_7dc(
        str(DATA_DIR), split_path=str(SPLIT_PATH)
    )
    rows = ds["rows"]
    assert len(rows) == 170, f"expected 170 dev intervals, got {len(rows)}"
    obs_dir = DATA_DIR / "LG_MJ1" / "observations"
    cache = RetentionCache()
    for r in rows:
        cell_id = int(r["cell_id"])
        start_rpt = int(r["start_rpt_cycle"])
        q_start = _read_observed_capacity(obs_dir, cell_id, start_rpt)
        assert q_start is not None
        r["q_start_0p1c"] = float(q_start)
        # per-K online + transient-clean features (causal to r+K)
        r["_online"] = {}
        r["_tc"] = {}
        for K in KS:
            retention = cache.get(cell_id, start_rpt + K)
            r["_online"][K] = M._online_features_7de(retention, start_rpt, K, q_start)
            r["_tc"][K] = compute_transient_clean_features(retention, start_rpt, K)
        # Q-V tail features (start-RPT 0.1C Q-V, causal)
        qv = M._load_observation_qv(obs_dir, cell_id=cell_id, rpt_cycle=start_rpt)
        r["_qv_tail"] = compute_qv_tail_features(qv[0], qv[1])
        # diagnostic full-interval 1C retention (feeds NO model)
        r["_retention_full"] = _load_retention_diagnostic(cell_id, start_rpt + 100)
    return rows, ds["skipped_intervals"]


def online_names(K: int) -> list[str]:
    return list(M._online_feature_names_7de(K))


def feature_matrix(rows: list[dict[str, Any]], K: int, feature_set: str) -> tuple[np.ndarray, list[str]]:
    if feature_set == "base":
        extra_names = online_names(K)
        extra = np.vstack([
            [r["_online"][K][n] for n in extra_names] for r in rows
        ])
        names = CURATED23 + extra_names
    elif feature_set == "tc":
        names = CURATED23 + list(TC_FEATURE_NAMES)
        extra = np.vstack([
            [r["_tc"][K][n] for n in TC_FEATURE_NAMES] for r in rows
        ])
    elif feature_set == "tc_qv":
        names = CURATED23 + list(TC_FEATURE_NAMES) + list(QV_TAIL_NAMES)
        extra = np.vstack([
            [r["_tc"][K][n] for n in TC_FEATURE_NAMES] + [r["_qv_tail"][n] for n in QV_TAIL_NAMES]
            for r in rows
        ])
    else:
        raise ValueError(f"unknown feature_set {feature_set!r}")
    base = np.vstack([[r["features_23"][n] for n in CURATED23] for r in rows])
    mat = np.hstack([base, extra])
    if not np.isfinite(mat).all():
        raise ValueError(f"non-finite matrix for feature_set={feature_set} K={K}")
    return mat, names


def target_and_offset(
    rows: list[dict[str, Any]], K: int, target: str
) -> tuple[np.ndarray, np.ndarray]:
    dq = np.asarray([r["delta_q_obs_ah"] for r in rows], dtype=np.float64)
    if target == "resid":
        prior = np.asarray([r["prior_fade_ah"] for r in rows], dtype=np.float64)
        return dq + prior, prior
    if target == "1c":
        ext = np.asarray([r["_tc"][K]["tc_extrap_lin"] for r in rows], dtype=np.float64)
        return dq + ext, ext
    raise ValueError(f"unknown target {target!r}")


# --------------------------------------------------------------------------- #
# Fixed-hyperparameter learners + leave-one-cell-out driver
# --------------------------------------------------------------------------- #
def _fit_predict_ridge_et(alpha: float, et_params: Mapping[str, Any]):
    from sklearn.ensemble import ExtraTreesRegressor
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import GroupKFold

    def fit_predict(Xtr, ytr, cells_tr, Xva):
        center, scale, Xs = M._weighted_standardize_matrix(Xtr, cells_tr)
        w = _cell_weights(cells_tr)
        ridge = Ridge(alpha=float(alpha))
        ridge.fit(Xs, ytr, sample_weight=w)
        folds = list(GroupKFold(n_splits=5).split(Xtr, np.zeros(len(ytr)), groups=cells_tr))
        oof = np.full(len(ytr), np.nan, dtype=np.float64)
        for tri, vai in folds:
            c, s, xs = M._weighted_standardize_matrix(Xtr[tri], cells_tr[tri])
            rr = Ridge(alpha=float(alpha))
            rr.fit(xs, ytr[tri], sample_weight=_cell_weights(cells_tr[tri]))
            oof[vai] = rr.predict((Xtr[vai] - c) / s)
        et = ExtraTreesRegressor(**dict(et_params))
        et.fit(Xtr, ytr - oof, sample_weight=w)
        return ridge.predict((Xva - center) / scale) + et.predict(Xva)
    return fit_predict


def _fit_predict_et(et_params: Mapping[str, Any]):
    from sklearn.ensemble import ExtraTreesRegressor

    def fit_predict(Xtr, ytr, cells_tr, Xva):
        est = ExtraTreesRegressor(**dict(et_params))
        est.fit(Xtr, ytr, sample_weight=_cell_weights(cells_tr))
        return est.predict(Xva)
    return fit_predict


def _fit_predict_ridge(alpha: float):
    from sklearn.linear_model import Ridge

    def fit_predict(Xtr, ytr, cells_tr, Xva):
        center, scale, Xs = M._weighted_standardize_matrix(Xtr, cells_tr)
        est = Ridge(alpha=float(alpha))
        est.fit(Xs, ytr, sample_weight=_cell_weights(cells_tr))
        return est.predict((Xva - center) / scale)
    return fit_predict


def _fit_predict_huber(params: Mapping[str, Any]):
    from sklearn.linear_model import HuberRegressor

    def fit_predict(Xtr, ytr, cells_tr, Xva):
        center, scale, Xs = M._weighted_standardize_matrix(Xtr, cells_tr)
        yc = float(np.sum(ytr * _cell_weights(cells_tr)))
        ys = float(np.sqrt(np.sum(((ytr - yc) ** 2) * _cell_weights(cells_tr)))) or 1.0
        est = HuberRegressor(**dict(params))
        est.fit(Xs, (ytr - yc) / ys)
        return yc + est.predict((Xva - center) / scale) * ys
    return fit_predict


def _fit_predict_gbr_l1(params: Mapping[str, Any]):
    from sklearn.ensemble import GradientBoostingRegressor

    def fit_predict(Xtr, ytr, cells_tr, Xva):
        est = GradientBoostingRegressor(**dict(params))
        est.fit(Xtr, ytr, sample_weight=_cell_weights(cells_tr))
        return est.predict(Xva)
    return fit_predict


def _learner(model: str):
    if model == "ridge_et":
        return _fit_predict_ridge_et(RIDGE_ALPHA, ET_RES)
    if model == "et":
        return _fit_predict_et(ET_RES)
    if model == "ridge":
        return _fit_predict_ridge(RIDGE_ALPHA)
    if model == "huber":
        return _fit_predict_huber(HUBER_PARAMS)
    if model == "gbr_l1":
        return _fit_predict_gbr_l1(GBR_L1)
    raise ValueError(f"unknown model {model!r}")


def loo_delta(
    X: np.ndarray, y: np.ndarray, cells: np.ndarray, offset: np.ndarray, model: str
) -> np.ndarray:
    fit_predict = _learner(model)
    pred_delta = np.full(len(y), np.nan, dtype=np.float64)
    for heldout in np.unique(cells):
        tr = cells != heldout
        va = cells == heldout
        raw = fit_predict(X[tr], y[tr], cells[tr], X[va])
        pred_delta[va] = raw - offset[va]
    return pred_delta


# --------------------------------------------------------------------------- #
# Metrics slicing
# --------------------------------------------------------------------------- #
def slice_metrics(err_mah: np.ndarray, cells: np.ndarray, starts: np.ndarray,
                  dq_obs: np.ndarray) -> dict[str, Any]:
    knee = np.abs(dq_obs) * 1000.0 >= KNEE_MAH
    keys = np.asarray([(int(c), int(s)) for c, s in zip(cells, starts, strict=True)])
    ext7 = np.asarray([(c, s) in _DEV12_EXT7_KEYS for c, s in keys])
    out: dict[str, Any] = {
        "all_170": _metrics(err_mah),
        "knee": _metrics(err_mah[knee]),
        "normal": _metrics(err_mah[~knee]),
        "knee_threshold_mAh": KNEE_MAH,
        "knee_count": int(np.sum(knee)),
    }
    if ext7.any():
        e7 = err_mah[ext7]
        out["dev12_ext7"] = {
            "mae_mah": float(np.mean(np.abs(e7))),
            "max_mah": float(np.max(np.abs(e7))),
            "n": int(e7.size),
        }
    return out


# --------------------------------------------------------------------------- #
# Part 1: baseline reproduction + error anatomy
# --------------------------------------------------------------------------- #
def run_part1(rows: list[dict[str, Any]]):
    cells = np.asarray([r["cell_id"] for r in rows], dtype=np.int64)
    starts = np.asarray([r["start_rpt_cycle"] for r in rows], dtype=np.int64)
    dq = np.asarray([r["delta_q_obs_ah"] for r in rows], dtype=np.float64)

    X, names = feature_matrix(rows, 20, "base")
    y, offset = target_and_offset(rows, 20, "resid")
    pred = loo_delta(X, y, cells, offset, "ridge_et")
    err = (pred - dq) * 1000.0
    m = slice_metrics(err, cells, starts, dq)
    m["feature_names"] = names
    m["n_features"] = len(names)

    # Top-15 worst errors with full-interval 1C drop diagnostics (diagnostic only).
    order = np.argsort(-np.abs(err))
    top = []
    for i in order[:15]:
        r = rows[int(i)]
        ret = r["_retention_full"]
        s = int(r["start_rpt_cycle"])
        bins = {}
        for lo, hi in ((1, 10), (10, 20), (20, 30), (30, 40), (40, 50), (50, 100)):
            bins[f"[{lo}..{hi}]"] = float(ret[s + lo] - ret[s + hi]) * 1000.0
        top.append({
            "cell_id": int(r["cell_id"]),
            "start_rpt": s,
            "protocol": str(r.get("protocol", "")),
            "dQ_obs_mAh": float(dq[i]) * 1000.0,
            "dQ_pred_mAh": float(pred[i]) * 1000.0,
            "err_mAh": float(err[i]),
            "knee_flag": bool(abs(dq[i]) * 1000.0 >= KNEE_MAH),
            "drops_1c_mAh": bins,
        })
    return {
        "baseline_7de_k20_metrics": m,
        "top15_worst": top,
        "crosscheck": _crosscheck_baseline(m),
    }


def _crosscheck_baseline(m: dict[str, Any]) -> dict[str, Any]:
    out = {"reproduced_mae_mah": m["all_170"]["mae_mah"]}
    try:
        w6 = json.loads(WAVE6_REPORT.read_text(encoding="utf-8"))
        p1 = w6["part1_z_hetero_ablation"]["arms"]["7de_k20"]["full"]
        out["wave6_7de_k20_mae_mah"] = p1["mae_mah"]
        out["delta_vs_wave6_mah"] = m["all_170"]["mae_mah"] - p1["mae_mah"]
    except Exception as exc:  # noqa: BLE001
        out["wave6_error"] = repr(exc)
    try:
        w4 = json.loads(WAVE4_REPORT.read_text(encoding="utf-8"))
        for entry in w4["part1"].get("20", []):
            if entry["model"] == "stack_ridge_et":
                out["wave4_stack_ridge_et_k20_mae_mah"] = entry["metrics"]["all_170"]["mae_mah"]
                out["delta_vs_wave4_mah"] = m["all_170"]["mae_mah"] - entry["metrics"]["all_170"]["mae_mah"]
    except Exception as exc:  # noqa: BLE001
        out["wave4_error"] = repr(exc)
    return out


# --------------------------------------------------------------------------- #
# Part 2: ablation arms
# --------------------------------------------------------------------------- #
ARM_SPECS = [
    # (arm, feature_set, target, model, tag)
    ("a0_base_resid_ridge_et", "base", "resid", "ridge_et", "A0 baseline (7de K)"),
    ("a1_tc_resid_ridge_et", "tc", "resid", "ridge_et", "A1 transient-clean"),
    ("a2_tc_1c_ridge_et", "tc", "1c", "ridge_et", "A2 1C-extrap anchor target"),
    ("a3_base_resid_huber", "base", "resid", "huber", "A3 base Huber"),
    ("a3_base_resid_gbr_l1", "base", "resid", "gbr_l1", "A3 base GBR-L1"),
    ("a3_tc_resid_huber", "tc", "resid", "huber", "A3 tc Huber"),
    ("a3_tc_1c_huber", "tc", "1c", "huber", "A3 tc+1C Huber"),
    ("a3_tc_1c_gbr_l1", "tc", "1c", "gbr_l1", "A3 tc+1C GBR-L1"),
    ("a3_tc_1c_ridge", "tc", "1c", "ridge", "A3 tc+1C plain Ridge"),
    ("a4_tc_qv_resid_ridge_et", "tc_qv", "resid", "ridge_et", "A4 tc+QV-tail"),
    ("a4_tc_qv_1c_ridge_et", "tc_qv", "1c", "ridge_et", "A4 tc+QV-tail + 1C target"),
]


def run_part2(rows: list[dict[str, Any]]):
    cells = np.asarray([r["cell_id"] for r in rows], dtype=np.int64)
    starts = np.asarray([r["start_rpt_cycle"] for r in rows], dtype=np.int64)
    dq = np.asarray([r["delta_q_obs_ah"] for r in rows], dtype=np.float64)

    results: dict[str, Any] = {}
    # cache baseline errors per K for paired tests
    baseline_err_by_k: dict[int, np.ndarray] = {}
    arm_err_by_k: dict[str, dict[int, np.ndarray]] = {}

    for K in KS:
        results[str(K)] = {}
        for arm, fset, target, model, tag in ARM_SPECS:
            X, names = feature_matrix(rows, K, fset)
            y, offset = target_and_offset(rows, K, target)
            pred = loo_delta(X, y, cells, offset, model)
            err = (pred - dq) * 1000.0
            m = slice_metrics(err, cells, starts, dq)
            m["feature_names"] = names
            m["n_features"] = len(names)
            m["tag"] = tag
            entry = {
                "arm": arm, "K": K, "feature_set": fset, "target": target,
                "model": model, "metrics": m,
                "errors_mAh": [float(v) for v in err],
                "predicted_delta_q_ah": [float(v) for v in pred],
            }
            results[str(K)][arm] = entry
            arm_err_by_k.setdefault(arm, {})[K] = err
            if arm == "a0_base_resid_ridge_et":
                baseline_err_by_k[K] = err
            print(f"[part2] K={K:2d} {arm:22s} MAE={m['all_170']['mae_mah']:.4f} "
                  f"knee={m['knee']['mae_mah']:.4f} <5={m['all_170']['lt_5mAh']}/170 "
                  f"<10={m['all_170']['lt_10mAh']}/170", flush=True)

    # paired Wilcoxon vs baseline K=20 and vs same-K baseline
    base20 = baseline_err_by_k.get(20)
    for K in KS:
        for arm, fset, target, model, tag in ARM_SPECS:
            err = arm_err_by_k[arm][K]
            p_vs_k20 = _wilcoxon_paired(err, base20) if base20 is not None else None
            p_vs_samek = (_wilcoxon_paired(err, baseline_err_by_k[K])
                          if K in baseline_err_by_k and arm != "a0_base_resid_ridge_et" else None)
            results[str(K)][arm]["paired_wilcoxon_vs_baseline_k20"] = p_vs_k20
            results[str(K)][arm]["paired_wilcoxon_vs_baseline_sameK"] = p_vs_samek

    # per-interval predictions keyed (arm, K) -> (cell,start)->delta for Part 3/4
    pred_map: dict[str, dict[tuple[int, int], float]] = {}
    for arm, _f, _t, _m, _tag in ARM_SPECS:
        for K in KS:
            key = f"{arm}__K{K}"
            pred_map[key] = {
                (int(cells[i]), int(starts[i])): results[str(K)][arm]["predicted_delta_q_ah"][i]
                for i in range(len(rows))
            }
    return results, pred_map


# --------------------------------------------------------------------------- #
# Part 3: offline Stage-2 control-authority / saturation / dual-checkpoint
# --------------------------------------------------------------------------- #
def _invert_cubic(target: float, base: float, linear: float, quadratic: float,
                  cubic: float) -> dict[str, Any]:
    """Invert y = base + lin u + quad u^2 + cub u^3 for u in [0,1] (strictly decreasing)."""
    def y(u: float) -> float:
        return base + linear * u + quadratic * u * u + cubic * u * u * u

    y0, y1 = y(0.0), y(1.0)
    if target >= y0:
        return {"u": 0.0, "saturated": True, "side": "lower"}
    if target <= y1:
        return {"u": 1.0, "saturated": True, "side": "upper"}
    lo, hi = 0.0, 1.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if y(mid) > target:
            lo = mid
        else:
            hi = mid
    return {"u": 0.5 * (lo + hi), "saturated": False, "side": "none"}


U_MIN = M.EXTENDED_ANCHOR_D_SEI_LOG10[0]      # -17.75
U_MAX = M.EXTENDED_ANCHOR_D_SEI_LOG10[-1]     # -16.25


def _u_to_dsei(u: float) -> float:
    return U_MIN + u * (U_MAX - U_MIN)


def run_part3(rows: list[dict[str, Any]], pred_map: dict[str, dict[tuple[int, int], float]]):
    report = json.loads(FIT_REPORT_7DE.read_text(encoding="utf-8"))
    contexts = report["strict_double_loo_k20"]["contexts"]
    obs_dir = DATA_DIR / "LG_MJ1" / "observations"

    # map (cell, start) -> row index for observed dq and stage-1 LOO preds
    row_index = {(int(r["cell_id"]), int(r["start_rpt_cycle"])): i for i, r in enumerate(rows)}

    alpha_base = {20: 0.80, 30: 0.70, 40: 0.60, 50: 0.50}  # (100-K)/100 placeholder

    results: dict[str, Any] = {
        "n_contexts": len(contexts),
        "n_cells": len({int(c["cell_id"]) for c in contexts}),
        "alpha_k_parameterized": alpha_base,
        "alpha_sensitivity": 0.04,
        "note_170_surrogate": (
            "Full 170-interval 6-anchor surrogate requires per-cell mean_log10_l_sei_m and "
            "accessible_wetted_fraction (DFN-derived, not cached); saturation/ramp are "
            "quantified on the 30 exact cached DFN contexts only. Track 7B supplies exact "
            "DFN alpha_K."
        ),
        "arms": {},
    }

    arms = {
        "single_K20": ("a0_base_resid_ridge_et", 20),
        "single_K30": ("a0_base_resid_ridge_et", 30),
        "single_K40": ("a0_base_resid_ridge_et", 40),
        "single_K50": ("a0_base_resid_ridge_et", 50),
        "dual_K20_40": ("a0_base_resid_ridge_et", 40),
        "dual_K20_50": ("a0_base_resid_ridge_et", 50),
    }

    for arm_name, (base_arm, K2) in arms.items():
        recs = []
        for ctx in contexts:
            cid = int(ctx["cell_id"])
            rpt = int(ctx["start_rpt_cycle"])
            key = (cid, rpt)
            pred = ctx["prediction"]
            e0 = float(ctx["actual_e100_mAh"]) / 1000.0
            b0 = float(pred["b0_ah"])
            dq_0_20 = float(pred["dq_sim_0_20_ah"])
            d_sei_k0 = float(pred["d_sei_k0_log10"])
            base = float(pred["stage2_baseline_u0_ah"])
            lin = float(pred["stage2_linear_ah"])
            quad = float(pred["stage2_quadratic_ah"])
            cub = float(pred["stage2_cubic_ah"])
            actual_sim = float(ctx["interpolated_actual_delta_q_sim_ah"])
            obs_dq = None
            if key in row_index:
                obs_dq = float(rows[row_index[key]]["delta_q_obs_ah"])

            if arm_name.startswith("single_"):
                K = int(arm_name.split("_")[1][1:])
                pred_dq = pred_map[f"{base_arm}__K{K}"].get(key)
                target = (pred_dq - e0) if pred_dq is not None else None
                inv = _invert_cubic(target, base, lin, quad, cub) if target is not None else None
                d_sei = _u_to_dsei(inv["u"]) if inv else None
                d_sei_prev = d_sei_k0
            else:  # dual K1=20 -> K2
                K = K2
                pred_dq_20 = pred_map[f"{base_arm}__K20"].get(key)
                pred_dq_K2 = pred_map[f"{base_arm}__K{K2}"].get(key)
                if pred_dq_20 is not None:
                    t20 = (pred_dq_20 - e0 - dq_0_20) / 0.7725 + b0
                    inv20 = _invert_cubic(t20, base, lin, quad, cub)
                    d_sei_k20 = _u_to_dsei(inv20["u"])
                else:
                    d_sei_k20 = None
                alpha2 = alpha_base[K2]
                if pred_dq_K2 is not None and d_sei_k20 is not None:
                    # residual-correct remaining (K2 -> terminal) signal at alpha_K2
                    t2 = b0 + (pred_dq_K2 - e0 - dq_0_20) / alpha2
                    inv = _invert_cubic(t2, base, lin, quad, cub)
                    d_sei = _u_to_dsei(inv["u"])
                else:
                    inv = None
                    d_sei = None
                d_sei_prev = d_sei_k20

            rec = {
                "cell_id": cid,
                "start_rpt": rpt,
                "d_sei": d_sei,
                "d_sei_prev": d_sei_prev,
                "saturated": inv["saturated"] if inv else None,
                "saturation_side": inv["side"] if inv else None,
                "delta_dex": (d_sei - d_sei_prev) if (d_sei is not None and d_sei_prev is not None) else None,
                "pred_delta_q_obs_ah": pred_dq_20 if arm_name.startswith("dual") else
                    (pred_map[f"{base_arm}__K{K}"].get(key) if not arm_name.startswith("dual") else pred_dq_K2),
                "obs_delta_q_obs_ah": obs_dq,
                "e0_ah": e0,
                "actual_delta_q_sim_ah": actual_sim,
            }
            if obs_dq is not None and rec["pred_delta_q_obs_ah"] is not None:
                rec["end_to_end_err_mAh"] = (rec["pred_delta_q_obs_ah"] - obs_dq) * 1000.0
            else:
                rec["end_to_end_err_mAh"] = None
            recs.append(rec)

        ee = np.asarray([r["end_to_end_err_mAh"] for r in recs if r["end_to_end_err_mAh"] is not None])
        dseis = np.asarray([r["d_sei"] for r in recs if r["d_sei"] is not None])
        upper = float(np.mean(dseis >= -16.25)) if dseis.size else float("nan")
        lower = float(np.mean(dseis <= -17.75)) if dseis.size else float("nan")
        ramp = np.asarray([r["delta_dex"] for r in recs if r["delta_dex"] is not None])
        ramp_down = float(np.mean(ramp < -0.12)) if ramp.size else float("nan")
        results["arms"][arm_name] = {
            "n": len(recs),
            "end_to_end": _metrics(ee) if ee.size else {"n": 0},
            "upper_saturation_rate": upper,
            "lower_saturation_rate": lower,
            "downward_ramp_rate": ramp_down,
            "contexts": recs,
        }
        print(f"[part3] {arm_name:12s} end2end MAE="
              f"{results['arms'][arm_name]['end_to_end'].get('mae_mah', float('nan')):.4f} "
              f"upper={upper:.3f} lower={lower:.3f} ramp={ramp_down:.3f}", flush=True)
    return results


# --------------------------------------------------------------------------- #
# Part 4: continuous multi-interval rollout (56 cells, scored at RPT500)
# --------------------------------------------------------------------------- #
def run_part4(rows: list[dict[str, Any]], pred_map: dict[str, dict[tuple[int, int], float]]):
    dev_cells = sorted({int(r["cell_id"]) for r in rows})
    obs_dir = DATA_DIR / "LG_MJ1" / "observations"

    # RPT100 -> 200 baseline predictions (7de_rpt100_k20), needed for origin_100 path
    r100_pred = _rpt100_k20_predictions(dev_cells)

    arms = [
        ("a0_base_resid_ridge_et", 20),
        ("a1_tc_resid_ridge_et", 20),
        ("a2_tc_1c_ridge_et", 20),
        ("a0_base_resid_ridge_et", 30),
        ("a0_base_resid_ridge_et", 40),
        ("a0_base_resid_ridge_et", 50),
        ("a2_tc_1c_ridge_et", 50),
    ]

    rollout: dict[str, Any] = {"arms": {}}
    for arm, K in arms:
        src = pred_map[f"{arm}__K{K}"]
        for origin in (100, 200):
            checkpoints = list(range(origin + 100, 501, 100))
            starts = list(range(origin, 500, 100))
            acc_err: dict[int, list[float]] = {}
            single_err: dict[int, list[float]] = {}
            n_cells = 0
            for cid in dev_cells:
                qs = {c: _read_observed_capacity(obs_dir, cid, c) for c in [origin] + checkpoints}
                if any(v is None for v in qs.values()):
                    continue
                qhat = float(qs[origin])
                ok = True
                for s, e in zip(starts, checkpoints, strict=True):
                    if s == 100:
                        delta = r100_pred.get((cid, s))
                    else:
                        delta = src.get((cid, s))
                    if delta is None:
                        ok = False
                        break
                    single_err.setdefault(e, []).append(abs((qs[s] + delta - qs[e])) * 1000.0)
                    qhat = qhat + delta
                    acc_err.setdefault(e, []).append(abs(qhat - qs[e]) * 1000.0)
                if not ok:
                    continue
                n_cells += 1
            if n_cells == 0:
                continue
            rollout["arms"].setdefault(f"{arm}__K{K}", {})[f"origin_{origin}"] = {
                "n_cells": n_cells,
                "checkpoints": {
                    str(c): {
                        "rollout": _metrics(np.asarray(acc_err[c])),
                        "single_interval": _metrics(np.asarray(single_err[c])),
                    }
                    for c in checkpoints
                },
            }
    return rollout


def _rpt100_k20_predictions(dev_cells: list[int]) -> dict[tuple[int, int], float]:
    obs_dir = DATA_DIR / "LG_MJ1" / "observations"
    rows: list[dict[str, Any]] = []
    for cid in dev_cells:
        q100 = _read_observed_capacity(obs_dir, cid, 100)
        q200 = _read_observed_capacity(obs_dir, cid, 200)
        if q100 is None or q200 is None:
            continue
        f = M.extract_cccv_7de_rpt100_features(cell_id=cid, data_dir=str(DATA_DIR), horizon_k=20)
        rows.append({"cell_id": cid, "features": f, "delta_q_obs_ah": float(q200 - q100)})
    names = list(M.STAGE1_7DE_RPT100_K20_FEATURE_NAMES)
    X = np.vstack([[r["features"][n] for n in names] for r in rows])
    y = np.asarray([r["delta_q_obs_ah"] for r in rows], dtype=np.float64)
    cells = np.asarray([r["cell_id"] for r in rows], dtype=np.int64)
    fit_predict = _fit_predict_et(ET_RPT100_K20)
    out: dict[tuple[int, int], float] = {}
    for heldout in np.unique(cells):
        tr = cells != heldout
        va = cells == heldout
        pred = fit_predict(X[tr], y[tr], cells[tr], X[va])
        for i, pos in enumerate(np.where(va)[0]):
            out[(int(rows[pos]["cell_id"]), 100)] = float(pred[i])
    return out


# --------------------------------------------------------------------------- #
# Report assembly
# --------------------------------------------------------------------------- #
def _headline_arms(part2: dict[str, Any]) -> list[str]:
    lines = []
    for K in KS:
        base = part2[str(K)]["a0_base_resid_ridge_et"]["metrics"]["all_170"]["mae_mah"]
        best = None
        for arm, e in part2[str(K)].items():
            mae = e["metrics"]["all_170"]["mae_mah"]
            if best is None or mae < best[1]:
                best = (arm, mae)
        lines.append(f"K={K}: baseline={base:.3f} best={best[0]}={best[1]:.3f} mAh")
    return lines


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--parts", type=str, default="1,2,3,4")
    ap.add_argument("--out", type=str, default=str(OUT_DIR / "study_report.json"))
    args = ap.parse_args()

    parts = {int(p) for p in args.parts.split(",") if p.strip()}
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    split = json.loads(SPLIT_PATH.read_text(encoding="utf-8"))
    dev_cells = sorted(int(v) for v in split["cell_ids"]["development"])
    assert len(dev_cells) == 57

    rows, skipped = build_stage1_rows()

    if args.smoke:
        print("[smoke] rows:", len(rows), "cells:", len({r["cell_id"] for r in rows}))
        cells = np.asarray([r["cell_id"] for r in rows], dtype=np.int64)
        starts = np.asarray([r["start_rpt_cycle"] for r in rows], dtype=np.int64)
        dq = np.asarray([r["delta_q_obs_ah"] for r in rows], dtype=np.float64)
        for K in (20, 50):
            X, names = feature_matrix(rows, K, "base")
            y, off = target_and_offset(rows, K, "resid")
            print(f"[smoke] K={K} base X={X.shape} y={y.shape} n_features={len(names)}")
            Xt, namest = feature_matrix(rows, K, "tc")
            print(f"[smoke] K={K} tc X={Xt.shape} n_features={len(namest)}")
        # tiny LOO smoke (6 cells) on K=20 base
        sub = np.isin(cells, [1, 2, 3, 4, 8, 9])
        X, names = feature_matrix(rows, 20, "base")
        y, off = target_and_offset(rows, 20, "resid")
        pred = loo_delta(X[sub], y[sub], cells[sub], off[sub], "ridge_et")
        err = (pred - dq[sub]) * 1000.0
        print("[smoke] 6-cell K=20 base MAE mAh =", round(float(np.mean(np.abs(err))), 4))
        return 0

    report: dict[str, Any] = {
        "status": "completed",
        "schema_version": 1,
        "study": "wave7_track7a_stage1_knee_horizon_study",
        "dev_cells_only": True,
        "development_cell_count": 57,
        "validation_cells_read": 0,
        "test_cells_read": 0,
        "roster_json_read": False,
        "cleaned_data_read": False,
        "zero_new_dfn_solves": True,
        "parameter_truth_available": False,
        "verdict_emitted": False,
        "exact_waveform_match": False,
        "release_ready": False,
        "diagnostic_lookahead_read": True,
        "diagnostic_lookahead_note": (
            "Part 1 error-anatomy table reads the full 100-cycle interval 1C retention "
            "to report true post-K drops; feeds NO model (features are causal to r+K)."
        ),
        "development_cell_ids": dev_cells,
        "skipped_intervals": skipped,
        "data": {
            "source_observations": str(DATA_DIR / "LG_MJ1" / "observations"),
            "source_retention": str(DATA_DIR / "LG_MJ1" / "raw" / "retention" / "Retention.csv"),
        },
    }

    part2_results: dict[str, Any] = {}
    pred_map: dict[str, dict[tuple[int, int], float]] = {}

    if 1 in parts:
        report["part1_error_anatomy"] = run_part1(rows)
    if 2 in parts:
        part2_results, pred_map = run_part2(rows)
        report["part2_ablation"] = part2_results
        report["part2_headline"] = _headline_arms(part2_results)
    if 3 in parts:
        report["part3_stage2_offline"] = run_part3(rows, pred_map)
    if 4 in parts:
        report["part4_rollout"] = run_part4(rows, pred_map)

    report["compliance"] = {
        "dev_cells_only": True,
        "validation_cells_read": 0,
        "test_cells_read": 0,
        "roster_json_read": False,
        "cleaned_data_read": False,
        "zero_new_dfn_solves": True,
        "parameter_truth_available": False,
        "verdict_emitted": False,
        "exact_waveform_match": False,
        "release_ready": False,
        "causal_feature_horizon": "start_rpt + K (asserted via _load_retention_through_cycle)",
    }

    out_path = Path(args.out)
    pending = out_path.with_name(f".{out_path.name}.pending")
    pending.write_text(json.dumps(report, indent=1, default=str, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(pending, out_path)
    print(f"wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
