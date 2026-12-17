#!/usr/bin/env python3
"""Fit zero-leakage 9-train-cell 41D Layer-2 capacity residual surrogate (pre-registered B2 fallback)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import tempfile

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from identification_11d.endpoint_shared import compute_file_sha256
import identification_11d.layer2_qeq as l2_qeq


TRAIN_9_CELLS = frozenset({9, 10, 13, 36, 48, 50, 55, 69, 80})


def _cell_equal_weights(groups: np.ndarray) -> np.ndarray:
    unique, counts = np.unique(groups, return_counts=True)
    per_cell = {int(c): 1.0 / (len(unique) * int(n)) for c, n in zip(unique, counts, strict=True)}
    return np.asarray([per_cell[int(g)] for g in groups], dtype=np.float64)


def _fit_hgb_weighted(x: np.ndarray, y: np.ndarray, *, sample_weight: np.ndarray):
    est = make_pipeline(
        StandardScaler(),
        HistGradientBoostingRegressor(max_iter=250, early_stopping=False, random_state=0),
    )
    est.fit(x, y, histgradientboostingregressor__sample_weight=sample_weight)
    return est


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--shared-config", type=Path, required=True)
    parser.add_argument("--r1-pools-root", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    cfg = json.loads(args.shared_config.read_text(encoding="utf-8"))
    assert set(cfg["cell_groups"]["train"]) == TRAIN_9_CELLS

    x_parts, y_p2d_parts, q_eq_parts, group_parts = [], [], [], []
    endpoint_count = 0
    for ep in cfg["cell_endpoints"]:
        if ep["group"] != "train":
            continue
        cid = int(ep["cell_id"])
        tr = int(ep["target_rpt_cycle"])
        assert cid in TRAIN_9_CELLS
        endpoint_count += 1
        ckpt_summary = l2_qeq.extract_checkpoint_local_summary(ep["native_checkpoint_path"])
        assert (ckpt_summary["cell_id"], ckpt_summary["rpt_cycle"]) == (cid, tr)

        r1_sub = f"cell_{cid}" if tr == 200 else f"multi_rpt/rpt_{tr}/cell_{cid}"
        pool_dirs = [args.r1_pools_root / r1_sub] + [Path(x["pool_dir"]) for x in ep.get("extra_pools", ())]
        syn_thetas, syn_q_p2d = [], []
        for pdir in pool_dirs:
            native = json.loads((pdir / "native_condition.json").read_text(encoding="utf-8"))
            assert (native["cell_id"], native["rpt_cycle"]) == (cid, tr)
            with np.load(pdir / "completed_samples.npz", allow_pickle=False) as ds:
                syn_thetas.append(ds["theta"].astype(np.float64))
                syn_q_p2d.append(ds["observations"][:, -1, 0].astype(np.float64) * 3.5)
        syn_theta = np.vstack(syn_thetas)
        syn_y = np.concatenate(syn_q_p2d)
        qeq_win = l2_qeq.compute_quasi_static_capacity_window(syn_theta, ckpt_summary["accessible_fraction"])
        x_ep = l2_qeq.build_layer2_feature_matrix(
            syn_theta, ckpt_summary, feature_set="qeq_local_phys", qeq_window=qeq_win
        )
        assert x_ep.shape[1] == 41 and np.isfinite(x_ep).all()
        x_parts.append(x_ep)
        y_p2d_parts.append(syn_y)
        q_eq_parts.append(np.asarray(qeq_win["q_eq_bounded_ah"], dtype=np.float64))
        group_parts.append(np.full(len(syn_y), cid, dtype=np.int64))

    assert endpoint_count == 27
    x = np.vstack(x_parts)
    y_p2d = np.concatenate(y_p2d_parts)
    q_eq = np.concatenate(q_eq_parts)
    y_residual = y_p2d - q_eq
    groups = np.concatenate(group_parts)
    actual_cells = {int(c) for c in np.unique(groups)}
    assert actual_cells == TRAIN_9_CELLS

    errors = np.empty(len(y_p2d), dtype=np.float64)
    splits = []
    cell_maes = []
    for tr_idx, ev_idx in GroupKFold(3).split(x, y_residual, groups):
        fold_est = _fit_hgb_weighted(x[tr_idx], y_residual[tr_idx], sample_weight=_cell_equal_weights(groups[tr_idx]))
        pred_q = q_eq[ev_idx] + fold_est.predict(x[ev_idx])
        err_mah = 1000.0 * np.abs(pred_q - y_p2d[ev_idx])
        errors[ev_idx] = err_mah
        ev_cells = sorted(int(c) for c in np.unique(groups[ev_idx]))
        cmaes = [float(err_mah[groups[ev_idx] == cid].mean()) for cid in ev_cells]
        cell_maes.extend(cmaes)
        splits.append({"eval_cells": ev_cells, "n": int(len(ev_idx)), "mae_mah": float(err_mah.mean()), "cell_eq_mae_mah": float(np.mean(cmaes))})

    est = _fit_hgb_weighted(x, y_residual, sample_weight=_cell_equal_weights(groups))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    joblib_path = args.out_dir / "train9_layer2_qeq_local_phys_cell_equal.joblib"
    json_path = args.out_dir / "train9_layer2_qeq_local_phys_cell_equal.json"
    if joblib_path.exists() or json_path.exists():
        raise FileExistsError("refusing to overwrite train9 surrogate")
    with tempfile.NamedTemporaryFile(dir=args.out_dir, delete=False) as tmp:
        joblib.dump(est, tmp)
        tmp_path = Path(tmp.name)
    tmp_path.replace(joblib_path)
    meta = {
        "train_cells": sorted(actual_cells),
        "cell_count": len(actual_cells),
        "endpoint_count": endpoint_count,
        "n": int(len(y_p2d)),
        "feature_dim": 41,
        "feature_schema": "qeq_local_phys",
        "weighting": "cell_equal",
        "prediction_target": "Q_P2D - Q_eq_bounded",
        "estimator": "StandardScaler + HistGradientBoostingRegressor(max_iter=250, early_stopping=False, random_state=0)",
        "surrogate_sha256": compute_file_sha256(joblib_path),
        "surrogate_path": str(joblib_path.resolve()),
        "zero_validation_leakage": True,
        "zero_test_leakage": True,
        "synthetic_cv_mae_mah": float(errors.mean()),
        "synthetic_cv_cell_eq_mae_mah": float(np.mean(cell_maes)),
        "splits": splits,
    }
    json_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
