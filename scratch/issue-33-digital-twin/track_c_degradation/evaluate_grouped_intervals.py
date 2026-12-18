"""Reproduce the development-only grouped coverage diagnostic on stdout."""

import json
import os
from pathlib import Path

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from identification_7d.cccv_interval_model import (
    _read_observed_capacity,
    extract_cccv_7dc_start_features,
    extract_cccv_7de_online_features,
)


def evaluate(data_dir: Path, development_cells: list[int]) -> dict:
    observations = data_dir / "LG_MJ1/observations"
    feature_rows = {"k0": [], "k20": [], "k50": []}
    groups, y = [], []
    for cell in sorted(development_cells):
        for rpt in (200, 300, 400):
            previous, start, end = (
                _read_observed_capacity(observations, cell_id=cell, rpt_cycle=cycle)
                for cycle in (rpt - 100, rpt, rpt + 100)
            )
            if previous is None or start is None or end is None:
                continue
            context = {"cell_id": cell, "start_rpt_cycle": rpt, "data_dir": data_dir}
            feature_rows["k0"].append(extract_cccv_7dc_start_features(**context))
            for horizon in (20, 50):
                feature_rows[f"k{horizon}"].append(
                    extract_cccv_7de_online_features(horizon_k=horizon, **context)
                )
            groups.append(cell)
            y.append(end - start)

    groups = np.asarray(groups)
    y = np.asarray(y)
    results = {}
    for horizon, rows in feature_rows.items():
        names = list(rows[0])
        x = np.array([[row[name] for name in names] for row in rows], dtype=np.float64)
        point = np.empty(y.size)
        half_width = {coverage: np.empty(y.size) for coverage in (80, 90)}
        for outer_train, outer_test in GroupKFold(5).split(x, y, groups):
            calibration_cells = sorted(set(groups[outer_train]))[::4]
            calibration_mask = np.isin(groups[outer_train], calibration_cells)
            train = outer_train[~calibration_mask]
            calibration = outer_train[calibration_mask]
            scaler = StandardScaler().fit(x[train])
            x_train = scaler.transform(x[train])
            ridge = Ridge(alpha=10.0).fit(x_train, y[train])
            forest = ExtraTreesRegressor(n_estimators=100, min_samples_leaf=2, random_state=42, n_jobs=1)
            forest.fit(x_train, y[train] - ridge.predict(x_train))

            def predict(indices):
                scaled = scaler.transform(x[indices])
                tree_points = np.stack([tree.predict(scaled) for tree in forest.estimators_])
                return ridge.predict(scaled) + tree_points.mean(axis=0), np.maximum(tree_points.std(axis=0), 0.002)

            cal_point, cal_scale = predict(calibration)
            scores = np.abs(y[calibration] - cal_point) / cal_scale
            point[outer_test], test_scale = predict(outer_test)
            for coverage, width in half_width.items():
                # Keep the quantile convention used in the archived diagnostic.
                level = min(1.0, np.ceil((scores.size + 1) * (coverage / 100)) / scores.size)
                width[outer_test] = np.quantile(scores, level, method="higher") * test_scale

        errors = np.abs(point - y)
        results[horizon] = {"mae_mah": float(errors.mean() * 1000)}
        for coverage, width in half_width.items():
            results[horizon][f"cov_{coverage}"] = float(np.mean(errors <= width))
            results[horizon][f"mean_width_{coverage}_mah"] = float(2 * width.mean() * 1000)

    return {
        "scope": "dev57_only",
        "protocol": "strict_outer_5fold_grouped_split_conformal_zero_cell_reuse",
        "n_intervals": int(y.size),
        "n_cells": len(set(groups)),
        "horizons": results,
    }


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[3]
    split = json.loads((root / "configs/internal/sbi_0p1c_real_split.json").read_text())
    data = Path(os.environ.get("BETABATTERY_DATA_DIR", root / "data"))
    print(json.dumps(evaluate(data, split["cell_ids"]["development"]), indent=2))
