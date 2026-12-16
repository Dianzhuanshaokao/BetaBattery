"""Re-evaluate the existing dev57 candidate with the corrected calibration rank."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from identification_7d.action_conditioned_degradation import split_conformal_order_statistic
from identification_7d.cccv_interval_model import (
    _read_observed_capacity,
    extract_cccv_7dc_start_features,
    extract_cccv_7de_online_features,
)


ROOT = Path(__file__).resolve().parents[4]
DATA = Path(os.environ.get("BETABATTERY_DATA_DIR", ROOT / "data"))
RESULTS = Path(os.environ.get("BETABATTERY_RESULTS_DIR", ROOT / "results"))
HORIZONS = (0, 20, 50)
OUTPUT = RESULTS / "CCCV/issue33_digital_twin/round2/grouped_calibration.json"


def features_and_targets(cells, horizons=HORIZONS):
    observations = DATA / "LG_MJ1/observations"
    features = {k: [] for k in horizons}
    groups, delta, excluded = [], [], []
    for cell in sorted(cells):
        for rpt in (200, 300, 400):
            previous, start, end = (
                _read_observed_capacity(observations, cell_id=cell, rpt_cycle=cycle)
                for cycle in (rpt - 100, rpt, rpt + 100)
            )
            if previous is None or start is None or end is None:
                excluded.append({"cell": cell, "start_rpt": rpt, "reason": "missing_encoded_capacity"})
                continue
            context = {"cell_id": cell, "start_rpt_cycle": rpt, "data_dir": DATA}
            features[0].append(extract_cccv_7dc_start_features(**context))
            for k in horizons[1:]:
                features[k].append(extract_cccv_7de_online_features(horizon_k=k, **context))
            groups.append(cell)
            delta.append(end - start)
    return features, np.asarray(groups), np.asarray(delta), excluded


def fit_candidate(x, y):
    scaler = StandardScaler().fit(x)
    scaled = scaler.transform(x)
    ridge = Ridge(alpha=10.0).fit(scaled, y)
    forest = ExtraTreesRegressor(n_estimators=100, min_samples_leaf=2, random_state=42, n_jobs=1)
    forest.fit(scaled, y - ridge.predict(scaled))
    return scaler, ridge, forest


def candidate_predict(model, x):
    scaler, ridge, forest = model
    scaled = scaler.transform(x)
    tree_points = np.stack([tree.predict(scaled) for tree in forest.estimators_])
    return ridge.predict(scaled) + tree_points.mean(axis=0), np.maximum(tree_points.std(axis=0), 0.002)


def evaluate(x, y, groups):
    point = np.empty(y.size)
    coverages = (0.8, 0.9)
    widths = {coverage: np.empty(y.size) for coverage in coverages}
    cell_widths = {coverage: np.empty(y.size) for coverage in coverages}
    fold_counts = []
    for outer_train, test in GroupKFold(5).split(x, y, groups):
        calibration_cells = sorted(set(groups[outer_train]))[::4]
        mask = np.isin(groups[outer_train], calibration_cells)
        train, calibration = outer_train[~mask], outer_train[mask]
        assert set(groups[train]).isdisjoint(groups[calibration])
        assert set(groups[test]).isdisjoint(groups[outer_train])
        fold_counts.append((len(set(groups[train])), len(set(groups[calibration])), len(set(groups[test]))))
        model = fit_candidate(x[train], y[train])
        cal_point, cal_scale = candidate_predict(model, x[calibration])
        scores = np.abs(y[calibration] - cal_point) / cal_scale
        cell_scores = np.array([np.max(scores[groups[calibration] == cell]) for cell in calibration_cells])
        point[test], test_scale = candidate_predict(model, x[test])
        for coverage in coverages:
            widths[coverage][test] = split_conformal_order_statistic(scores, coverage) * test_scale
            cell_widths[coverage][test] = split_conformal_order_statistic(cell_scores, coverage) * test_scale
    errors = np.abs(y - point)
    cells = sorted(set(groups))
    report = {
        "mae_mah": float(errors.mean() * 1000.0),
        "rmse_mah": float(np.sqrt(np.mean(errors ** 2)) * 1000.0),
        "train_calibration_test_cells_by_fold": fold_counts,
    }
    for name, abs_widths in (("per_interval_scores", widths), ("max_score_per_calibration_cell", cell_widths)):
        report[name] = {}
        for coverage, half in abs_widths.items():
            hits = errors <= half
            report[name][f"{coverage:.2f}"] = {
                "interval_hit_count": int(hits.sum()),
                "interval_total": len(hits),
                "cell_all_intervals_hit_count": sum(bool(hits[groups == cell].all()) for cell in cells),
                "cell_total": len(cells),
                "mean_width_mah": float(2.0 * half.mean() * 1000.0),
            }
    return report


def main(output_path=OUTPUT):
    dev = json.loads((ROOT / "configs/internal/sbi_0p1c_real_split.json").read_text())["cell_ids"]["development"]
    features, groups, delta, excluded = features_and_targets(dev)
    output = {
        "cohort": "dev57",
        "excluded_intervals": excluded,
        "horizons": {},
    }
    for k, rows in features.items():
        names = tuple(rows[0])
        matrix = np.array([[row[name] for name in names] for row in rows])
        output["horizons"][f"K{k}"] = evaluate(matrix, delta, groups)
    with output_path.open("x", encoding="utf-8") as handle:
        json.dump(output, handle, indent=2, allow_nan=False)
        handle.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    main(parser.parse_args().output)
