#!/usr/bin/env python
"""Decode registered 7D log10 coordinates from nested simulated observations.

This is a descriptive inverse-recovery diagnostic, not a parameter-truth
validation.  The labels are the registered prior draws used to generate the
P2D candidates.  All decoders are fitted once on development cells and are
evaluated on the whole-cell held-out test split.  Cell-level bootstrap
intervals keep the cell as the independent unit while retaining repeated
candidate rows within each cell.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[2]
DATASET_RELATIVE = Path(
    "results/7d-interval-campaign/dataset.npz"
)
INDEX_RELATIVE = Path(
    "results/7d-interval-campaign/interval_index.json"
)
CANDIDATE_RELATIVE = Path(
    "results/7d-interval-campaign/candidates"
)
PRIOR_RELATIVE = Path("configs/internal/joule_mj1_7d_prior_margins.json")
DEFAULT_OUTPUT = ROOT / "results/7d-parameter-identifiability"

SEED = 20261118
BOOTSTRAP_SEED = 20261119
BOOTSTRAP_REPLICATES = 10_000
START_QV_COMPONENTS = 10
QV_DELTA_COMPONENTS = 10

# Fixed across all four feature sets and all seven independent decoders.  The
# settings are intentionally conservative and are not tuned on validation or
# test rows.
FOREST_OPTIONS = {
    "n_estimators": 200,
    "max_depth": 14,
    "min_samples_leaf": 5,
    "max_features": 0.7,
    "bootstrap": True,
    "n_jobs": 1,
    "random_state": SEED,
}

FEATURE_SET_ORDER = ("start_context", "capacity", "qv", "mechanism")

MECHANISM_SPECS = (
    {
        "name": "mcycle_delta_negative_porosity",
        "kind": "endpoint_delta",
        "endpoint_field": "negative_porosity",
        "unit": "fraction",
        "source": "dryout_observables.endpoint_values.negative_porosity[last]-[first]",
    },
    {
        "name": "mcycle_delta_total_lithium_lost_mol",
        "kind": "endpoint_delta",
        "endpoint_field": "total_lithium_lost_mol",
        "unit": "mol",
        "source": "dryout_observables.endpoint_values.total_lithium_lost_mol[last]-[first]",
    },
    {
        "name": "mcycle_delta_planar_sei_lithium_loss_mol",
        "kind": "endpoint_delta",
        "endpoint_field": "planar_sei_lithium_loss_mol",
        "unit": "mol",
        "source": "dryout_observables.endpoint_values.planar_sei_lithium_loss_mol[last]-[first]",
    },
    {
        "name": "mcycle_delta_crack_sei_lithium_loss_mol",
        "kind": "endpoint_delta",
        "endpoint_field": "crack_sei_lithium_loss_mol",
        "unit": "mol",
        "source": "dryout_observables.endpoint_values.crack_sei_lithium_loss_mol[last]-[first]",
    },
    {
        "name": "mcycle_delta_plating_lithium_loss_mol",
        "kind": "endpoint_delta",
        "endpoint_field": "plating_lithium_loss_mol",
        "unit": "mol",
        "source": "dryout_observables.endpoint_values.plating_lithium_loss_mol[last]-[first]",
    },
    {
        "name": "mcycle_delta_negative_lam_lithium_loss_mol",
        "kind": "endpoint_delta",
        "endpoint_field": "negative_lam_lithium_loss_mol",
        "unit": "mol",
        "source": "dryout_observables.endpoint_values.negative_lam_lithium_loss_mol[last]-[first]",
    },
    {
        "name": "mcycle_delta_positive_lam_lithium_loss_mol",
        "kind": "endpoint_delta",
        "endpoint_field": "positive_lam_lithium_loss_mol",
        "unit": "mol",
        "source": "dryout_observables.endpoint_values.positive_lam_lithium_loss_mol[last]-[first]",
    },
    {
        "name": "mcycle_end_plated_lithium_concentration_mol_m3",
        "kind": "endpoint_last",
        "endpoint_field": "plated_lithium_concentration_mol_m3",
        "unit": "mol.m-3",
        "source": "dryout_observables.endpoint_values.plated_lithium_concentration_mol_m3[last]",
    },
    {
        "name": "mcycle_delta_plated_lithium_concentration_mol_m3",
        "kind": "endpoint_delta",
        "endpoint_field": "plated_lithium_concentration_mol_m3",
        "unit": "mol.m-3",
        "source": "dryout_observables.endpoint_values.plated_lithium_concentration_mol_m3[last]-[first]",
    },
    {
        "name": "mcycle_end_dead_lithium_concentration_mol_m3",
        "kind": "endpoint_last",
        "endpoint_field": "dead_lithium_concentration_mol_m3",
        "unit": "mol.m-3",
        "source": "dryout_observables.endpoint_values.dead_lithium_concentration_mol_m3[last]",
    },
    {
        "name": "mcycle_delta_dead_lithium_concentration_mol_m3",
        "kind": "endpoint_delta",
        "endpoint_field": "dead_lithium_concentration_mol_m3",
        "unit": "mol.m-3",
        "source": "dryout_observables.endpoint_values.dead_lithium_concentration_mol_m3[last]-[first]",
    },
    {
        "name": "mcycle_delta_accessible_domain_fraction",
        "kind": "observable_delta",
        "endpoint_field": "accessible_domain_fraction",
        "unit": "fraction",
        "source": "dryout_observables.accessible_domain_fraction[last]-[first]",
    },
    {
        "name": "mcycle_last_planar_sei_loss_increment_mol",
        "kind": "loss_increment_last",
        "loss_field": "planar_sei_lithium_loss_mol",
        "unit": "mol",
        "source": "last_cycle.dryout_observables.loss_increments_mol.planar_sei_lithium_loss_mol",
    },
    {
        "name": "mcycle_last_crack_sei_loss_increment_mol",
        "kind": "loss_increment_last",
        "loss_field": "crack_sei_lithium_loss_mol",
        "unit": "mol",
        "source": "last_cycle.dryout_observables.loss_increments_mol.crack_sei_lithium_loss_mol",
    },
    {
        "name": "mcycle_last_plating_loss_increment_mol",
        "kind": "loss_increment_last",
        "loss_field": "plating_lithium_loss_mol",
        "unit": "mol",
        "source": "last_cycle.dryout_observables.loss_increments_mol.plating_lithium_loss_mol",
    },
    {
        "name": "mcycle_last_negative_lam_loss_increment_mol",
        "kind": "loss_increment_last",
        "loss_field": "negative_lam_lithium_loss_mol",
        "unit": "mol",
        "source": "last_cycle.dryout_observables.loss_increments_mol.negative_lam_lithium_loss_mol",
    },
    {
        "name": "mcycle_last_positive_lam_loss_increment_mol",
        "kind": "loss_increment_last",
        "loss_field": "positive_lam_lithium_loss_mol",
        "unit": "mol",
        "source": "last_cycle.dryout_observables.loss_increments_mol.positive_lam_lithium_loss_mol",
    },
)


def _read_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _assert_finite(name: str, array: np.ndarray) -> None:
    if not np.isfinite(array).all():
        raise ValueError(f"non-finite values in {name}")


def _write_csv(path: Path, fields: list[str], rows: list[dict]) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite existing output: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="raise")
        writer.writeheader()
        writer.writerows(rows)


def _require_indices(names: list[str], predicate, expected: int, label: str) -> list[int]:
    indices = [i for i, name in enumerate(names) if predicate(name)]
    if len(indices) != expected:
        raise ValueError(f"expected {expected} {label} features, found {len(indices)}")
    return indices


def _load_prior(path: Path, expected_names: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    entries = _read_json(path)
    names = [str(item["name"]) for item in entries]
    centers = np.asarray([float(item["center"]) for item in entries], dtype=np.float64)
    lower = np.asarray([float(item["bounds"][0]) for item in entries], dtype=np.float64)
    upper = np.asarray([float(item["bounds"][1]) for item in entries], dtype=np.float64)
    if names != expected_names or centers.shape != (7,) or not np.all(lower < upper):
        raise ValueError("registered prior margins do not match the dataset theta schema")
    _assert_finite("prior centers", centers)
    prior_mean = (lower + centers + upper) / 3.0
    _assert_finite("analytic triangular prior means", prior_mean)
    return prior_mean, lower, upper


def _load_dataset(root: Path, dataset_path: Path, index_path: Path, prior_path: Path) -> dict:
    index = _read_json(index_path)
    feature_names = [str(name) for name in index["feature_names"]]
    theta_names = [str(name) for name in index["theta_log10_names"]]
    if len(theta_names) != 7:
        raise ValueError(f"expected seven theta names, found {len(theta_names)}")
    with np.load(dataset_path, allow_pickle=False) as data:
        theta = np.asarray(data["theta_log10"], dtype=np.float64)
        raw_x = np.asarray(data["x"], dtype=np.float64)
        cell_id = np.asarray(data["cell_id"], dtype=np.int64)
        start_rpt = np.asarray(data["start_rpt_cycle"], dtype=np.int64)
        end_rpt = np.asarray(data["end_rpt_cycle"], dtype=np.int64)
        candidate_id = np.asarray(data["candidate_id"], dtype=np.int64)
        split = np.asarray(data["split"]).astype(str)
    n_rows = len(theta)
    if theta.shape != (n_rows, 7) or raw_x.shape != (n_rows, len(feature_names)):
        raise ValueError(f"dataset shape mismatch: theta={theta.shape}, x={raw_x.shape}")
    if any(len(array) != n_rows for array in (cell_id, start_rpt, end_rpt, candidate_id, split)):
        raise ValueError("dataset metadata arrays do not share the row count")
    _assert_finite("theta_log10", theta)
    _assert_finite("raw feature matrix", raw_x)

    dev_mask = split == "development"
    test_mask = split == "test"
    if not dev_mask.any() or not test_mask.any() or np.any(dev_mask & test_mask):
        raise ValueError("development/test split is missing or overlapping")
    dev_cells = np.unique(cell_id[dev_mask])
    test_cells = np.unique(cell_id[test_mask])
    if set(dev_cells.tolist()) & set(test_cells.tolist()):
        raise ValueError("development and test cells overlap")
    if len(dev_cells) != 57 or len(test_cells) != 12:
        raise ValueError(f"unexpected whole-cell split: {len(dev_cells)} dev, {len(test_cells)} test")
    if not np.all(np.isin(cell_id[dev_mask], dev_cells)) or not np.all(np.isin(cell_id[test_mask], test_cells)):
        raise ValueError("invalid cell split metadata")

    start_qv = _require_indices(
        feature_names, lambda name: name.startswith("start_qv_"), 200, "start Q-V"
    )
    end_qv = _require_indices(
        feature_names,
        lambda name: name.startswith("simulated_end_qv_"),
        200,
        "simulated end Q-V",
    )
    start_11d = _require_indices(
        feature_names, lambda name: name.startswith("start_11d_"), 11, "start 11D"
    )
    protocol = _require_indices(
        feature_names, lambda name: name.startswith("protocol_"), 9, "protocol"
    )
    name_to_index = {name: i for i, name in enumerate(feature_names)}
    for required in ("start_capacity_ah", "simulated_end_capacity_ah"):
        if required not in name_to_index:
            raise ValueError(f"missing required feature {required!r}")

    start_profile = raw_x[:, start_qv]
    qv_delta = raw_x[:, end_qv] - start_profile
    start_pca = PCA(
        n_components=START_QV_COMPONENTS,
        svd_solver="randomized",
        random_state=SEED,
    )
    delta_pca = PCA(
        n_components=QV_DELTA_COMPONENTS,
        svd_solver="randomized",
        random_state=SEED + 1,
    )
    start_pca.fit(start_profile[dev_mask])
    delta_pca.fit(qv_delta[dev_mask])
    start_pc = start_pca.transform(start_profile)
    delta_pc = delta_pca.transform(qv_delta)
    protocol_values = raw_x[:, protocol]
    rpt_one_hot = np.column_stack(
        [(start_rpt == value).astype(np.float64) for value in (100, 200, 300, 400)]
    )
    context = np.column_stack(
        (
            start_pc,
            raw_x[:, name_to_index["start_capacity_ah"]],
            raw_x[:, start_11d],
            protocol_values,
            rpt_one_hot,
        )
    )
    capacity_delta = (
        raw_x[:, name_to_index["simulated_end_capacity_ah"]]
        - raw_x[:, name_to_index["start_capacity_ah"]]
    ).reshape(-1, 1)
    matrices = {
        "start_context": context,
        "capacity": np.column_stack((context, capacity_delta)),
        "qv": np.column_stack((context, capacity_delta, delta_pc)),
    }
    _assert_finite("start context matrix", context)
    _assert_finite("capacity delta", capacity_delta)
    _assert_finite("Q-V delta PCs", delta_pc)
    prior_mean, prior_lower, prior_upper = _load_prior(prior_path, theta_names)
    return {
        "theta": theta,
        "raw_x": raw_x,
        "cell_id": cell_id,
        "start_rpt": start_rpt,
        "end_rpt": end_rpt,
        "candidate_id": candidate_id,
        "split": split,
        "dev_mask": dev_mask,
        "test_mask": test_mask,
        "dev_cells": dev_cells,
        "test_cells": test_cells,
        "theta_names": theta_names,
        "feature_names": feature_names,
        "matrices": matrices,
        "start_qv_indices": start_qv,
        "end_qv_indices": end_qv,
        "start_pca": start_pca,
        "delta_pca": delta_pca,
        "prior_mean": prior_mean,
        "prior_lower": prior_lower,
        "prior_upper": prior_upper,
        "pca_explained_start": float(start_pca.explained_variance_ratio_.sum()),
        "pca_explained_delta": float(delta_pca.explained_variance_ratio_.sum()),
        "candidate_root": root / CANDIDATE_RELATIVE,
    }


def _cycle_path(candidate_root: Path, cell: int, start: int, end: int, candidate: int, cycle: int) -> Path:
    return (
        candidate_root
        / f"cell_{cell}"
        / f"rpt_{start}_{end}"
        / f"candidate_{candidate:04d}"
        / f"m_cycle_{cycle}.json"
    )


def _read_cycle(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"missing accepted-cycle record: {path}")
    data = _read_json(path)
    if data.get("status") != "completed" or data.get("accepted_for_continuation") is not True:
        raise ValueError(f"cycle record is not accepted: {path}")
    observables = data.get("dryout_observables")
    if not isinstance(observables, dict):
        raise ValueError(f"missing dryout observables: {path}")
    if observables.get("pore_volume_scope") != "accessible_domain_only":
        raise ValueError(
            f"unexpected pore-volume scope in {path}: {observables.get('pore_volume_scope')!r}"
        )
    if observables.get("mechanism_balance_claimed") is not False:
        raise ValueError(f"mechanism balance semantics changed in {path}")
    endpoint = observables.get("endpoint_values")
    losses = observables.get("loss_increments_mol")
    if not isinstance(endpoint, dict) or not isinstance(losses, dict):
        raise ValueError(f"endpoint/loss fields are missing in {path}")
    return {"path": path, "observables": observables, "endpoint": endpoint, "losses": losses}


def _endpoint_pair(endpoint: dict, name: str, path: Path) -> tuple[float, float]:
    values = endpoint.get(name)
    if not isinstance(values, list) or len(values) != 2:
        raise ValueError(f"endpoint field {name!r} is not a two-point series in {path}")
    pair = (float(values[0]), float(values[1]))
    if not np.isfinite(pair).all():
        raise ValueError(f"non-finite endpoint field {name!r} in {path}")
    return pair


def _mechanism_features(data: dict, print_every: int = 100) -> tuple[np.ndarray, list[str], list[dict]]:
    n_rows = len(data["theta"])
    values = np.empty((n_rows, len(MECHANISM_SPECS)), dtype=np.float64)
    traceability = [
        {
            "feature_name": spec["name"],
            "kind": spec["kind"],
            "source": spec["source"],
            "unit": spec["unit"],
            "window": "first accepted m_cycle to last accepted m_cycle within the same [start_rpt,end_rpt] interval",
            "pore_volume_scope": "accessible_domain_only",
            "semantics": "recorded model-derived change; not conserved whole-cell cumulative amount",
            "n_rows": n_rows,
            "status": "pending",
        }
        for spec in MECHANISM_SPECS
    ]
    for row in range(n_rows):
        cell = int(data["cell_id"][row])
        start = int(data["start_rpt"][row])
        end = int(data["end_rpt"][row])
        candidate = int(data["candidate_id"][row])
        first = _read_cycle(_cycle_path(data["candidate_root"], cell, start, end, candidate, start + 1))
        last = _read_cycle(_cycle_path(data["candidate_root"], cell, start, end, candidate, end))
        first_endpoint = first["endpoint"]
        last_endpoint = last["endpoint"]
        first_obs = first["observables"]
        last_obs = last["observables"]
        first_scope = first_obs.get("pore_volume_scope")
        last_scope = last_obs.get("pore_volume_scope")
        if first_scope != last_scope:
            raise ValueError(f"first/last pore scope mismatch for row {row}")
        for j, spec in enumerate(MECHANISM_SPECS):
            kind = spec["kind"]
            if kind in ("endpoint_delta", "endpoint_last"):
                first_pair = _endpoint_pair(first_endpoint, spec["endpoint_field"], first["path"])
                last_pair = _endpoint_pair(last_endpoint, spec["endpoint_field"], last["path"])
                if kind == "endpoint_delta":
                    value = last_pair[1] - first_pair[1]
                else:
                    value = last_pair[1]
            elif kind == "observable_delta":
                try:
                    value = float(last_obs[spec["endpoint_field"]]) - float(
                        first_obs[spec["endpoint_field"]]
                    )
                except (KeyError, TypeError, ValueError) as exc:
                    raise ValueError(
                        f"missing observable {spec['endpoint_field']!r} in "
                        f"{first['path']} or {last['path']}"
                    ) from exc
                if not np.isfinite(value):
                    raise ValueError(
                        f"non-finite observable {spec['endpoint_field']!r} in "
                        f"{first['path']} or {last['path']}"
                    )
            elif kind == "loss_increment_last":
                try:
                    value = float(last["losses"][spec["loss_field"]])
                except (KeyError, TypeError, ValueError) as exc:
                    raise ValueError(f"missing loss increment {spec['loss_field']!r} in {last['path']}") from exc
                if not np.isfinite(value):
                    raise ValueError(f"non-finite loss increment {spec['loss_field']!r} in {last['path']}")
            else:
                raise ValueError(f"unknown mechanism feature kind {kind!r}")
            values[row, j] = value
        if row % print_every == 0 or row == n_rows - 1:
            print(f"loaded mechanism rows: {row + 1}/{n_rows}", flush=True)
    _assert_finite("mechanism feature matrix", values)
    for item in traceability:
        item["status"] = "complete"
    return values, [str(spec["name"]) for spec in MECHANISM_SPECS], traceability


def _cell_mse(y_true: np.ndarray, y_pred: np.ndarray, cells: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    unique = np.unique(cells)
    output = np.empty((len(unique), y_true.shape[1]), dtype=np.float64)
    counts = np.empty(len(unique), dtype=np.int64)
    for i, cell in enumerate(unique):
        mask = cells == cell
        counts[i] = int(mask.sum())
        output[i] = np.mean((y_true[mask] - y_pred[mask]) ** 2, axis=0)
    return unique, output


def _bootstrap_scores(
    cell_mse: np.ndarray,
    prior_cell_mse: np.ndarray,
    bootstrap_indices: np.ndarray,
) -> np.ndarray:
    denominator = prior_cell_mse[bootstrap_indices].mean(axis=1)
    numerator = cell_mse[bootstrap_indices].mean(axis=1)
    return 1.0 - numerator / denominator


def _schema_rows(data: dict, context_names: list[str], capacity_names: list[str], qv_names: list[str], mechanism_names: list[str]) -> list[dict]:
    rows: list[dict] = []
    def add(feature_set: str, names: list[str], source: str, unit: str, transform: str, fit_scope: str) -> None:
        for i, name in enumerate(names):
            rows.append({
                "feature_set": feature_set,
                "feature_index": i,
                "feature_name": name,
                "source": source,
                "unit": unit,
                "transformation": transform,
                "fit_scope": fit_scope,
                "truth_leakage_guard": "labels/candidate id/endpoint 11D excluded from features",
            })
    add("start_context", context_names, "start Q-V, start capacity, start 11D effective state, protocol, start-RPT one-hot", "mixed", "start Q-V PCA then development-fitted StandardScaler", "development cells only for PCA/scaler")
    add("capacity", capacity_names, "start_context + simulated_end_capacity_ah - start_capacity_ah", "mixed/Ah", "capacity difference then development-fitted StandardScaler", "development rows only for scaler")
    add("qv", qv_names, "capacity + simulated_end_Q-V - start_Q-V", "mixed/normalized Q-V", "Q-V delta PCA then development-fitted StandardScaler", "development cells only for PCA/scaler")
    add("mechanism", mechanism_names, "qv + accepted m-cycle dryout endpoint/loss observations", "mixed", "raw recorded model observables then development-fitted StandardScaler", "development rows only for scaler")
    return rows


def _run(data: dict, output_dir: Path, candidate_root: Path) -> None:
    mechanism, mechanism_names, traceability = _mechanism_features({**data, "candidate_root": candidate_root})
    context_names = (
        [f"start_qv_pc_{i:02d}" for i in range(1, START_QV_COMPONENTS + 1)]
        + ["start_capacity_ah"]
        + [data["feature_names"][i] for i in _require_indices(data["feature_names"], lambda name: name.startswith("start_11d_"), 11, "start 11D")]
        + [data["feature_names"][i] for i in _require_indices(data["feature_names"], lambda name: name.startswith("protocol_"), 9, "protocol")]
        + [f"start_rpt_{value}" for value in (100, 200, 300, 400)]
    )
    capacity_names = context_names + ["end_capacity_delta_ah"]
    qv_names = capacity_names + [f"qv_delta_pc_{i:02d}" for i in range(1, QV_DELTA_COMPONENTS + 1)]
    data["matrices"]["mechanism"] = np.column_stack((data["matrices"]["qv"], mechanism))
    feature_names_by_set = {
        "start_context": context_names,
        "capacity": capacity_names,
        "qv": qv_names,
        "mechanism": qv_names + mechanism_names,
    }
    for name in FEATURE_SET_ORDER:
        if data["matrices"][name].shape[1] != len(feature_names_by_set[name]):
            raise ValueError(f"feature schema mismatch for {name}")

    theta = data["theta"]
    dev = data["dev_mask"]
    test = data["test_mask"]
    y_test = theta[test]
    test_cells = data["cell_id"][test]
    unique_cells = np.unique(test_cells)
    _, prior_cell_mse = _cell_mse(
        y_test,
        np.broadcast_to(data["prior_mean"], y_test.shape),
        test_cells,
    )
    if np.any(prior_cell_mse <= 0.0):
        raise ValueError("prior baseline MSE must be positive for every parameter/cell")
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    bootstrap_indices = rng.integers(
        0,
        len(unique_cells),
        size=(BOOTSTRAP_REPLICATES, len(unique_cells)),
        endpoint=False,
    )
    # Scale every input matrix from development rows only.  This preserves the
    # physical source values in the schema while preventing tiny mol-scale LAM
    # increments from being lost to tree split tolerances.  StandardScaler uses
    # unit scale for constant columns, so no information is imputed or clipped.
    scaled_matrices: dict[str, np.ndarray] = {}
    for feature_set in FEATURE_SET_ORDER:
        scaler = StandardScaler()
        scaler.fit(data["matrices"][feature_set][dev])
        scaled = scaler.transform(data["matrices"][feature_set])
        _assert_finite(f"scaled {feature_set} matrix", scaled)
        scaled_matrices[feature_set] = scaled

    predictions: dict[str, np.ndarray] = {}
    cell_mse_by_set: dict[str, np.ndarray] = {}
    cell_counts = np.asarray([(test_cells == cell).sum() for cell in unique_cells], dtype=np.int64)
    for feature_set in FEATURE_SET_ORDER:
        matrix = scaled_matrices[feature_set]
        x_train = matrix[dev]
        x_test = matrix[test]
        pred = np.empty_like(y_test)
        print(f"fitting {feature_set}: {x_train.shape[0]} development rows, {x_train.shape[1]} features", flush=True)
        begin = time.perf_counter()
        for parameter_index in range(theta.shape[1]):
            decoder = RandomForestRegressor(**FOREST_OPTIONS)
            decoder.fit(x_train, theta[dev, parameter_index])
            pred[:, parameter_index] = decoder.predict(x_test)
        print(f"completed {feature_set} in {time.perf_counter() - begin:.1f}s", flush=True)
        predictions[feature_set] = pred
        cells, cell_mse = _cell_mse(y_test, pred, test_cells)
        if not np.array_equal(cells, unique_cells):
            raise ValueError("test-cell order changed while computing MSE")
        cell_mse_by_set[feature_set] = cell_mse

    summary_rows: list[dict] = []
    cell_rows: list[dict] = []
    prediction_rows: list[dict] = []
    baseline_boot = _bootstrap_scores(prior_cell_mse, prior_cell_mse, bootstrap_indices)
    # baseline_boot is exactly zero but is kept as a paired reference for the
    # incremental-gain calculation below.
    score_boot_by_set: dict[str, np.ndarray] = {}
    for feature_set in FEATURE_SET_ORDER:
        score_boot_by_set[feature_set] = _bootstrap_scores(
            cell_mse_by_set[feature_set], prior_cell_mse, bootstrap_indices
        )

    for feature_set in FEATURE_SET_ORDER:
        score_boot = score_boot_by_set[feature_set]
        score_delta_boot = score_boot - score_boot_by_set["start_context"]
        cell_mse = cell_mse_by_set[feature_set]
        for parameter_index, parameter_name in enumerate(data["theta_names"]):
            mse = float(cell_mse[:, parameter_index].mean())
            prior_mse = float(prior_cell_mse[:, parameter_index].mean())
            score = float(1.0 - mse / prior_mse)
            summary_rows.append({
                "feature_set": feature_set,
                "parameter_name": parameter_name,
                "score": score,
                "ci_low": float(np.quantile(score_boot[:, parameter_index], 0.025)),
                "ci_high": float(np.quantile(score_boot[:, parameter_index], 0.975)),
                "mse_log10": mse,
                "mse_prior_log10": prior_mse,
                "score_delta_vs_start_context": float(score - (1.0 - cell_mse_by_set["start_context"][:, parameter_index].mean() / prior_mse)),
                "delta_ci_low": float(np.quantile(score_delta_boot[:, parameter_index], 0.025)),
                "delta_ci_high": float(np.quantile(score_delta_boot[:, parameter_index], 0.975)),
                "n_dev_cells": int(len(data["dev_cells"])),
                "n_dev_rows": int(dev.sum()),
                "n_test_cells": int(len(unique_cells)),
                "n_test_rows": int(test.sum()),
                "decoder": "RandomForestRegressor independent per parameter",
                "aggregation": "equal-cell mean of within-cell row MSE",
                "ci_method": "paired cell bootstrap percentile 95%",
                "bootstrap_replicates": BOOTSTRAP_REPLICATES,
                "target_semantics": "registered prior draw used as synthetic P2D target; not physical parameter truth",
            })
            for cell_index, cell in enumerate(unique_cells):
                cell_rows.append({
                    "feature_set": feature_set,
                    "parameter_name": parameter_name,
                    "cell_id": int(cell),
                    "n_rows": int(cell_counts[cell_index]),
                    "mse_log10": float(cell_mse[cell_index, parameter_index]),
                    "mse_prior_log10": float(prior_cell_mse[cell_index, parameter_index]),
                    "score": float(1.0 - cell_mse[cell_index, parameter_index] / prior_cell_mse[cell_index, parameter_index]),
                })

        for test_position, row in enumerate(np.flatnonzero(test)):
            for parameter_index, parameter_name in enumerate(data["theta_names"]):
                true_value = float(theta[row, parameter_index])
                predicted_value = float(predictions[feature_set][test_position, parameter_index])
                prediction_rows.append({
                    "feature_set": feature_set,
                    "dataset_row": int(row),
                    "cell_id": int(data["cell_id"][row]),
                    "start_rpt_cycle": int(data["start_rpt"][row]),
                    "end_rpt_cycle": int(data["end_rpt"][row]),
                    "candidate_id": int(data["candidate_id"][row]),
                    "split": str(data["split"][row]),
                    "parameter_name": parameter_name,
                    "true_log10_theta": true_value,
                    "predicted_log10_theta": predicted_value,
                    "prior_mean_log10_theta": float(data["prior_mean"][parameter_index]),
                    "residual_pred_minus_true": predicted_value - true_value,
                    "squared_error": (predicted_value - true_value) ** 2,
                    "target_semantics": "registered prior draw used as synthetic P2D target; not physical parameter truth",
                    "candidate_id_used_as_feature": False,
                })

    schema_rows = _schema_rows(data, context_names, capacity_names, qv_names, qv_names + mechanism_names)
    _write_csv(
        output_dir / "inverse_recovery_origin.csv",
        list(summary_rows[0]),
        summary_rows,
    )
    _write_csv(
        output_dir / "inverse_recovery_predictions.csv",
        list(prediction_rows[0]),
        prediction_rows,
    )
    _write_csv(
        output_dir / "inverse_recovery_cell_metrics.csv",
        list(cell_rows[0]),
        cell_rows,
    )
    _write_csv(
        output_dir / "inverse_recovery_feature_schema.csv",
        list(schema_rows[0]),
        schema_rows,
    )
    _write_csv(
        output_dir / "inverse_recovery_mechanism_audit.csv",
        list(traceability[0]),
        traceability,
    )
    print(
        f"wrote {len(summary_rows)} summary rows, {len(prediction_rows)} predictions, "
        f"{len(cell_rows)} cell metrics, and {len(schema_rows)} schema rows to {output_dir}",
        flush=True,
    )
    print(
        f"PCA variance retained: start={data['pca_explained_start']:.6f}, "
        f"Q-V delta={data['pca_explained_delta']:.6f}; test={len(unique_cells)} cells/{int(test.sum())} rows",
        flush=True,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=ROOT / DATASET_RELATIVE)
    parser.add_argument("--index", type=Path, default=ROOT / INDEX_RELATIVE)
    parser.add_argument("--prior", type=Path, default=ROOT / PRIOR_RELATIVE)
    parser.add_argument("--candidate-root", type=Path, default=ROOT / CANDIDATE_RELATIVE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    for path in (args.dataset, args.index, args.prior, args.candidate_root):
        if not path.exists():
            raise FileNotFoundError(path)
    data = _load_dataset(ROOT, args.dataset, args.index, args.prior)
    print(
        f"loaded {len(data['theta'])} rows: development={int(data['dev_mask'].sum())}/"
        f"{len(data['dev_cells'])} cells, test={int(data['test_mask'].sum())}/{len(data['test_cells'])} cells; "
        "validation is excluded",
        flush=True,
    )
    _run(data, args.output_dir, args.candidate_root)


if __name__ == "__main__":
    main()
