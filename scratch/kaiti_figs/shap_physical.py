#!/usr/bin/env python
"""Explain simulated capacity and voltage profiles with TreeSHAP."""

from __future__ import annotations

import argparse
import csv
import json
import time
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import shap
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score


ROOT = Path(__file__).resolve().parents[2]
PARAMETER_PROFILE_POINTS = (25, 50, 75)
SEED = 20261117


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    with path.open("x", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="raise")
        writer.writeheader()
        writer.writerows(rows)


def _assert_finite(name: str, array: np.ndarray) -> None:
    if not np.isfinite(array).all():
        raise ValueError(f"non-finite values in {name}")


def _load_11d() -> dict:
    run = ROOT / "results" / "11d-simulations"
    frozen = np.load(run / "candidates_11.npy", mmap_mode="r", allow_pickle=False)
    config = _read_json(run / "base_config.json")
    budget = _read_json(run / "simulation_config.json")
    manifest = _read_json(run / "manifest.json")
    expected_count = int(budget["candidate_count"])
    if frozen.shape != (expected_count, 11):
        raise ValueError(f"unexpected frozen 11D candidate shape: {frozen.shape}")

    ids: list[int] = []
    coordinates: list[np.ndarray] = []
    q_values: list[np.ndarray] = []
    voltage_values: list[np.ndarray] = []
    statuses: Counter[str] = Counter()
    shard_size = int(budget["shard_size"])
    for candidate_id in range(expected_count):
        shard_id = candidate_id // shard_size
        shard = run / "shards" / f"{shard_id:03d}"
        result = _read_json(shard / f"{candidate_id:06d}.result.json")
        status = str(result.get("status", "missing"))
        statuses[status] += 1
        if status != "completed":
            continue
        artifact = shard / f"{candidate_id:06d}.npz"
        with np.load(artifact, allow_pickle=False) as data:
            if int(data["candidate_id"]) != candidate_id:
                raise ValueError(f"11D candidate identity mismatch: {candidate_id}")
            theta = np.asarray(data["theta"], dtype=np.float64)
            observation = np.asarray(data["observation"], dtype=np.float64)
        if theta.shape != (11,) or not np.array_equal(theta, frozen[candidate_id]):
            raise ValueError(f"11D parameter coordinates do not match frozen candidate {candidate_id}")
        if observation.shape != (100, 2) or not np.isfinite(observation).all():
            raise ValueError(f"invalid 11D Q–V output for candidate {candidate_id}")
        q = observation[:, 0] * float(config["protocol"]["nominal_capacity_ah"])
        voltage = observation[:, 1] * (float(config["protocol"]["upper_voltage_v"])
                                        - float(config["protocol"]["lower_voltage_v"]))
        voltage += float(config["protocol"]["lower_voltage_v"])
        if q[0] != 0.0 or np.any(np.diff(q) <= 0.0):
            raise ValueError(f"invalid 11D capacity coordinates for candidate {candidate_id}")
        ids.append(candidate_id)
        coordinates.append(theta)
        q_values.append(q)
        voltage_values.append(voltage)
        if len(ids) % 5000 == 0:
            print(f"loaded 11D completed samples: {len(ids)}", flush=True)

    if sum(statuses.values()) != expected_count or statuses["configuration_error"]:
        raise ValueError(f"11D attempt ledger is incomplete or has configuration errors: {statuses}")
    ids_array = np.asarray(ids, dtype=np.int64)
    x = np.asarray(coordinates, dtype=np.float64)
    q = np.asarray(q_values, dtype=np.float64)
    voltage = np.asarray(voltage_values, dtype=np.float64)
    y = np.column_stack((q[:, -1], voltage))
    _assert_finite("11D X", x)
    _assert_finite("11D physical outputs", y)

    permutation = np.random.default_rng(int(budget["split_seed"])).permutation(ids_array)
    train_count = 9 * len(ids_array) // 10
    train_ids = permutation[:train_count]
    train_mask = np.isin(ids_array, train_ids, assume_unique=True)
    feature_names = [str(item["name"]) for item in config["prior"]["parameters"]]
    return {
        "domain": "11D",
        "x": x,
        "y": y,
        "q": q,
        "ids": ids_array,
        "train_mask": train_mask,
        "eval_mask": ~train_mask,
        "feature_names": feature_names,
        "parameter_count": 11,
        "status_counts": dict(statuses),
        "attempted_count": expected_count,
        "successful_count": len(ids_array),
        "train_count": int(train_mask.sum()),
        "evaluation_count": int((~train_mask).sum()),
        "split_name": "registered 90/10 candidate split",
        "split_seed": int(budget["split_seed"]),
        "surrogate_parameters": {
            "n_estimators": 160,
            "max_depth": 16,
            "min_samples_leaf": 15,
            "max_features": 1.0,
            "n_jobs": 1,
            "random_state": SEED,
        },
        "prior_kind": manifest.get("sampling", {}).get("prior_kind", config["prior"]["kind"]),
        "background_semantics": "tree_path_dependent",
    }


def _load_7d() -> dict:
    run = ROOT / "results" / "7d-interval-campaign"
    with np.load(run / "dataset.npz", allow_pickle=False) as data:
        labels = np.asarray(data["theta_log10"], dtype=np.float64)
        features = np.asarray(data["x"], dtype=np.float64)
        cell_id = np.asarray(data["cell_id"], dtype=np.int64)
        start_rpt = np.asarray(data["start_rpt_cycle"], dtype=np.int64)
        end_rpt = np.asarray(data["end_rpt_cycle"], dtype=np.int64)
        candidate_id = np.asarray(data["candidate_id"], dtype=np.int64)
        split = np.asarray(data["split"]).astype(str)
    index = _read_json(run / "interval_index.json")
    names = list(index["feature_names"])
    name_to_index = {name: position for position, name in enumerate(names)}
    theta_names = [str(name) for name in index["theta_log10_names"]]
    expected_start = [name for name in names if name.startswith("start_qv_")]
    end_q_features = [name for name in names if name.startswith("simulated_end_qv_") and name.endswith("_q_ah_over_3p5")]
    end_v_features = [name for name in names if name.startswith("simulated_end_qv_") and name.endswith("_v_minus_2p5_over_1p7")]
    if len(expected_start) != 200 or len(end_q_features) != 100 or len(end_v_features) != 100:
        raise ValueError("7D feature schema does not contain the expected start/end Q–V profiles")

    start_capacity_index = name_to_index["start_capacity_ah"]
    end_capacity_index = name_to_index["simulated_end_capacity_ah"]
    start_11d_names = [name for name in names if name.startswith("start_11d_")]
    protocol_names = [name for name in names if name.startswith("protocol_")]
    if len(start_11d_names) != 11 or len(protocol_names) != 9:
        raise ValueError("7D interval context feature schema changed")

    train_mask = split == "development"
    eval_mask = split == "test"
    if not train_mask.any() or not eval_mask.any():
        raise ValueError("7D development or test samples are missing")

    # The starting Q–V, starting 11D state, and protocol are fixed within each
    # interval. PCA reduces only the known start Q–V context and is fitted on
    # development cells; the seven log10 parameters stay in original coordinates.
    start_profile = features[:, [name_to_index[name] for name in expected_start]]
    pca = PCA(n_components=10, svd_solver="randomized", random_state=SEED)
    pca.fit(start_profile[train_mask])
    start_profile_pc = pca.transform(start_profile)
    start_context = np.column_stack(
        (
            start_profile_pc,
            features[:, start_capacity_index],
            features[:, [name_to_index[name] for name in start_11d_names]],
            features[:, [name_to_index[name] for name in protocol_names]],
            np.column_stack([start_rpt == value for value in (100, 200, 300, 400)]).astype(float),
        )
    )
    context_names = (
        [f"start_qv_pc_{i:02d}" for i in range(1, 11)]
        + ["start_capacity_ah"]
        + start_11d_names
        + protocol_names
        + [f"start_rpt_{value}" for value in (100, 200, 300, 400)]
    )
    x = np.column_stack((labels, start_context))
    feature_names = theta_names + context_names
    capacity = features[:, end_capacity_index]
    q_end = features[:, [name_to_index[name] for name in end_q_features]] * 3.5
    voltage = features[:, [name_to_index[name] for name in end_v_features]] * 1.7 + 2.5
    y = np.column_stack((capacity, voltage))
    q = q_end
    _assert_finite("7D X", x)
    _assert_finite("7D physical outputs", y)
    _assert_finite("7D Q coordinates", q)

    metadata = []
    for i in np.flatnonzero(eval_mask):
        metadata.append(
            {
                "sample_id": int(candidate_id[i]),
                "cell_id": int(cell_id[i]),
                "start_rpt_cycle": int(start_rpt[i]),
                "end_rpt_cycle": int(end_rpt[i]),
                "split": str(split[i]),
            }
        )
    return {
        "domain": "7D",
        "x": x,
        "y": y,
        "q": q,
        "ids": candidate_id,
        "metadata": metadata,
        "train_mask": train_mask,
        "eval_mask": eval_mask,
        "feature_names": feature_names,
        "parameter_names": theta_names,
        "parameter_count": 7,
        "status_counts": {"completed_dataset_rows": int(len(labels)), "planned_ready_candidates": 2560,
                           "failed_or_incomplete_candidates": 2560 - int(len(labels)),
                           "excluded_intervals": 4},
        "attempted_count": 2560,
        "successful_count": int(len(labels)),
        "train_count": int(train_mask.sum()),
        "evaluation_count": int(eval_mask.sum()),
        "split_name": "development cells for fitting; independent test cells for SHAP",
        "split_seed": None,
        "surrogate_parameters": {
            "n_estimators": 120,
            "max_depth": 12,
            "min_samples_leaf": 4,
            "max_features": 0.8,
            "n_jobs": 1,
            "random_state": SEED,
        },
        "context_features": context_names,
        "background_semantics": "tree_path_dependent",
        "pca_explained_variance_ratio_sum": float(pca.explained_variance_ratio_.sum()),
    }


def _metrics_row(domain: str, output: str, y_true: np.ndarray, y_pred: np.ndarray,
                 profile_index: int | None, unit: str) -> dict:
    return {
        "domain": domain,
        "output": output,
        "profile_index": "" if profile_index is None else profile_index,
        "unit": unit,
        "r2": float(r2_score(y_true, y_pred)),
        "mae": float(mean_absolute_error(y_true, y_pred)),
    }


def _normalize_shap(values: np.ndarray, samples: int, features: int, outputs: int) -> np.ndarray:
    array = np.asarray(values)
    if outputs == 1 and array.shape == (samples, features):
        array = array[:, :, None]
    if array.shape != (samples, features, outputs):
        raise ValueError(f"unexpected TreeSHAP shape {array.shape}; expected {(samples, features, outputs)}")
    return array


def _plot_capacity_shap(values: np.ndarray, feature_values: np.ndarray, feature_names: list[str],
                        output: Path, title: str, plot_type: str) -> None:
    shap.summary_plot(values, feature_values, feature_names=feature_names,
                      plot_type=plot_type, show=False, max_display=len(feature_names))
    figure = plt.gcf()
    figure.suptitle(title, y=1.02)
    figure.tight_layout()
    figure.savefig(output, dpi=220, bbox_inches="tight")
    plt.close(figure)


def _plot_voltage_profile(rows: list[dict], feature_names: list[str], output: Path,
                          domain: str) -> None:
    fig, ax = plt.subplots(figsize=(10.5, 6.5))
    for feature in feature_names:
        group = [row for row in rows if row["parameter_name"] == feature]
        group.sort(key=lambda row: float(row["mean_q_ah"]))
        ax.plot([float(row["mean_q_ah"]) for row in group],
                [float(row["mean_abs_shap_v"]) for row in group],
                linewidth=1.5, label=feature)
    ax.set_xlabel("Mean native-grid capacity coordinate Q (Ah)")
    ax.set_ylabel("Mean absolute SHAP contribution to voltage (V)")
    ax.set_title(f"{domain} TreeSHAP across the simulated voltage profile")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8, frameon=False, ncol=2)
    fig.tight_layout()
    fig.savefig(output, dpi=220, bbox_inches="tight")
    plt.close(fig)


def _write_domain(data: dict) -> dict:
    domain = data["domain"]
    out = ROOT / "results" / domain / "parameter_shap"
    expected_outputs = (
        "voltage_profile_shap.csv",
        "voltage_shap_samples.csv",
        "capacity_shap_samples.csv",
        "capacity_shap_summary.csv",
        "surrogate_metrics.csv",
        "analysis_metadata.json",
        "voltage_profile_shap.png",
        "capacity_shap_beeswarm.png",
        "capacity_shap_bar.png",
    )
    existing = [out / name for name in expected_outputs if (out / name).exists()]
    if existing:
        raise FileExistsError("refusing to overwrite: " + ", ".join(p.as_posix() for p in existing))

    x = data["x"]
    y = data["y"]
    q = data["q"]
    ids = data["ids"]
    train_mask = data["train_mask"]
    eval_mask = data["eval_mask"]
    parameter_count = int(data["parameter_count"])
    parameter_names = data.get("parameter_names", data["feature_names"][:parameter_count])
    feature_names = data["feature_names"]
    model_options = data["surrogate_parameters"]
    x_train, x_eval = x[train_mask], x[eval_mask]
    y_train, y_eval = y[train_mask], y[eval_mask]
    q_eval = q[eval_mask]
    eval_ids = ids[eval_mask]

    print(f"{domain}: fitting capacity surrogate on {len(x_train)} rows", flush=True)
    model_capacity = RandomForestRegressor(**model_options)
    begin = time.perf_counter()
    model_capacity.fit(x_train, y_train[:, 0])
    capacity_fit_seconds = time.perf_counter() - begin
    capacity_pred = model_capacity.predict(x_eval)

    voltage_options = dict(model_options)
    voltage_options["random_state"] = int(model_options["random_state"]) + 1
    model_voltage = RandomForestRegressor(**voltage_options)
    print(f"{domain}: fitting voltage-profile surrogate on {len(x_train)} rows", flush=True)
    begin = time.perf_counter()
    model_voltage.fit(x_train, y_train[:, 1:])
    voltage_fit_seconds = time.perf_counter() - begin
    voltage_pred = model_voltage.predict(x_eval)

    metrics = [_metrics_row(domain, "capacity_ah", y_eval[:, 0], capacity_pred, None, "Ah")]
    for profile_index in range(y_eval.shape[1] - 1):
        metrics.append(_metrics_row(domain, "voltage_v", y_eval[:, profile_index + 1],
                                    voltage_pred[:, profile_index], profile_index, "V"))

    print(f"{domain}: computing TreeSHAP for capacity", flush=True)
    cap_explainer = shap.TreeExplainer(model_capacity, feature_perturbation="tree_path_dependent")
    cap_values_full = np.asarray(cap_explainer.shap_values(x_eval))
    if cap_values_full.shape != (len(x_eval), x.shape[1]):
        raise ValueError(f"unexpected capacity SHAP shape {cap_values_full.shape}")
    cap_base = float(np.asarray(cap_explainer.expected_value).reshape(-1)[0])
    cap_additivity_error = float(np.max(np.abs(cap_values_full.sum(axis=1) + cap_base - capacity_pred)))

    print(f"{domain}: computing TreeSHAP for voltage profile", flush=True)
    voltage_explainer = shap.TreeExplainer(model_voltage, feature_perturbation="tree_path_dependent")
    voltage_values_full = _normalize_shap(
        voltage_explainer.shap_values(x_eval), len(x_eval), x.shape[1], y_eval.shape[1] - 1
    )
    voltage_base = np.asarray(voltage_explainer.expected_value, dtype=float).reshape(-1)
    voltage_additivity_error = float(np.max(np.abs(
        voltage_values_full.sum(axis=1) + voltage_base[None, :] - voltage_pred
    )))

    parameter_cap_values = cap_values_full[:, :parameter_count]
    parameter_voltage_values = voltage_values_full[:, :parameter_count, :]
    cap_rows: list[dict] = []
    cap_summary: list[dict] = []
    metadata_rows = data.get("metadata")
    for feature_index, feature_name in enumerate(parameter_names):
        values = parameter_cap_values[:, feature_index]
        cap_summary.append({
            "parameter_name": feature_name,
            "mean_abs_shap_ah": float(np.mean(np.abs(values))),
            "mean_shap_ah": float(np.mean(values)),
            "shap_p05_ah": float(np.quantile(values, 0.05)),
            "shap_p95_ah": float(np.quantile(values, 0.95)),
        })
    cap_summary.sort(key=lambda row: row["mean_abs_shap_ah"], reverse=True)
    for sample_position, sample_id in enumerate(eval_ids):
        context = metadata_rows[sample_position] if metadata_rows is not None else {
            "sample_id": int(sample_id), "split": "validation"
        }
        for feature_index, feature_name in enumerate(parameter_names):
            cap_rows.append({
                **context,
                "parameter_name": feature_name,
                "parameter_value": float(x_eval[sample_position, feature_index]),
                "capacity_ah": float(y_eval[sample_position, 0]),
                "predicted_capacity_ah": float(capacity_pred[sample_position]),
                "base_value_ah": cap_base,
                "shap_value_ah": float(parameter_cap_values[sample_position, feature_index]),
            })

    profile_rows: list[dict] = []
    for profile_index in range(y_eval.shape[1] - 1):
        mean_q = float(q_eval[:, profile_index].mean())
        sd_q = float(q_eval[:, profile_index].std(ddof=0))
        mean_voltage = float(y_eval[:, profile_index + 1].mean())
        for feature_index, feature_name in enumerate(parameter_names):
            values = parameter_voltage_values[:, feature_index, profile_index]
            profile_rows.append({
                "parameter_name": feature_name,
                "profile_index": profile_index,
                "mean_q_ah": mean_q,
                "sd_q_ah": sd_q,
                "mean_voltage_v": mean_voltage,
                "mean_abs_shap_v": float(np.mean(np.abs(values))),
                "mean_shap_v": float(np.mean(values)),
                "shap_p05_v": float(np.quantile(values, 0.05)),
                "shap_p95_v": float(np.quantile(values, 0.95)),
            })

    voltage_sample_rows: list[dict] = []
    for sample_position, sample_id in enumerate(eval_ids):
        context = metadata_rows[sample_position] if metadata_rows is not None else {
            "sample_id": int(sample_id), "split": "validation"
        }
        for profile_index in PARAMETER_PROFILE_POINTS:
            for feature_index, feature_name in enumerate(parameter_names):
                voltage_sample_rows.append({
                    **context,
                    "profile_index": profile_index,
                    "q_ah": float(q_eval[sample_position, profile_index]),
                    "voltage_v": float(y_eval[sample_position, profile_index + 1]),
                    "predicted_voltage_v": float(voltage_pred[sample_position, profile_index]),
                    "base_value_v": float(voltage_base[profile_index]),
                    "parameter_name": feature_name,
                    "parameter_value": float(x_eval[sample_position, feature_index]),
                    "shap_value_v": float(parameter_voltage_values[sample_position, feature_index, profile_index]),
                })

    cap_fields = list(cap_rows[0])
    voltage_fields = list(voltage_sample_rows[0])
    profile_fields = list(profile_rows[0])
    summary_fields = list(cap_summary[0])
    metrics_fields = list(metrics[0])
    _write_csv(out / "capacity_shap_samples.csv", cap_fields, cap_rows)
    _write_csv(out / "capacity_shap_summary.csv", summary_fields, cap_summary)
    _write_csv(out / "voltage_profile_shap.csv", profile_fields, profile_rows)
    _write_csv(out / "voltage_shap_samples.csv", voltage_fields, voltage_sample_rows)
    _write_csv(out / "surrogate_metrics.csv", metrics_fields, metrics)

    _plot_capacity_shap(parameter_cap_values, x_eval[:, :parameter_count], parameter_names,
                        out / "capacity_shap_beeswarm.png", f"{domain}: SHAP for simulated capacity", "dot")
    _plot_capacity_shap(parameter_cap_values, x_eval[:, :parameter_count], parameter_names,
                        out / "capacity_shap_bar.png", f"{domain}: mean |SHAP| for capacity", "bar")
    _plot_voltage_profile(profile_rows, parameter_names, out / "voltage_profile_shap.png", domain)

    metadata = {
        "domain": domain,
        "response_targets": {
            "capacity": "simulated discharge/end-RPT capacity in Ah",
            "voltage_profile": "physical voltage at 100 native Q–V output indices in V",
        },
        "status_counts": data["status_counts"],
        "attempted_count": data["attempted_count"],
        "successful_count": data["successful_count"],
        "training_count": data["train_count"],
        "evaluation_count": data["evaluation_count"],
        "split": data["split_name"],
        "split_seed": data["split_seed"],
        "parameter_names": parameter_names,
        "model_feature_names": feature_names,
        "surrogate_parameters": model_options,
        "feature_perturbation": data["background_semantics"],
        "shap_version": shap.__version__,
        "voltage_q_coordinates": "native per-sample Q grid; mean_q_ah and sd_q_ah in the profile CSV describe the evaluation rows",
        "capacity_model_fit_seconds": capacity_fit_seconds,
        "voltage_model_fit_seconds": voltage_fit_seconds,
        "capacity_shap_max_additivity_error_ah": cap_additivity_error,
        "voltage_shap_max_additivity_error_v": voltage_additivity_error,
        "pca_explained_variance_ratio_sum": data.get("pca_explained_variance_ratio_sum"),
        "metric_summary": {
            "capacity_r2": metrics[0]["r2"],
            "capacity_mae_ah": metrics[0]["mae"],
            "voltage_profile_mean_r2": float(np.mean([row["r2"] for row in metrics[1:]])),
            "voltage_profile_median_r2": float(np.median([row["r2"] for row in metrics[1:]])),
            "voltage_profile_mean_mae_v": float(np.mean([row["mae"] for row in metrics[1:]])),
        },
    }
    with (out / "analysis_metadata.json").open("x", encoding="utf-8") as handle:
        json.dump(metadata, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    print(json.dumps({
        "domain": domain,
        "attempted": data["attempted_count"],
        "successful": data["successful_count"],
        "train": data["train_count"],
        "evaluated": data["evaluation_count"],
        "capacity_r2": metadata["metric_summary"]["capacity_r2"],
        "capacity_mae_ah": metadata["metric_summary"]["capacity_mae_ah"],
        "voltage_profile_mean_r2": metadata["metric_summary"]["voltage_profile_mean_r2"],
        "voltage_profile_mean_mae_v": metadata["metric_summary"]["voltage_profile_mean_mae_v"],
        "capacity_shap_max_additivity_error_ah": cap_additivity_error,
        "voltage_shap_max_additivity_error_v": voltage_additivity_error,
    }, ensure_ascii=False, indent=2), flush=True)
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--domain", required=True, choices=("11d", "7d"))
    args = parser.parse_args()
    data = _load_11d() if args.domain == "11d" else _load_7d()
    _write_domain(data)


if __name__ == "__main__":
    main()
