"""Whole-cell cross-validation of Model N8 on the registered development cohort."""

from __future__ import annotations

import argparse
from collections import defaultdict
from copy import deepcopy
import json
from pathlib import Path
import tempfile

import numpy as np

from identification_11d.endpoint_evaluation import capacity_features
from project_paths import data_root, results_root

DEV = frozenset(
    [1, 2, 3, 4, 8, 9, 10, 13, 14, 15, 16, 17, 18, 19, 20, 21, 23, 24, 25, 29, 33, 47, 60, 77]
)
RANKS = (10, 16)
SELECTORS = ("in_domain_medoid", "density_top_half_medoid", "capacity_weighted_medoid")
TEMPLATE = "model_n8_r1r2_atomic_svd10_s1.json"


def root():
    return results_root() / "MSCC/joule_mj1_phase2_ablation/c2_dev_4fold_cv"


def read(path):
    return json.loads(path.read_text())


def publish(path, value):
    """Publish a complete file exactly once, including across concurrent writers."""
    import os

    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, mode="w") as tmp:
        json.dump(value, tmp, indent=2, allow_nan=False)
        tmp.flush()
        os.link(tmp.name, path)


def resolve_input(value):
    path = Path(value)
    if path.is_absolute():
        return str(path)
    head, *parts = path.parts
    base = {"results": results_root(), "data": data_root()}.get(head)
    return str((base.joinpath(*parts) if base else results_root().parent / path).resolve())


def dev_entries(template):
    split_doc = read(results_root().parent / "configs/internal/sbi_0p1c_real_split.json")
    canonical_dev = {int(c) for c in split_doc["cell_ids"]["development"]}
    if not DEV.issubset(canonical_dev):
        raise ValueError("DEV cohort contains cells outside canonical development split")
    if set(template["cell_groups"]["train"]) != DEV:
        raise ValueError("expected the registered 24 development cells")
    rows = []
    for original in template["cell_endpoints"]:
        if original["cell_id"] not in DEV:
            continue
        entry = deepcopy(original)
        if entry["group"] != "train":
            raise ValueError("development group mismatch")
        for key in (
            "pool_dir",
            "checkpoint_path",
            "observation_qv_path",
            "observation_report_path",
            "source_7d_spec_path",
        ):
            entry[key] = resolve_input(entry[key])
        for pool in entry["extra_pools"]:
            pool["pool_dir"] = resolve_input(pool["pool_dir"])
        rows.append(entry)
    keys = {(e["cell_id"], e["target_rpt_cycle"]) for e in rows}
    if len(rows) != 90 or len(keys) != 90:
        raise ValueError("expected 90 unique development endpoints")
    return sorted(rows, key=lambda e: (e["cell_id"], e["target_rpt_cycle"]))


def make_folds(rows):
    cells = defaultdict(list)
    for row in rows:
        cells[row["cell_id"]].append(row["protocol_source"])
    if set(cells) != DEV or any(len(set(v)) != 1 for v in cells.values()):
        raise ValueError("unexpected development cohort or provenance")
    ordered = sorted(cells, key=lambda c: (cells[c][0], len(cells[c]), c))
    folds = []
    for k in range(4):
        outer = ordered[k::4]
        remaining = [c for c in ordered if c not in outer]
        # Midpoints of four equal intervals in the provenance/count-sorted cells.
        stopping = [remaining[int((i + 0.5) * len(remaining) / 4)] for i in range(4)]
        folds.append(
            dict(
                outer=sorted(outer),
                stopping=sorted(stopping),
                train=sorted(set(remaining) - set(stopping)),
            )
        )
    return folds


def config_for(template, rows, fold, rank, k):
    cfg = deepcopy({key: value for key, value in template.items() if key != "cell_endpoints"})
    name = f"fold_{k}_svd{rank}"
    cfg.update(
        title=f"Model N8 development CV {name}",
        cv_internal_early_stopping_only=True,
        model_artifact_root=str(results_root().parent / "model/11D" / root().name / name),
        results_root=str(root() / "training" / name),
    )
    cfg["source_contracts"] = {key: resolve_input(v) for key, v in cfg["source_contracts"].items()}
    cfg["condition_projection"]["rank"] = rank
    cfg["cell_groups"] = dict(
        train=fold["train"], validation=fold["stopping"], test=[], group_key="cell_id"
    )
    cfg["cell_endpoints"] = [
        dict(e, group="train" if e["cell_id"] in fold["train"] else "validation")
        for e in rows
        if e["cell_id"] in fold["train"] + fold["stopping"]
    ]
    return cfg


def build_configs():
    template = read(root().parent / "configs" / TEMPLATE)
    rows = dev_entries(template)
    folds = make_folds(rows)
    for k, fold in enumerate(folds):
        for rank in RANKS:
            publish(
                root() / "configs" / f"fold_{k}_svd{rank}.json",
                config_for(template, rows, fold, rank, k),
            )
    publish(root() / "manifest.json", dict(folds=folds, endpoints=rows))


def _canonical_split_cells():
    split_doc = read(
        Path(__file__).resolve().parents[1] / "configs/internal/sbi_0p1c_real_split.json"
    )
    groups = split_doc["cell_ids"]
    return (
        {int(c) for c in groups["development"]},
        {int(c) for c in groups["validation"]},
        {int(c) for c in groups["test"]},
    )


def _collect_synthetic_training_rows(entries):
    features, capacities, groups = [], [], []
    for entry in entries:
        for pool in (entry, *entry["extra_pools"]):
            directory = Path(pool["pool_dir"])
            native = read(directory / "native_condition.json")
            if (native["cell_id"], native["rpt_cycle"]) != (
                entry["cell_id"],
                entry["target_rpt_cycle"],
            ):
                raise ValueError("synthetic pool identity differs from training endpoint")
            with np.load(directory / "completed_samples.npz", allow_pickle=False) as ds:
                target = ds["observations"][:, -1, 0].astype(float) * 3.5
                features.append(capacity_features(ds["theta"], native["accessible_fraction"]))
            capacities.append(target)
            groups.append(np.full(len(target), entry["cell_id"]))
    return np.vstack(features), np.concatenate(capacities), np.concatenate(groups)


def synthetic_training_rows(config, fold):
    expected = set(fold["train"] + fold["stopping"])
    entries = config["cell_endpoints"]
    if (
        expected != DEV - set(fold["outer"])
        or len(expected) != 18
        or {e["cell_id"] for e in entries} != expected
    ):
        raise ValueError("surrogate training roster differs from the outer training cells")
    return _collect_synthetic_training_rows(entries)


def _fit_hgb_surrogate(x, y, groups, *, n_splits):
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    estimator = make_pipeline(
        StandardScaler(),
        HistGradientBoostingRegressor(max_iter=250, early_stopping=False, random_state=0),
    )
    errors = np.empty(len(y))
    splits = []
    for tr, ev in GroupKFold(n_splits).split(x, y, groups):
        estimator.fit(x[tr], y[tr])
        errors[ev] = 1000 * np.abs(estimator.predict(x[ev]) - y[ev])
        splits.append(
            dict(
                eval_cells=np.unique(groups[ev]).tolist(),
                n=len(ev),
                mae_mah=float(errors[ev].mean()),
            )
        )
    estimator.fit(x, y)
    return estimator, float(errors.mean()), splits


def _save_joblib(path, estimator):
    import joblib
    import os

    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent) as tmp:
        joblib.dump(estimator, tmp)
        tmp.flush()
        os.link(tmp.name, path)


def fit_surrogate(k):
    directory = root() / "surrogates"
    directory.mkdir(parents=True, exist_ok=True)
    fold = read(root() / "manifest.json")["folds"][k]
    config = read(root() / "configs" / f"fold_{k}_svd10.json")
    x, y, groups = synthetic_training_rows(config, fold)
    estimator, cv_mae, splits = _fit_hgb_surrogate(x, y, groups, n_splits=3)
    _save_joblib(directory / f"fold_{k}.joblib", estimator)
    publish(
        directory / f"fold_{k}.json",
        dict(
            train_cells=np.unique(groups).tolist(),
            n=len(y),
            synthetic_cv_mae_mah=cv_mae,
            splits=splits,
        ),
    )


def fit_dev24_surrogate():
    """Fit the frozen 24-development-cell 14D capacity surrogate with zero val/test leakage."""
    from identification_11d.endpoint_shared import compute_file_sha256

    canonical_dev, canonical_val, canonical_test = _canonical_split_cells()
    if DEV != canonical_dev & DEV or len(DEV) != 24:
        raise ValueError("DEV cohort differs from canonical 24 development cells")
    if (DEV & canonical_val) or (DEV & canonical_test):
        raise ValueError("DEV cohort overlaps validation or test split")
    template = read(root().parent / "configs" / TEMPLATE)
    rows = dev_entries(template)
    entry_cells = {int(e["cell_id"]) for e in rows}
    if entry_cells != DEV or not entry_cells.isdisjoint(canonical_val | canonical_test):
        raise ValueError("dev24 surrogate training entries violate canonical DEV=24 split")
    x, y, groups = _collect_synthetic_training_rows(rows)
    actual_cells = {int(c) for c in np.unique(groups).tolist()}
    if (
        actual_cells != DEV
        or len(actual_cells) != 24
        or not actual_cells.issubset(canonical_dev)
        or not actual_cells.isdisjoint(canonical_val | canonical_test)
    ):
        raise ValueError("dev24 surrogate training rows violate strict 24-cell development cohort")
    estimator, cv_mae, splits = _fit_hgb_surrogate(x, y, groups, n_splits=4)
    directory = root() / "surrogates"
    directory.mkdir(parents=True, exist_ok=True)
    joblib_path = directory / "dev24_full.joblib"
    _save_joblib(joblib_path, estimator)
    publish(
        directory / "dev24_full.json",
        dict(
            train_cells=sorted(actual_cells),
            cell_count=len(actual_cells),
            endpoint_count=len(rows),
            n=len(y),
            feature_dim=int(x.shape[1]),
            feature_schema="baseline_14d",
            estimator="StandardScaler + HistGradientBoostingRegressor(max_iter=250, early_stopping=False, random_state=0)",
            surrogate_sha256=compute_file_sha256(joblib_path),
            zero_validation_leakage=True,
            zero_test_leakage=True,
            validation_overlap_count=len(actual_cells & canonical_val),
            test_overlap_count=len(actual_cells & canonical_test),
            synthetic_cv_mae_mah=cv_mae,
            splits=splits,
        ),
    )


def fit_dev24_layer2_surrogate():
    """Fit frozen 24-DEV-cell 41D qeq_local_phys + cell_equal residual surrogate."""
    from sklearn.model_selection import GroupKFold

    from identification_11d.endpoint_shared import compute_file_sha256
    import identification_11d.layer2_qeq as l2_qeq

    canonical_dev, canonical_val, canonical_test = _canonical_split_cells()
    if DEV != canonical_dev & DEV or len(DEV) != 24:
        raise ValueError("DEV cohort differs from canonical 24 development cells")
    if (DEV & canonical_val) or (DEV & canonical_test):
        raise ValueError("DEV cohort overlaps validation or test split")
    template = read(root().parent / "configs" / TEMPLATE)
    rows = dev_entries(template)
    entry_cells = {int(e["cell_id"]) for e in rows}
    if (
        len(rows) != 90
        or entry_cells != DEV
        or not entry_cells.isdisjoint(canonical_val | canonical_test)
    ):
        raise ValueError("dev24 Layer-2 surrogate training entries violate canonical DEV=24 split")

    x_parts, y_p2d_parts, q_eq_parts, group_parts = [], [], [], []
    for entry in rows:
        ckpt_summary = l2_qeq.extract_checkpoint_local_summary(entry["checkpoint_path"])
        if (ckpt_summary["cell_id"], ckpt_summary["rpt_cycle"]) != (
            int(entry["cell_id"]),
            int(entry["target_rpt_cycle"]),
        ):
            raise ValueError(f"checkpoint identity mismatch for {entry.get('slug')}")
        syn_thetas, syn_q_p2d = [], []
        for pool in (entry, *entry["extra_pools"]):
            pdir = Path(pool["pool_dir"])
            native = read(pdir / "native_condition.json")
            if (native["cell_id"], native["rpt_cycle"]) != (
                entry["cell_id"],
                entry["target_rpt_cycle"],
            ):
                raise ValueError("synthetic pool identity differs from training endpoint")
            if (
                abs(float(native["accessible_fraction"]) - float(ckpt_summary["accessible_fraction"]))
                > 1e-9
            ):
                raise ValueError("accessible_fraction mismatch between native condition and checkpoint")
            with np.load(pdir / "completed_samples.npz", allow_pickle=False) as ds:
                syn_thetas.append(ds["theta"].astype(np.float64))
                syn_q_p2d.append(ds["observations"][:, -1, 0].astype(np.float64) * 3.5)
        syn_theta = np.vstack(syn_thetas)
        syn_y = np.concatenate(syn_q_p2d)
        qeq_win = l2_qeq.compute_quasi_static_capacity_window(
            syn_theta, ckpt_summary["accessible_fraction"]
        )
        x_ep = l2_qeq.build_layer2_feature_matrix(
            syn_theta, ckpt_summary, feature_set="qeq_local_phys", qeq_window=qeq_win
        )
        if x_ep.shape[1] != 41 or not np.isfinite(x_ep).all():
            raise ValueError("qeq_local_phys feature matrix must be finite with 41 columns")
        x_parts.append(x_ep)
        y_p2d_parts.append(syn_y)
        q_eq_parts.append(np.asarray(qeq_win["q_eq_bounded_ah"], dtype=np.float64))
        group_parts.append(np.full(len(syn_y), int(entry["cell_id"]), dtype=np.int64))

    x = np.vstack(x_parts)
    y_p2d = np.concatenate(y_p2d_parts)
    q_eq = np.concatenate(q_eq_parts)
    y_residual = y_p2d - q_eq
    groups = np.concatenate(group_parts)
    actual_cells = {int(c) for c in np.unique(groups).tolist()}
    if (
        actual_cells != DEV
        or len(actual_cells) != 24
        or not actual_cells.issubset(canonical_dev)
        or not actual_cells.isdisjoint(canonical_val | canonical_test)
    ):
        raise ValueError("dev24 Layer-2 surrogate training rows violate strict 24-cell development cohort")

    errors = np.empty(len(y_p2d), dtype=np.float64)
    splits = []
    cell_maes_all = []
    for tr, ev in GroupKFold(4).split(x, y_residual, groups):
        sw_tr = _cell_equal_weights(groups[tr])
        fold_est = _fit_hgb_weighted(x[tr], y_residual[tr], sample_weight=sw_tr)
        pred_q = q_eq[ev] + fold_est.predict(x[ev])
        fold_err_mah = 1000.0 * np.abs(pred_q - y_p2d[ev])
        errors[ev] = fold_err_mah
        eval_cells = sorted(np.unique(groups[ev]).tolist())
        fold_cell_maes = [float(fold_err_mah[groups[ev] == cid].mean()) for cid in eval_cells]
        cell_maes_all.extend(fold_cell_maes)
        splits.append(
            dict(
                eval_cells=eval_cells,
                n=int(len(ev)),
                mae_mah=float(fold_err_mah.mean()),
                cell_eq_mae_mah=float(np.mean(fold_cell_maes)),
            )
        )

    estimator = _fit_hgb_weighted(x, y_residual, sample_weight=_cell_equal_weights(groups))
    directory = root() / "surrogates"
    directory.mkdir(parents=True, exist_ok=True)
    joblib_path = directory / "dev24_layer2_qeq_local_phys_cell_equal.joblib"
    json_path = directory / "dev24_layer2_qeq_local_phys_cell_equal.json"
    _save_joblib(joblib_path, estimator)
    sha256 = compute_file_sha256(joblib_path)
    meta = dict(
        train_cells=sorted(actual_cells),
        cell_count=len(actual_cells),
        endpoint_count=len(rows),
        n=int(len(y_p2d)),
        feature_dim=int(x.shape[1]),
        feature_schema="qeq_local_phys",
        weighting="cell_equal",
        prediction_target="Q_P2D - Q_eq_bounded",
        estimator="StandardScaler + HistGradientBoostingRegressor(max_iter=250, early_stopping=False, random_state=0)",
        surrogate_sha256=sha256,
        surrogate_path=str(joblib_path.resolve()),
        zero_validation_leakage=True,
        zero_test_leakage=True,
        validation_overlap_count=len(actual_cells & canonical_val),
        test_overlap_count=len(actual_cells & canonical_test),
        synthetic_cv_mae_mah=float(errors.mean()),
        synthetic_cv_cell_eq_mae_mah=float(np.mean(cell_maes_all)),
        splits=splits,
    )
    publish(json_path, meta)
    print(json.dumps(meta, indent=2))


def make_pool(entry, cfg, k, rank):
    import joblib
    import torch
    from data_processing.mj1_raw_qv import load_config
    from identification_11d.endpoint_condition import extract_endpoint_native_condition
    from identification_11d.endpoint_evaluation import (
        _CountingPosterior,
        bounded_posterior_draws,
        deterministic_endpoint_seed,
        select_capacity_weighted_medoid,
        select_density_top_half_medoid,
        select_in_domain_medoid,
    )
    from identification_11d.endpoint_shared import _condition_transformer_from_spec
    from mscc_simulation.endpoint_state import NativeEndpointContext, load_endpoint_checkpoint

    model = Path(cfg["model_artifact_root"])
    prior = load_config(cfg["source_contracts"]["prior"])
    context = NativeEndpointContext.from_rpt_checkpoint(
        load_endpoint_checkpoint(entry["checkpoint_path"])
    )
    if (context.cell_id, context.rpt_cycle) != (entry["cell_id"], entry["target_rpt_cycle"]):
        raise ValueError("outer evaluation checkpoint identity mismatch")
    projector = _condition_transformer_from_spec(read(model / "estimator_spec.json"))
    if (
        set(projector.training_cell_ids) != set(cfg["cell_groups"]["train"])
        or projector.output_dim != rank
    ):
        raise ValueError("unexpected scaler training cells or fitted SVD dimension")
    native = extract_endpoint_native_condition(
        context, allowed_source_phases=projector.allowed_source_phases
    )
    z = projector.scaler.transform(native).astype(float)
    basis = projector.projection_matrix
    residual = float(np.linalg.norm(z - (z @ basis.T) @ basis))
    qv = np.load(entry["observation_qv_path"], allow_pickle=False)
    if qv.shape != (100, 2):
        raise ValueError("expected a registered 100 x 2 Q-V observation")
    query = np.concatenate((qv.ravel(), projector.transform(native))).astype("float32")
    posterior = _CountingPosterior.load(model, prior, device="cpu")
    seed = deterministic_endpoint_seed(
        cell_id=context.cell_id, rpt_cycle=context.rpt_cycle, base_seed=0
    )
    draws, report = bounded_posterior_draws(posterior, query, count=64, seed=seed)
    if len(draws) != 64:
        raise RuntimeError(f"bounded pool incomplete: {report}")
    with torch.inference_mode():
        logp = (
            posterior.log_prob(draws, np.repeat(query[None, :], len(draws), axis=0)).cpu().numpy()
        )
    predictor = joblib.load(root() / "surrogates" / f"fold_{k}.joblib")
    predicted = predictor.predict(capacity_features(draws, context.boundary.accessible_fraction))
    selections = (
        select_in_domain_medoid(draws, prior_config=prior),
        select_density_top_half_medoid(draws, logp, prior_config=prior),
        select_capacity_weighted_medoid(draws, predicted, prior_config=prior),
    )
    return dict(
        fold=k,
        rank=rank,
        cell_id=context.cell_id,
        rpt=context.rpt_cycle,
        effective_seed=seed,
        model_dir=str(model),
        seed_mode="per_endpoint_hash",
        base_seed=0,
        off_subspace_l2=residual,
        rejection_report=report,
        draws=draws.tolist(),
        log_prob=logp.tolist(),
        predicted_capacity_ah=predicted.tolist(),
        selected={name: result[1] for name, result in zip(SELECTORS, selections)},
    )


def reload_particle(entry, pool, idx, directory):
    """Bind the preselected particle in a private instance of the registered replay CLI."""
    import importlib.util
    import traceback
    import pybamm

    path = Path(__file__).with_name("joule_mj1_phase2_replay_eval.py")
    spec = importlib.util.spec_from_file_location("c2_particle_replay", path)
    replay = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(replay)
    coords = pool["draws"][idx]
    replay.infer_endpoint_conditional_11d = lambda **kwargs: dict(
        sampling_coordinates_11d=coords,
        rejection_report=pool["rejection_report"],
        summary_role="selected_from_shared_development_cv_pool",
    )
    with tempfile.TemporaryDirectory(dir=directory) as tmp:
        try:
            replay.evaluate_pure_draw0_endpoint(
                model_dir=Path(pool["model_dir"]),
                entry=entry,
                output_dir=Path(tmp),
                draw_seed=pool["effective_seed"],
            )
            row = read(Path(tmp) / f"{entry['slug']}.json")
        except (pybamm.SolverError, RuntimeError) as exc:
            if not isinstance(exc, pybamm.SolverError) and "IDA_" not in str(exc):
                raise
            row = dict(
                status="execution_failed",
                error=str(exc),
                traceback=traceback.format_exc(),
                pass_5mah=False,
            )
    for key in ("draw_0_coordinates", "draw_index", "inference_api"):
        row.pop(key, None)
    row.update(
        particle_index=idx,
        coordinates=coords,
        cell_id=pool["cell_id"],
        target_rpt_cycle=pool["rpt"],
        model_dir=pool["model_dir"],
    )
    return row


def eval_endpoint(index, rank):
    import fcntl
    import torch

    torch.set_num_threads(1)
    manifest = read(root() / "manifest.json")
    entry = manifest["endpoints"][index]
    folds = manifest["folds"]
    (k,) = [i for i, fold in enumerate(folds) if entry["cell_id"] in fold["outer"]]
    cfg = read(root() / "configs" / f"fold_{k}_svd{rank}.json")
    fit_ids = {row["cell_id"] for row in cfg["cell_endpoints"]}
    if entry["cell_id"] not in DEV or fit_ids != DEV - set(folds[k]["outer"]):
        raise ValueError("outer evaluation overlaps training or uses unregistered cells")
    directory = root() / "reloads" / f"fold_{k}_svd{rank}" / entry["slug"]
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        pool_path = directory / "pool.json"
        if not pool_path.exists():
            publish(pool_path, make_pool(entry, cfg, k, rank))
        pool = read(pool_path)
        for idx in sorted(set(pool["selected"].values())):
            out = directory / f"particle_{idx}.json"
            if not out.exists():
                publish(out, reload_particle(entry, pool, idx, directory))


def metrics(rows):
    from scipy.stats import spearmanr

    finite = [r for r in rows if r["err"] is not None]
    errors = [r["err"] for r in finite]
    residuals = [r["residual"] for r in finite]
    rho = (
        float(spearmanr(residuals, errors).statistic)
        if len(set(errors)) > 1 and len(set(residuals)) > 1
        else None
    )
    return dict(
        n=len(rows),
        passes=sum(r["pass"] for r in rows),
        crashes=len(rows) - len(finite),
        finite_n=len(finite),
        mae_mah=float(np.mean(errors)) if errors else None,
        median_abs_error_mah=float(np.median(errors)) if errors else None,
        mean_off_subspace_l2=float(np.mean([r["residual"] for r in rows])),
        spearman_residual_vs_abs_error=rho,
    )


def aggregate():
    manifest = read(root() / "manifest.json")
    rows = []
    unique = 0
    for k, fold in enumerate(manifest["folds"]):
        for entry in manifest["endpoints"]:
            if entry["cell_id"] not in fold["outer"]:
                continue
            for rank in RANKS:
                directory = root() / "reloads" / f"fold_{k}_svd{rank}" / entry["slug"]
                pool = read(directory / "pool.json")
                if (pool["fold"], pool["rank"], pool["cell_id"], pool["rpt"]) != (
                    k,
                    rank,
                    entry["cell_id"],
                    entry["target_rpt_cycle"],
                ):
                    raise ValueError("paired pool identity mismatch")
                unique += len(set(pool["selected"].values()))
                for selector in SELECTORS:
                    idx = pool["selected"][selector]
                    replay = read(directory / f"particle_{idx}.json")
                    if (
                        replay["particle_index"] != idx
                        or replay["coordinates"] != pool["draws"][idx]
                        or replay["model_dir"] != pool["model_dir"]
                    ):
                        raise ValueError("reload does not match its model and selected particle")
                    from mscc_simulation.capacity_metrics import passes_capacity_tolerance

                    error = replay.get("abs_capacity_err_ah")
                    if (replay["status"] == "completed") != (
                        error is not None and np.isfinite(error)
                    ):
                        raise ValueError("unexpected reload status or capacity error")
                    q_rel = replay.get("q_reload_ah")
                    q_obs = replay.get("q_obs_ah")
                    passed = (
                        bool(passes_capacity_tolerance(q_rel, q_obs))
                        if replay["status"] == "completed" and q_rel is not None and q_obs is not None
                        else (bool(passes_capacity_tolerance(error, 0.0)) if replay["status"] == "completed" else False)
                    )
                    rows.append(
                        dict(
                            rank=rank,
                            selector=selector,
                            cell_id=pool["cell_id"],
                            rpt=pool["rpt"],
                            provenance={"mdh": "mdh_multi_rpt", "mscc": "phase2_mscc_chain"}[
                                entry["protocol_source"]
                            ],
                            residual=pool["off_subspace_l2"],
                            err=None if error is None else error * 1000,
                            **{"pass": passed},
                        )
                    )
    table = []
    for rank in RANKS:
        for selector in SELECTORS:
            subset = [r for r in rows if r["rank"] == rank and r["selector"] == selector]
            if len({(r["cell_id"], r["rpt"]) for r in subset}) != len(subset) or len(subset) != 90:
                raise ValueError("incomplete paired evaluation")
            table.append(
                dict(
                    rank=rank,
                    selector=selector,
                    overall=metrics(subset),
                    by_rpt={
                        rpt: metrics([r for r in subset if r["rpt"] == rpt])
                        for rpt in (200, 300, 400, 500)
                    },
                    by_provenance={
                        s: metrics([r for r in subset if r["provenance"] == s])
                        for s in ("mdh_multi_rpt", "phase2_mscc_chain")
                    },
                )
            )
    winner = min(
        table,
        key=lambda row: (
            -row["overall"]["passes"],
            row["overall"]["crashes"],
            row["overall"]["mae_mah"] if row["overall"]["finite_n"] else float("inf"),
        ),
    )
    publish(
        root() / "c2_dev_4fold_cv_summary.json",
        dict(
            development_endpoints=90,
            posterior_pools=180,
            unique_reloads=unique,
            table=table,
            synthetic_surrogates=[read(root() / "surrogates" / f"fold_{k}.json") for k in range(4)],
            selection_criterion="most strict 5 mAh passes, then fewest crashes, then lowest finite MAE",
            evaluation_semantics="registered_endpoint_conditional_0p1c_reload_consistency",
            development_recommendation=[winner["rank"], winner["selector"]],
            rows=rows,
            parameter_truth_available=False,
            verdict_emitted=False,
        ),
    )


def layer2_root():
    return root() / "layer2_qeq_diagnostic"


def _fit_hgb_weighted(x, y, sample_weight=None):
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    estimator = make_pipeline(
        StandardScaler(),
        HistGradientBoostingRegressor(max_iter=250, early_stopping=False, random_state=0),
    )
    if sample_weight is None:
        estimator.fit(x, y)
    else:
        estimator.fit(x, y, histgradientboostingregressor__sample_weight=sample_weight)
    return estimator


def _cell_equal_weights(groups):
    unique, inverse, counts = np.unique(groups, return_inverse=True, return_counts=True)
    weights = 1.0 / counts[inverse].astype(np.float64)
    return weights * (len(weights) / float(weights.sum()))


def _pool_qeq_feasibility_summary(qeq_list):
    n_total = int(sum(len(q["q_eq_bounded_ah"]) for q in qeq_list))
    n_42 = int(sum(int(q["root_42_feasible"].sum()) for q in qeq_list))
    n_25 = int(sum(int(q["root_25_feasible"].sum()) for q in qeq_list))
    n_both = int(sum(int(q["both_roots_feasible"].sum()) for q in qeq_list))
    m42 = np.concatenate([q["margin_42_v"] for q in qeq_list])
    m25 = np.concatenate([q["margin_25_v"] for q in qeq_list])
    return dict(
        particle_count=n_total,
        root_42_feasible_count=n_42,
        root_25_feasible_count=n_25,
        both_roots_feasible_count=n_both,
        root_42_infeasible_count=n_total - n_42,
        root_25_infeasible_count=n_total - n_25,
        margin_42_v_min=float(m42.min()),
        margin_42_v_median=float(np.median(m42)),
        margin_25_v_min=float(m25.min()),
        margin_25_v_median=float(np.median(m25)),
    )


def layer2_ablate():
    """Run strictly zero-leakage inner whole-cell CV ablation for Layer-2 Q_eq + residual."""
    from sklearn.model_selection import GroupKFold
    from data_processing.mj1_raw_qv import load_config
    from identification_11d.endpoint_evaluation import select_capacity_weighted_medoid
    from identification_11d.layer2_qeq import (
        FEATURE_SET_NAMES,
        build_layer2_feature_matrix,
        compute_quasi_static_capacity_window,
        extract_checkpoint_local_summary,
    )

    canonical_dev, canonical_val, canonical_test = _canonical_split_cells()
    manifest = read(root() / "manifest.json")
    endpoints = manifest["endpoints"]
    folds = manifest["folds"]
    if len(endpoints) != 90 or {int(e["cell_id"]) for e in endpoints} != DEV:
        raise ValueError("manifest endpoints must cover exactly the 24 DEV cells (90 endpoints)")
    if (DEV & canonical_val) or (DEV & canonical_test) or not DEV.issubset(canonical_dev):
        raise ValueError("DEV cohort violates canonical split")

    prior_path = Path(__file__).resolve().parents[1] / "configs/sbi_0p1c_prior.json"
    prior = load_config(prior_path)
    out_dir = layer2_root()
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "surrogates").mkdir(parents=True, exist_ok=True)

    # Precompute pre-solve checkpoint summaries, synthetic pool features, and outer pool features.
    endpoint_data = []
    for idx, entry in enumerate(endpoints):
        (fold_k,) = [k for k, f in enumerate(folds) if entry["cell_id"] in f["outer"]]
        ckpt_summary = extract_checkpoint_local_summary(entry["checkpoint_path"])
        if (ckpt_summary["cell_id"], ckpt_summary["rpt_cycle"]) != (
            int(entry["cell_id"]),
            int(entry["target_rpt_cycle"]),
        ):
            raise ValueError(f"checkpoint identity mismatch for {entry['slug']}")

        syn_thetas, syn_q_p2d = [], []
        for pool in (entry, *entry["extra_pools"]):
            pdir = Path(pool["pool_dir"])
            native = read(pdir / "native_condition.json")
            if (native["cell_id"], native["rpt_cycle"]) != (
                entry["cell_id"],
                entry["target_rpt_cycle"],
            ):
                raise ValueError("synthetic pool identity differs from endpoint")
            if abs(float(native["accessible_fraction"]) - float(ckpt_summary["accessible_fraction"])) > 1e-9:
                raise ValueError(f"accessible_fraction mismatch for {entry['slug']}")
            with np.load(pdir / "completed_samples.npz", allow_pickle=False) as ds:
                syn_thetas.append(ds["theta"].astype(np.float64))
                syn_q_p2d.append(ds["observations"][:, -1, 0].astype(np.float64) * 3.5)
        syn_theta = np.vstack(syn_thetas)
        syn_y = np.concatenate(syn_q_p2d)
        syn_qeq = compute_quasi_static_capacity_window(
            syn_theta, ckpt_summary["accessible_fraction"]
        )
        syn_x = {
            fset: build_layer2_feature_matrix(
                syn_theta, ckpt_summary, feature_set=fset, qeq_window=syn_qeq
            )
            for fset in FEATURE_SET_NAMES
        }

        reloads_dir = root() / "reloads" / f"fold_{fold_k}_svd10" / entry["slug"]
        pool = read(reloads_dir / "pool.json")
        draws = np.asarray(pool["draws"], dtype=np.float64)
        pool_qeq = compute_quasi_static_capacity_window(draws, ckpt_summary["accessible_fraction"])
        pool_x = {
            fset: build_layer2_feature_matrix(
                draws, ckpt_summary, feature_set=fset, qeq_window=pool_qeq
            )
            for fset in FEATURE_SET_NAMES
        }
        cached_particles = {}
        for pfile in sorted(reloads_dir.glob("particle_*.json")):
            pdata = read(pfile)
            if pdata.get("status") == "completed" and pdata.get("q_reload_ah") is not None:
                cached_particles[int(pdata["particle_index"])] = float(pdata["q_reload_ah"])

        endpoint_data.append(
            dict(
                index=idx,
                fold=fold_k,
                entry=entry,
                ckpt_summary=ckpt_summary,
                syn_y=syn_y,
                syn_qeq=syn_qeq,
                syn_x=syn_x,
                pool_draws=draws,
                pool_qeq=pool_qeq,
                pool_x=pool_x,
                reloads_dir=str(reloads_dir),
                cached_particles=cached_particles,
            )
        )

    weightings = ("uniform", "cell_equal")
    strategy_keys = [(fset, wmode) for fset in FEATURE_SET_NAMES for wmode in weightings]
    strategy_oof_syn = {key: [] for key in strategy_keys}
    strategy_oof_syn_cells = {key: [] for key in strategy_keys}
    strategy_cached_abs_err = {key: [] for key in strategy_keys}
    strategy_pair_abs_err = {key: [] for key in strategy_keys}
    strategy_pair_dir_match = {key: [] for key in strategy_keys}
    fold_winners = []
    selections = []
    missing_backfills = []

    for k, fold in enumerate(folds):
        train_cells = set(fold["train"] + fold["stopping"])
        outer_cells = set(fold["outer"])
        if train_cells != DEV - outer_cells or len(train_cells) != 18 or (train_cells & outer_cells):
            raise ValueError(f"fold {k} train/outer split invariant violated")
        tr_eps = [ep for ep in endpoint_data if ep["entry"]["cell_id"] in train_cells]
        ev_eps = [ep for ep in endpoint_data if ep["entry"]["cell_id"] in outer_cells]

        y_tr = np.concatenate([ep["syn_y"] for ep in tr_eps])
        qeq_tr = np.concatenate([ep["syn_qeq"]["q_eq_bounded_ah"] for ep in tr_eps])
        groups_tr = np.concatenate(
            [np.full(len(ep["syn_y"]), int(ep["entry"]["cell_id"])) for ep in tr_eps]
        )

        fold_strategy_scores = []
        fold_models = {}
        for fset, wmode in strategy_keys:
            x_tr = np.vstack([ep["syn_x"][fset] for ep in tr_eps])
            y_target = y_tr if fset == "baseline_14d" else (y_tr - qeq_tr)
            oof_pred = np.empty(len(y_tr), dtype=np.float64)
            for tr_idx, va_idx in GroupKFold(3).split(x_tr, y_target, groups_tr):
                sw = _cell_equal_weights(groups_tr[tr_idx]) if wmode == "cell_equal" else None
                est = _fit_hgb_weighted(x_tr[tr_idx], y_target[tr_idx], sample_weight=sw)
                pred_val = est.predict(x_tr[va_idx])
                if fset != "baseline_14d":
                    pred_val = pred_val + qeq_tr[va_idx]
                oof_pred[va_idx] = pred_val

            abs_err_mah = 1000.0 * np.abs(oof_pred - y_tr)
            row_mae = float(abs_err_mah.mean())
            cell_maes = [
                float(abs_err_mah[groups_tr == cid].mean()) for cid in sorted(train_cells)
            ]
            cell_eq_mae = float(np.mean(cell_maes))
            strategy_oof_syn[(fset, wmode)].append(abs_err_mah)
            strategy_oof_syn_cells[(fset, wmode)].extend(cell_maes)

            sw_full = _cell_equal_weights(groups_tr) if wmode == "cell_equal" else None
            full_est = _fit_hgb_weighted(x_tr, y_target, sample_weight=sw_full)
            fold_models[(fset, wmode)] = full_est
            fold_strategy_scores.append(
                dict(
                    feature_set=fset,
                    weighting=wmode,
                    inner_synthetic_row_mae_mah=row_mae,
                    inner_synthetic_cell_eq_mae_mah=cell_eq_mae,
                )
            )

            # Evaluate out-of-fold on cached particles & within-endpoint pairs (diagnostic only)
            for ep in ev_eps:
                pred_pool = full_est.predict(ep["pool_x"][fset])
                if fset != "baseline_14d":
                    pred_pool = pred_pool + ep["pool_qeq"]["q_eq_bounded_ah"]
                c_items = sorted(ep["cached_particles"].items())
                for pidx, q_obs in c_items:
                    strategy_cached_abs_err[(fset, wmode)].append(
                        abs(float(pred_pool[pidx]) - q_obs) * 1000.0
                    )
                for i_a in range(len(c_items)):
                    for i_b in range(i_a + 1, len(c_items)):
                        idx_a, qa = c_items[i_a]
                        idx_b, qb = c_items[i_b]
                        dq_obs = qb - qa
                        dq_pred = float(pred_pool[idx_b] - pred_pool[idx_a])
                        strategy_pair_abs_err[(fset, wmode)].append(abs(dq_pred - dq_obs) * 1000.0)
                        strategy_pair_dir_match[(fset, wmode)].append(
                            int((dq_pred * dq_obs > 0.0) or (dq_pred == 0.0 and dq_obs == 0.0))
                        )

        # Pick strictly from inner whole-cell CV among Q_eq residual strategies (zero outer contact)
        qeq_candidates = [s for s in fold_strategy_scores if s["feature_set"] != "baseline_14d"]
        winner = min(
            qeq_candidates,
            key=lambda s: (
                s["inner_synthetic_cell_eq_mae_mah"],
                s["inner_synthetic_row_mae_mah"],
                s["feature_set"],
                s["weighting"],
            ),
        )
        win_key = (winner["feature_set"], winner["weighting"])
        win_est = fold_models[win_key]
        _save_joblib(out_dir / "surrogates" / f"fold_{k}.joblib", win_est)
        fold_winners.append(
            dict(
                fold=k,
                train_cells=sorted(train_cells),
                outer_cells=sorted(outer_cells),
                winning_strategy=winner,
                all_inner_cv_strategies=fold_strategy_scores,
            )
        )

        for ep in ev_eps:
            pred_q = win_est.predict(ep["pool_x"][winner["feature_set"]]) + ep["pool_qeq"]["q_eq_bounded_ah"]
            _, selected_idx, medoid_report = select_capacity_weighted_medoid(
                ep["pool_draws"], pred_q, prior_config=prior
            )
            particle_path = Path(ep["reloads_dir"]) / f"particle_{selected_idx}.json"
            cached = particle_path.is_file()
            item = dict(
                index=ep["index"],
                fold=k,
                cell_id=int(ep["entry"]["cell_id"]),
                rpt=int(ep["entry"]["target_rpt_cycle"]),
                slug=ep["entry"]["slug"],
                winning_feature_set=winner["feature_set"],
                winning_weighting=winner["weighting"],
                selected_particle_index=int(selected_idx),
                selected_predicted_capacity_ah=float(pred_q[selected_idx]),
                selected_q_eq_bounded_ah=float(ep["pool_qeq"]["q_eq_bounded_ah"][selected_idx]),
                selected_q_eq_raw_ah=(
                    None
                    if not np.isfinite(ep["pool_qeq"]["q_eq_raw_ah"][selected_idx])
                    else float(ep["pool_qeq"]["q_eq_raw_ah"][selected_idx])
                ),
                selected_both_roots_feasible=bool(ep["pool_qeq"]["both_roots_feasible"][selected_idx]),
                medoid_report=medoid_report,
                reloads_dir=ep["reloads_dir"],
                particle_path=str(particle_path),
                cached_on_disk=bool(cached),
            )
            selections.append(item)
            if not cached:
                missing_backfills.append(
                    dict(
                        task_index=len(missing_backfills),
                        endpoint_index=ep["index"],
                        fold=k,
                        slug=ep["entry"]["slug"],
                        particle_index=int(selected_idx),
                        particle_path=str(particle_path),
                    )
                )

    ablation_table = []
    for fset, wmode in strategy_keys:
        syn_all = np.concatenate(strategy_oof_syn[(fset, wmode)])
        cached_errs = np.asarray(strategy_cached_abs_err[(fset, wmode)], dtype=np.float64)
        pair_errs = np.asarray(strategy_pair_abs_err[(fset, wmode)], dtype=np.float64)
        pair_dirs = np.asarray(strategy_pair_dir_match[(fset, wmode)], dtype=np.int64)
        ablation_table.append(
            dict(
                feature_set=fset,
                weighting=wmode,
                target="Q_P2D" if fset == "baseline_14d" else "Q_P2D - Q_eq_bounded",
                inner_synthetic_row_mae_mah=float(syn_all.mean()),
                inner_synthetic_cell_eq_mae_mah=float(np.mean(strategy_oof_syn_cells[(fset, wmode)])),
                cached_particle_count=int(len(cached_errs)),
                cached_particle_mae_mah=float(cached_errs.mean()) if len(cached_errs) else None,
                paired_count=int(len(pair_errs)),
                paired_relative_diff_mae_mah=float(pair_errs.mean()) if len(pair_errs) else None,
                paired_direction_agreement_count=int(pair_dirs.sum()),
                paired_direction_agreement_rate=float(pair_dirs.mean()) if len(pair_dirs) else None,
            )
        )

    selections.sort(key=lambda r: r["index"])
    payload = dict(
        schema_version=1,
        zero_validation_leakage=True,
        zero_test_leakage=True,
        development_endpoints=len(selections),
        synthetic_qeq_feasibility=_pool_qeq_feasibility_summary(
            [ep["syn_qeq"] for ep in endpoint_data]
        ),
        outer_pool_qeq_feasibility=_pool_qeq_feasibility_summary(
            [ep["pool_qeq"] for ep in endpoint_data]
        ),
        ablation_table=ablation_table,
        fold_winners=fold_winners,
        selections=selections,
        cached_selection_count=sum(int(s["cached_on_disk"]) for s in selections),
        missing_backfill_count=len(missing_backfills),
        missing_backfills=missing_backfills,
    )
    publish(out_dir / "ablation_and_selection.json", payload)
    print(
        json.dumps(
            dict(
                cached_selection_count=payload["cached_selection_count"],
                missing_backfill_count=payload["missing_backfill_count"],
                fold_winners=[
                    dict(
                        fold=w["fold"],
                        feature_set=w["winning_strategy"]["feature_set"],
                        weighting=w["winning_strategy"]["weighting"],
                        inner_cell_eq_mae_mah=w["winning_strategy"]["inner_synthetic_cell_eq_mae_mah"],
                    )
                    for w in fold_winners
                ],
                ablation_table=ablation_table,
            ),
            indent=2,
        )
    )


def _registered_protocol_source_by_key() -> dict[tuple[int, int], str] | None:
    tpl_path = root().parent / "configs" / TEMPLATE
    if not tpl_path.is_file():
        return None
    tpl = read(tpl_path)
    endpoints = tpl.get("cell_endpoints")
    if not isinstance(endpoints, list) or not endpoints:
        return None
    mapping: dict[tuple[int, int], str] = {}
    for row in endpoints:
        if int(row["cell_id"]) not in DEV:
            continue
        key = (int(row["cell_id"]), int(row["target_rpt_cycle"]))
        mapping[key] = str(row["protocol_source"])
    return mapping


def _registered_observation_qv_path(
    entry: Mapping[str, Any],
    *,
    registered_sources: Mapping[tuple[int, int], str] | None = None,
) -> Path:
    source = str(entry.get("protocol_source", ""))
    cell_id = int(entry["cell_id"])
    rpt_cycle = int(entry["target_rpt_cycle"])
    slug = str(entry.get("slug", ""))
    expected_slug = f"{source}_cell_{cell_id}_rpt_{rpt_cycle}"
    if slug and slug != expected_slug:
        raise ValueError(
            f"manifest slug {slug!r} disagrees with protocol_source {source!r} "
            f"for (cell_{cell_id}, RPT{rpt_cycle})"
        )
    if registered_sources is not None:
        key = (cell_id, rpt_cycle)
        expected_source = registered_sources.get(key)
        if expected_source is None or expected_source != source:
            raise ValueError(
                f"manifest protocol_source {source!r} disagrees with registered template "
                f"protocol_source {expected_source!r} for (cell_{cell_id}, RPT{rpt_cycle})"
            )
    if source == "mdh":
        return (
            data_root()
            / "LG_MJ1"
            / "observations"
            / f"cell_{cell_id}"
            / f"rpt_{rpt_cycle}"
            / "observation_qv.npy"
        ).resolve()
    if source == "mscc":
        start_rpt = int(entry.get("start_rpt_cycle", rpt_cycle - 100))
        if start_rpt != rpt_cycle - 100:
            raise ValueError(
                f"unexpected mscc interval ({start_rpt}->{rpt_cycle}) for cell_{cell_id}"
            )
        return (
            results_root()
            / "MSCC"
            / "joule_mj1_phase2_mscc_chains"
            / f"cell_{cell_id}"
            / f"interval_{start_rpt}_{rpt_cycle}"
            / "observation_qv.npy"
        ).resolve()
    raise ValueError(f"unsupported protocol_source {source!r} for registered observation key")


def _validated_particle_index(raw_value: Any, draw_count: int, *, label: str) -> int:
    if isinstance(raw_value, bool) or not isinstance(raw_value, (int, np.integer)):
        raise ValueError(f"{label} must be an integer, got {raw_value!r}")
    idx = int(raw_value)
    if not (0 <= idx < int(draw_count)):
        raise ValueError(f"{label} {idx} out of valid range [0, {draw_count})")
    return idx


def _authoritative_q_obs_ah(
    entry,
    *,
    registered_sources: Mapping[tuple[int, int], str] | None = None,
) -> float:
    cell_id = int(entry["cell_id"])
    rpt_cycle = int(entry["target_rpt_cycle"])
    sources = (
        registered_sources
        if registered_sources is not None
        else _registered_protocol_source_by_key()
    )
    canonical_obs = _registered_observation_qv_path(entry, registered_sources=sources)
    if not canonical_obs.is_file():
        raise FileNotFoundError(
            f"missing registered observation Q-V for ({entry.get('protocol_source')}, cell_{cell_id}, RPT{rpt_cycle}): {canonical_obs}"
        )
    declared = entry.get("observation_qv_path")
    if declared is not None:
        declared_path = Path(resolve_input(declared)).resolve()
        if declared_path != canonical_obs:
            raise ValueError(
                f"manifest observation_qv_path {declared_path} does not match "
                f"registered observation {canonical_obs} for (cell_{cell_id}, RPT{rpt_cycle})"
            )
    canonical_qv = np.asarray(
        np.load(canonical_obs, allow_pickle=False), dtype=np.float64
    ).reshape(100, 2)
    if not np.isfinite(canonical_qv).all():
        raise ValueError(f"non-finite authoritative observation Q-V at {canonical_obs}")
    return float(canonical_qv[-1, 0] * 3.5)


def layer2_eval_one(task_index: int):
    """Run real P2D replay for one uncached Layer-2 selected particle with independent identity checks."""
    import fcntl
    import torch

    torch.set_num_threads(1)
    canonical_dev, canonical_val, canonical_test = _canonical_split_cells()
    ablation = read(layer2_root() / "ablation_and_selection.json")
    tasks = ablation["missing_backfills"]
    if not (0 <= int(task_index) < len(tasks)):
        raise IndexError(f"task_index {task_index} out of range [0, {len(tasks)})")
    task = tasks[int(task_index)]
    manifest = read(root() / "manifest.json")
    endpoint_idx = int(task["endpoint_index"])
    if not (0 <= endpoint_idx < len(manifest["endpoints"])):
        raise IndexError(f"endpoint_index {endpoint_idx} out of range")
    entry = manifest["endpoints"][endpoint_idx]
    cell_id = int(entry["cell_id"])
    if (
        cell_id not in canonical_dev
        or cell_id not in DEV
        or cell_id in canonical_val
        or cell_id in canonical_test
    ):
        raise ValueError(
            f"layer2-eval-one rejected non-DEV or validation/test cell_id={cell_id}"
        )

    k = int(task["fold"])
    if not (0 <= k < len(manifest["folds"])) or cell_id not in manifest["folds"][k]["outer"]:
        raise ValueError(f"fold {k} outer split does not contain cell_id={cell_id}")
    if entry["slug"] != task["slug"]:
        raise ValueError("backfill task slug mismatch")

    matching_selections = [
        sel for sel in ablation["selections"] if int(sel["index"]) == endpoint_idx
    ]
    if len(matching_selections) != 1:
        raise ValueError(f"expected unique selection for endpoint_index={endpoint_idx}")
    sel = matching_selections[0]
    raw_task_particle = task["particle_index"]
    raw_sel_particle = sel["selected_particle_index"]
    if (
        isinstance(raw_task_particle, bool)
        or not isinstance(raw_task_particle, (int, np.integer))
        or isinstance(raw_sel_particle, bool)
        or not isinstance(raw_sel_particle, (int, np.integer))
    ):
        raise ValueError("backfill or selection particle_index must be an integer")
    particle_idx = int(raw_task_particle)
    if (
        int(sel["fold"]) != k
        or int(sel["cell_id"]) != cell_id
        or int(sel["rpt"]) != int(entry["target_rpt_cycle"])
        or sel["slug"] != entry["slug"]
        or int(raw_sel_particle) != particle_idx
    ):
        raise ValueError(
            "backfill task fold, endpoint identity, or particle_index disagrees with frozen selection"
        )

    directory = root() / "reloads" / f"fold_{k}_svd10" / entry["slug"]
    pool = read(directory / "pool.json")
    if (int(pool["fold"]), int(pool["rank"]), int(pool["cell_id"]), int(pool["rpt"])) != (
        k,
        10,
        cell_id,
        int(entry["target_rpt_cycle"]),
    ):
        raise ValueError("pool.json identity disagrees with manifest/fold")
    particle_idx = _validated_particle_index(
        particle_idx, len(pool["draws"]), label="selected particle_index"
    )

    out = directory / f"particle_{particle_idx}.json"
    with (directory / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not out.exists():
            publish(out, reload_particle(entry, pool, particle_idx, directory))


layer2_eval_missing = layer2_eval_one


def layer2_aggregate():
    """Aggregate strict 90-endpoint 4-fold development CV results for Layer-2 Q_eq + residual."""
    from mscc_simulation.capacity_metrics import passes_capacity_tolerance

    canonical_dev, canonical_val, canonical_test = _canonical_split_cells()
    manifest = read(root() / "manifest.json")
    ablation = read(layer2_root() / "ablation_and_selection.json")
    c2_summary = read(root() / "c2_dev_4fold_cv_summary.json")
    endpoints_by_index = {i: e for i, e in enumerate(manifest["endpoints"])}

    rows = []
    for sel in ablation["selections"]:
        entry = endpoints_by_index[int(sel["index"])]
        cell_id = int(entry["cell_id"])
        rpt_cycle = int(entry["target_rpt_cycle"])
        if (
            cell_id not in canonical_dev
            or cell_id not in DEV
            or cell_id in canonical_val
            or cell_id in canonical_test
        ):
            raise ValueError(f"layer2-aggregate rejected non-DEV cell_id={cell_id}")
        k = int(sel["fold"])
        if cell_id not in manifest["folds"][k]["outer"]:
            raise ValueError(f"selection fold {k} does not contain cell_id={cell_id}")
        if (int(sel["cell_id"]), int(sel["rpt"])) != (cell_id, rpt_cycle):
            raise ValueError("selection identity disagrees with manifest")

        directory = root() / "reloads" / f"fold_{k}_svd10" / entry["slug"]
        pool = read(directory / "pool.json")
        if (int(pool["fold"]), int(pool["rank"]), int(pool["cell_id"]), int(pool["rpt"])) != (
            k,
            10,
            cell_id,
            rpt_cycle,
        ):
            raise ValueError("pool.json identity disagrees with manifest/selection")

        idx = _validated_particle_index(
            sel["selected_particle_index"], len(pool["draws"]), label="selected_particle_index"
        )
        replay_path = directory / f"particle_{idx}.json"
        if not replay_path.is_file():
            raise FileNotFoundError(f"missing Layer-2 replay result: {replay_path}")
        replay = read(replay_path)
        replay_idx = _validated_particle_index(
            replay.get("particle_index"), len(pool["draws"]), label="replay particle_index"
        )
        if (
            int(replay.get("cell_id", -1)) != cell_id
            or int(replay.get("target_rpt_cycle", -1)) != rpt_cycle
            or replay_idx != idx
            or replay.get("model_dir") != pool["model_dir"]
            or not np.array_equal(
                np.asarray(replay.get("coordinates"), dtype=np.float64),
                np.asarray(pool["draws"][idx], dtype=np.float64),
            )
        ):
            raise ValueError(f"reload identity mismatch for {replay_path}")

        auth_q_obs = _authoritative_q_obs_ah(entry)
        recorded_q_obs = replay.get("q_obs_ah")
        if recorded_q_obs is not None:
            if not np.isfinite(recorded_q_obs) or abs(float(recorded_q_obs) - auth_q_obs) > 1e-9:
                raise ValueError(
                    f"replay q_obs_ah ({recorded_q_obs}) differs from authoritative {auth_q_obs} at {replay_path}"
                )

        if replay["status"] == "completed":
            q_rel = replay.get("q_reload_ah")
            if q_rel is None or not np.isfinite(q_rel):
                raise ValueError(f"completed replay lacks finite q_reload_ah at {replay_path}")
            if recorded_q_obs is None:
                raise ValueError(f"completed replay lacks q_obs_ah at {replay_path}")
            recomputed_abs_err = abs(float(q_rel) - auth_q_obs)
            recorded_err = replay.get("abs_capacity_err_ah")
            if (
                recorded_err is None
                or not np.isfinite(recorded_err)
                or float(recorded_err) < 0.0
                or abs(float(recorded_err) - recomputed_abs_err) > 1e-9
            ):
                raise ValueError(
                    f"replay abs_capacity_err_ah ({recorded_err}) is invalid or disagrees with "
                    f"|q_reload_ah - q_obs_ah| ({recomputed_abs_err}) at {replay_path}"
                )
            error = recomputed_abs_err
            passed = bool(passes_capacity_tolerance(float(q_rel), auth_q_obs))
        else:
            recorded_err = replay.get("abs_capacity_err_ah")
            if recorded_err is not None and np.isfinite(recorded_err):
                raise ValueError("non-completed replay unexpectedly reports finite capacity error")
            q_rel = None
            error = None
            passed = False

        rows.append(
            dict(
                index=int(sel["index"]),
                fold=k,
                rank=10,
                cell_id=cell_id,
                rpt=rpt_cycle,
                slug=entry["slug"],
                provenance={"mdh": "mdh_multi_rpt", "mscc": "phase2_mscc_chain"}[
                    entry["protocol_source"]
                ],
                winning_feature_set=sel["winning_feature_set"],
                winning_weighting=sel["winning_weighting"],
                selected_particle_index=idx,
                cached_before_backfill=bool(sel["cached_on_disk"]),
                predicted_capacity_ah=float(sel["selected_predicted_capacity_ah"]),
                q_eq_bounded_ah=float(sel["selected_q_eq_bounded_ah"]),
                q_eq_raw_ah=sel["selected_q_eq_raw_ah"],
                both_roots_feasible=bool(sel["selected_both_roots_feasible"]),
                q_obs_ah=auth_q_obs,
                q_reload_ah=None if q_rel is None else float(q_rel),
                residual=pool["off_subspace_l2"],
                err=None if error is None else float(error) * 1000.0,
                **{"pass": passed},
            )
        )

    if len({(r["cell_id"], r["rpt"]) for r in rows}) != 90 or len(rows) != 90:
        raise ValueError("incomplete 90-endpoint Layer-2 evaluation")

    overall = metrics(rows)
    by_rpt = {
        str(rpt): metrics([r for r in rows if r["rpt"] == rpt])
        for rpt in (200, 300, 400, 500)
    }
    by_provenance = {
        prov: metrics([r for r in rows if r["provenance"] == prov])
        for prov in ("mdh_multi_rpt", "phase2_mscc_chain")
    }
    c2_baseline = next(
        row for row in c2_summary["table"]
        if row["rank"] == 10 and row["selector"] == "capacity_weighted_medoid"
    )
    lead_a_gate = dict(
        min_passes=53,
        max_mae_mah=float(c2_baseline["overall"]["mae_mah"]),
        max_crashes=0,
        passes_met=overall["passes"] >= 53,
        mae_met=overall["mae_mah"] is not None and overall["mae_mah"] < float(c2_baseline["overall"]["mae_mah"]),
        crashes_met=overall["crashes"] == 0,
        promoted=(
            overall["passes"] >= 53
            and overall["mae_mah"] is not None
            and overall["mae_mah"] < float(c2_baseline["overall"]["mae_mah"])
            and overall["crashes"] == 0
        ),
    )
    summary = dict(
        schema_version=1,
        development_endpoints=90,
        rank=10,
        selector="layer2_qeq_residual_capacity_weighted_medoid",
        zero_validation_leakage=True,
        zero_test_leakage=True,
        cached_reused_count=ablation["cached_selection_count"],
        newly_computed_p2d_count=ablation["missing_backfill_count"],
        overall=overall,
        by_rpt=by_rpt,
        by_provenance=by_provenance,
        c2_baseline_svd10_capmedoid=c2_baseline,
        lead_a_promotion_gate=lead_a_gate,
        ablation_table=ablation["ablation_table"],
        fold_winners=ablation["fold_winners"],
        synthetic_qeq_feasibility=ablation["synthetic_qeq_feasibility"],
        outer_pool_qeq_feasibility=ablation["outer_pool_qeq_feasibility"],
        rows=rows,
        parameter_truth_available=False,
        verdict_emitted=False,
    )
    publish(layer2_root() / "layer2_qeq_dev_4fold_cv_summary.json", summary)
    print(json.dumps(dict(overall=overall, by_rpt=by_rpt, by_provenance=by_provenance, lead_a_gate=lead_a_gate), indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    subs.add_parser("build-configs")
    subs.add_parser("fit-capacity-surrogate").add_argument(
        "--fold", type=int, choices=range(4), required=True
    )
    subs.add_parser("fit-dev24-surrogate")
    subs.add_parser("fit-dev24-layer2-surrogate")
    endpoint = subs.add_parser("eval-endpoint")
    endpoint.add_argument("--index", type=int, choices=range(90), required=True)
    endpoint.add_argument("--rank", type=int, choices=RANKS, required=True)
    subs.add_parser("aggregate")
    subs.add_parser("layer2-ablate")
    l2_one = subs.add_parser("layer2-eval-one")
    l2_one.add_argument("--task-index", type=int, required=True)
    l2_backfill = subs.add_parser("layer2-eval-missing")
    l2_backfill.add_argument("--task-index", type=int, required=True)
    subs.add_parser("layer2-aggregate")
    args = parser.parse_args()
    if args.command == "build-configs":
        build_configs()
    elif args.command == "fit-capacity-surrogate":
        fit_surrogate(args.fold)
    elif args.command == "fit-dev24-surrogate":
        fit_dev24_surrogate()
    elif args.command == "fit-dev24-layer2-surrogate":
        fit_dev24_layer2_surrogate()
    elif args.command == "eval-endpoint":
        eval_endpoint(args.index, args.rank)
    elif args.command == "aggregate":
        aggregate()
    elif args.command == "layer2-ablate":
        layer2_ablate()
    elif args.command in ("layer2-eval-one", "layer2-eval-missing"):
        layer2_eval_one(args.task_index)
    elif args.command == "layer2-aggregate":
        layer2_aggregate()


if __name__ == "__main__":
    main()
