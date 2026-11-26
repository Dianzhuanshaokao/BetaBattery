"""Whole-cell cross-validation of Model N8 on the registered development cohort."""

from __future__ import annotations

import argparse
from collections import defaultdict
from copy import deepcopy
import json
from pathlib import Path
import tempfile

import numpy as np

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


def capacity_features(theta, fraction):
    """Candidate coordinates, accessible liquid fraction and electrode capacity terms."""
    theta = np.asarray(theta, dtype=np.float64)
    return np.column_stack(
        (
            theta,
            np.full(len(theta), fraction),
            theta[:, 7] * theta[:, 9],
            theta[:, 8] * (1 - theta[:, 10]),
        )
    )


def synthetic_training_rows(config, fold):
    expected = set(fold["train"] + fold["stopping"])
    entries = config["cell_endpoints"]
    if (
        expected != DEV - set(fold["outer"])
        or len(expected) != 18
        or {e["cell_id"] for e in entries} != expected
    ):
        raise ValueError("surrogate training roster differs from the outer training cells")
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


def fit_surrogate(k):
    import joblib
    import os
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    directory = root() / "surrogates"
    directory.mkdir(parents=True, exist_ok=True)
    fold = read(root() / "manifest.json")["folds"][k]
    config = read(root() / "configs" / f"fold_{k}_svd10.json")
    x, y, groups = synthetic_training_rows(config, fold)
    estimator = make_pipeline(
        StandardScaler(),
        HistGradientBoostingRegressor(max_iter=250, early_stopping=False, random_state=0),
    )
    errors = np.empty(len(y))
    splits = []
    for tr, ev in GroupKFold(3).split(x, y, groups):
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
    with tempfile.NamedTemporaryFile(dir=directory) as tmp:
        joblib.dump(estimator, tmp)
        tmp.flush()
        os.link(tmp.name, directory / f"fold_{k}.joblib")
    publish(
        directory / f"fold_{k}.json",
        dict(
            train_cells=np.unique(groups).tolist(),
            n=len(y),
            synthetic_cv_mae_mah=float(errors.mean()),
            splits=splits,
        ),
    )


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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    subs.add_parser("build-configs")
    subs.add_parser("fit-capacity-surrogate").add_argument(
        "--fold", type=int, choices=range(4), required=True
    )
    endpoint = subs.add_parser("eval-endpoint")
    endpoint.add_argument("--index", type=int, choices=range(90), required=True)
    endpoint.add_argument("--rank", type=int, choices=RANKS, required=True)
    subs.add_parser("aggregate")
    args = parser.parse_args()
    if args.command == "build-configs":
        build_configs()
    elif args.command == "fit-capacity-surrogate":
        fit_surrogate(args.fold)
    elif args.command == "eval-endpoint":
        eval_endpoint(args.index, args.rank)
    else:
        aggregate()


if __name__ == "__main__":
    main()
