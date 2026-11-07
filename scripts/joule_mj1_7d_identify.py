"""Fit the GP surrogate and run bounded MCMC for one 19D observed summary.

The observed summary must be produced from the source-side 488D difference of
the same registered RPT layout (target RPT minus its registered reference RPT),
with missing channels masked. This CLI never fits the summary operator or GP
hyperparameters on real curves; the surrogate is trained only on the frozen
simulation candidates named by the dataset policy.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil

from project_paths import data_root as _data_root, resolve_config_path, results_root as _results_root
import tempfile

import numpy as np

from calibration.joule_mj1_7d_gp import (
    fit_gp,
    gp_predict,
    load_prior,
    make_log_posterior,
    prior_bounds,
    prior_logpdf,
    run_mcmc,
    summarize_samples,
)
from calibration.joule_mj1_7d_summary import (
    FEATURE_NAMES,
    SINGLE_RPT_CYCLES,
    SUMMARY_DIMENSION,
    single_rpt_feature_names,
    single_rpt_indices,
    single_rpt_operator_sha256,
    summarize,
    summarize_single_rpt,
    summary_covariance,
    summary_operator_sha256,
)
from calibration.joule_mj1_7d_training import build_working_error_model


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path: Path, payload) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _load_dataset(directory: Path) -> dict:
    required = (
        "candidate_ids.npy",
        "theta_log10.npy",
        "predicted_difference_488.npy",
        "train_candidate_ids.npy",
        "validation_candidate_ids.npy",
    )
    missing = [name for name in required if not (directory / name).is_file()]
    if missing:
        raise FileNotFoundError(f"frozen dataset is missing: {', '.join(missing)}")
    return {
        "candidate_ids": np.load(directory / "candidate_ids.npy"),
        "theta": np.load(directory / "theta_log10.npy"),
        "difference": np.load(directory / "predicted_difference_488.npy"),
        "train_ids": np.load(directory / "train_candidate_ids.npy"),
        "validation_ids": np.load(directory / "validation_candidate_ids.npy"),
    }


def _gp_validation(model, theta, summary, rows, feature_names) -> dict:
    mean, _ = gp_predict(model, theta[rows])
    truth = summary[rows]
    finite = np.isfinite(truth) & np.isfinite(mean)
    per_feature = {}
    ratios = []
    for dimension, name in enumerate(feature_names):
        usable = finite[:, dimension]
        if usable.sum() < 2:
            per_feature[name] = None
            continue
        rmse = float(np.sqrt(np.mean((mean[usable, dimension] - truth[usable, dimension]) ** 2)))
        baseline = float(np.sqrt(np.mean((truth[usable, dimension].mean() - truth[usable, dimension]) ** 2)))
        ratio = rmse / baseline if baseline > 0.0 else None
        per_feature[name] = {"rmse": rmse, "baseline_rmse": baseline, "ratio": ratio}
        if ratio is not None:
            ratios.append(ratio)
    return {
        "validation_candidates": int(len(rows)),
        "mean_rmse_over_baseline": float(np.mean(ratios)) if ratios else None,
        "per_feature": per_feature,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument(
        "--frozen-dataset", type=Path,
        default=_results_root() / "joule_mj1_7d_frozen_dataset/40543_40614_splitA",
    )
    parser.add_argument("--data-root", type=Path, default=_data_root())
    parser.add_argument("--results-root", type=Path, default=_results_root())
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--observed-summary", type=Path)
    source.add_argument("--observations", type=Path)
    parser.add_argument("--observed-mask", type=Path)
    parser.add_argument("--rpt-cycle", type=int, choices=SINGLE_RPT_CYCLES)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args(argv)
    if args.observed_summary is None and args.observations is None:
        args.observations = (
            args.data_root / "LG_MJ1/observations/cell_1_ageing_observations.json"
        )

    contract = json.loads(resolve_config_path(args.config).read_text(encoding="utf-8"))
    if args.rpt_cycle is None:
        feature_names = FEATURE_NAMES
        dimension = SUMMARY_DIMENSION
        selected_sha = summary_operator_sha256()
        selected_indices = None
    else:
        feature_names = single_rpt_feature_names(args.rpt_cycle)
        dimension = len(feature_names)
        selected_sha = single_rpt_operator_sha256(args.rpt_cycle)
        selected_indices = list(single_rpt_indices(args.rpt_cycle))
    if not args.execute:
        print(json.dumps({
            "event": "identification_plan",
            "method": contract.get("method"),
            "execution_approved": contract.get("execution_approved") is True,
            "summary_dimension": dimension,
            "rpt_cycle": args.rpt_cycle,
        }))
        return 0
    if contract.get("execution_approved") is not True:
        print("ERROR: identification execution_approved is false", flush=True)
        return 2
    authorization = contract.get("authorization")
    if not isinstance(authorization, str) or not authorization.strip():
        print("ERROR: identification requires a named authorization", flush=True)
        return 2
    if args.rpt_cycle is None and selected_sha != contract["summary"]["operator_sha256"]:
        print("ERROR: summary operator differs from the registered contract", flush=True)
        return 2
    output = args.output_dir
    if output.exists():
        print(f"ERROR: refusing to overwrite {output}", flush=True)
        return 2

    observations_sha256 = None
    if args.observations is not None:
        from calibration.joule_mj1_7d_observation import build_source_difference_488

        observations_sha256 = _sha256(args.observations)
        built = build_source_difference_488(json.loads(args.observations.read_text(encoding="utf-8")))
        if args.rpt_cycle is None:
            observed, observed_mask = summarize(built["difference_488"], built["mask_488"])
        else:
            observed, observed_mask = summarize_single_rpt(
                built["difference_488"], built["mask_488"], rpt_cycle=args.rpt_cycle
            )
    else:
        observed = np.load(args.observed_summary, allow_pickle=False).astype(np.float64)
        if args.observed_mask is None:
            observed_mask = np.isfinite(observed)
        else:
            observed_mask = np.load(args.observed_mask, allow_pickle=False).astype(bool)
    if observed.shape != (dimension,):
        print(f"ERROR: observed summary must have shape ({dimension},)", flush=True)
        return 2
    if observed_mask.shape != (dimension,):
        print(f"ERROR: observed mask must have shape ({dimension},)", flush=True)
        return 2
    observed_mask = observed_mask & np.isfinite(observed)

    dataset = _load_dataset(args.frozen_dataset)
    index = {int(candidate): row for row, candidate in enumerate(dataset["candidate_ids"])}
    train_rows = np.asarray([index[int(candidate)] for candidate in dataset["train_ids"]], dtype=np.int64)
    validation_rows = np.asarray(
        [index[int(candidate)] for candidate in dataset["validation_ids"]], dtype=np.int64
    )
    summary = np.asarray([summarize(row)[0] for row in dataset["difference"]])
    if selected_indices is not None:
        summary = summary[:, selected_indices]
    if not np.all(np.isfinite(summary[train_rows])):
        print("ERROR: training summaries contain non-finite features", flush=True)
        return 2

    gp_settings = contract["gp"]
    model = fit_gp(
        dataset["theta"][train_rows],
        summary[train_rows],
        restarts=int(gp_settings["restarts"]),
        seed=int(gp_settings["seed"]),
    )
    training_contract = json.loads(resolve_config_path(contract["data"]["training_config"]).read_text(encoding="utf-8"))
    working_error = build_working_error_model("base", config=training_contract)
    noise_std = np.sqrt(np.diag(summary_covariance(working_error.cholesky)))
    if selected_indices is not None:
        noise_std = noise_std[selected_indices]

    prior = load_prior(contract["prior_config"])
    log_posterior = make_log_posterior(
        model, observed, observed_valid=observed_mask, prior=prior, noise_std=noise_std
    )
    low, high = prior_bounds(prior)
    initial = np.asarray([float(margin["center"]) for margin in prior])
    mcmc = contract["mcmc"]
    result = run_mcmc(
        log_posterior,
        initial,
        low=low,
        high=high,
        steps=int(mcmc["steps"]),
        burn_in=int(mcmc["burn_in"]),
        thin=int(mcmc["thin"]),
        proposal_scale=float(mcmc["proposal_scale"]),
        seed=int(mcmc["seed"]),
    )

    output.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=f".{output.name}.staging_", dir=output.parent))
    try:
        np.save(stage / "posterior_samples_log10.npy", result["samples"])
        _write_json(stage / "summary.json", {
            "purpose": "joule_mj1_7d_gp_identification",
            "method": "gp_mcmc",
            "authorization": authorization,
            "posterior": summarize_samples(result["samples"], prior),
            "acceptance_rate": result["acceptance_rate"],
            "likelihood_approximation": result["likelihood_approximation"],
            "summary_operator_sha256": selected_sha,
            "summary_dimension": dimension,
            "summary_features": list(feature_names),
            "rpt_cycle": args.rpt_cycle,
            "observed_summary": observed.tolist(),
            "observed_mask": observed_mask.tolist(),
            "noise_std": noise_std.tolist(),
            "gp_validation": _gp_validation(
                model, dataset["theta"], summary, validation_rows, feature_names
            ),
            "source_matched": False,
            "parameter_truth_available": False,
            "verdict_emitted": False,
            "scientific_acceptance": False,
            "posterior_execution_authorized": True,
        })
        _write_json(stage / "provenance.json", {
            "config_sha256": _sha256(args.config),
            "frozen_dataset": str(args.frozen_dataset),
            "frozen_dataset_files_sha256": {
                name: _sha256(args.frozen_dataset / name)
                for name in (
                    "candidate_ids.npy",
                    "theta_log10.npy",
                    "predicted_difference_488.npy",
                    "train_candidate_ids.npy",
                    "validation_candidate_ids.npy",
                )
            },
            "observed_summary_sha256": (
                observations_sha256 if observations_sha256 is not None
                else _sha256(args.observed_summary)
            ),
            "observations_sha256": observations_sha256,
            "summary_features": list(feature_names),
        })
        output.parent.mkdir(parents=True, exist_ok=True)
        stage.rename(output)
    except BaseException:
        if stage.exists():
            shutil.rmtree(stage)
        raise
    print(json.dumps({"event": "identification_complete", "output": str(output)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
