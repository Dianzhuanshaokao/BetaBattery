"""Identify 7D parameters from adjacent-RPT interval features."""

from __future__ import annotations

import argparse
import json
import shutil
import tempfile
from pathlib import Path

import numpy as np

from calibration.joule_mj1_7d_gp import fit_gp, gp_predict, load_prior, prior_bounds, prior_logpdf, summarize_samples
from calibration.joule_mj1_7d_interval import (
    FEATURE_NAMES,
    INTERVALS,
    candidate_training_set,
    load_11d_cache,
    load_real_11d_map,
    real_target_features,
)


def _write_json(path: Path, payload) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _multi_interval_log_posterior(models, targets, noise_std, prior):
    targets = np.asarray(targets, dtype=np.float64)
    noise_std = np.asarray(noise_std, dtype=np.float64)
    if noise_std.ndim == 1:
        noise_std = np.tile(noise_std, (targets.shape[0], 1))
    if len(models) != len(targets) or noise_std.shape != targets.shape:
        raise ValueError("one GP model and noise vector are required for each target interval")

    def log_posterior(theta):
        theta = np.asarray(theta, dtype=np.float64)
        prior_value = float(prior_logpdf(theta, prior))
        if not np.isfinite(prior_value):
            return -np.inf
        total = prior_value
        for model, observed, noise in zip(models, targets, noise_std, strict=True):
            mean, std = gp_predict(model, theta)
            variance = np.maximum(std[0] ** 2 + noise**2, 1e-12)
            usable = np.isfinite(observed) & np.isfinite(mean[0]) & (variance > 0.0)
            if usable.sum() < 1:
                return -np.inf
            residual = observed[usable] - mean[0, usable]
            total -= 0.5 * float(np.sum(
                np.log(2.0 * np.pi * variance[usable]) + residual**2 / variance[usable]
            ))
        return total

    return log_posterior


def _mcmc(log_posterior, initial, low, high, *, steps, burn_in, thin, proposal_scale, seed):
    rng = np.random.default_rng(int(seed))
    current = np.asarray(initial, dtype=np.float64)
    scale = float(proposal_scale) * (high - low)
    current_logp = float(log_posterior(current))
    if not np.isfinite(current_logp):
        current = (low + high) / 2.0
        current_logp = float(log_posterior(current))
    if not np.isfinite(current_logp):
        raise RuntimeError("no finite initial point for the interval posterior")
    kept, accepted = [], 0
    for step in range(int(steps)):
        proposal = np.clip(current + rng.normal(0.0, scale), low, high)
        proposal_logp = float(log_posterior(proposal))
        if np.log(rng.random()) < proposal_logp - current_logp:
            current, current_logp = proposal, proposal_logp
            accepted += 1
        if step >= burn_in and (step - burn_in) % thin == 0:
            kept.append(current.copy())
    if not kept:
        raise RuntimeError("MCMC produced no post-burn-in samples")
    return np.asarray(kept), accepted / float(steps)


def _validation(models, samples, targets, feature_stds):
    mean_theta = np.asarray(samples, dtype=np.float64).mean(axis=0)
    errors = []
    for index, (model, observed, std) in enumerate(zip(models, targets, feature_stds, strict=True)):
        predicted, _ = gp_predict(model, mean_theta)
        residual = observed - predicted[0]
        qv_slice = slice(1, 1 + 3 * 5)
        cycle_slice = slice(1 + 3 * 5, 1 + 3 * 5 + 5)
        errors.append({
            "interval": list(INTERVALS[index]),
            "capacity_delta_rmse_ah": float(abs(residual[0])),
            "qv_rmse_v": float(np.sqrt(np.mean(residual[qv_slice] ** 2))),
            "cycle_relative_rmse": float(np.sqrt(np.mean(residual[cycle_slice] ** 2))),
            "all_feature_rmse": float(np.sqrt(np.mean(residual**2))),
        })
    criteria = {
        "posterior_range_max_log10": 1.0,
        "capacity_delta_rmse_ah_max": 0.02,
        "qv_rmse_v_max": 0.03,
        "cycle_relative_rmse_max": 0.01,
    }
    passed = (
        all(item["capacity_delta_rmse_ah"] <= criteria["capacity_delta_rmse_ah_max"] for item in errors)
        and all(item["qv_rmse_v"] <= criteria["qv_rmse_v_max"] for item in errors)
        and all(item["cycle_relative_rmse"] <= criteria["cycle_relative_rmse_max"] for item in errors)
    )
    return {
        "kind": "surrogate_interval_reconstruction",
        "note": "GP reconstruction error on the identified interval features; not a P2D closed-loop error.",
        "intervals": errors,
        "criteria": criteria,
        "surrogate_validation_passed": bool(passed),
        "p2d_closed_loop_validated": False,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cell-id", type=int, default=1)
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--11d-cache", dest="eleven_d_cache", type=Path,
                        default=Path(__file__).resolve().parents[1] / "results/7D/interval_identification/11d_cache.json")
    parser.add_argument("--steps", type=int, default=20000)
    parser.add_argument("--burn-in", type=int, default=5000)
    parser.add_argument("--thin", type=int, default=5)
    parser.add_argument("--proposal-scale", type=float, default=0.03)
    parser.add_argument("--noise-fraction", type=float, default=1.0,
                        help="multiplier on the physical feature-noise scales")
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args(argv)

    output = args.output_dir.resolve()
    if output.exists():
        print(f"ERROR: refusing to overwrite {output}")
        return 2
    eleven_cache = load_11d_cache(args.eleven_d_cache if args.eleven_d_cache.is_file() else None)
    eleven_map = load_real_11d_map(args.project_root)
    theta, features, interval_labels = candidate_training_set(args.project_root, eleven_cache)
    targets, target_intervals = real_target_features(args.project_root, args.cell_id, eleven_map)
    if target_intervals != list(INTERVALS):
        raise ValueError("target intervals differ from the registered adjacent-RPT intervals")

    models, feature_stds = [], []
    for interval in INTERVALS:
        rows = np.asarray([label == interval for label in interval_labels], dtype=bool)
        if rows.sum() < 8:
            raise ValueError(f"interval {interval} has fewer than eight candidate rows")
        train_rows = features[rows]
        models.append(fit_gp(theta[rows], train_rows, seed=args.seed, restarts=0))
        feature_stds.append(np.std(train_rows, axis=0))
    feature_stds = np.asarray(feature_stds)
    physical_noise = np.empty(len(FEATURE_NAMES), dtype=np.float64)
    for index, name in enumerate(FEATURE_NAMES):
        if name == "rpt_capacity_delta":
            physical_noise[index] = 0.01
        elif name.startswith("rpt_qv"):
            physical_noise[index] = 0.03
        elif name.startswith("cycle_capacity_relative"):
            physical_noise[index] = 0.01
        elif name == "interval_cycles":
            physical_noise[index] = 1e9
        elif name.startswith("pulse_"):
            physical_noise[index] = 0.005
        else:
            physical_noise[index] = 0.5
    noise_std = np.maximum(float(args.noise_fraction) * physical_noise, 1e-6)
    prior = load_prior()
    low, high = prior_bounds(prior)
    # The P2D forward has only been exercised on the successful candidate draws.
    # Report that support but do not use a hard box: a hard box makes the
    # posterior pile up on its boundary instead of representing the data.
    support_low = theta.min(axis=0)
    support_high = theta.max(axis=0)
    initial = np.asarray([float(item["center"]) for item in prior])
    log_posterior = _multi_interval_log_posterior(models, targets, noise_std, prior)
    samples, acceptance = _mcmc(
        log_posterior, initial, low, high,
        steps=args.steps, burn_in=args.burn_in, thin=args.thin,
        proposal_scale=args.proposal_scale, seed=args.seed,
    )
    posterior = summarize_samples(samples, prior)
    q05, q95 = np.percentile(samples, [5, 95], axis=0)
    width = q95 - q05
    posterior.update({
        "q05": q05.tolist(),
        "q95": q95.tolist(),
        "q95_minus_q05_log10": width.tolist(),
        "range_within_one_decade": bool(np.all(width <= 1.0)),
        "acceptance_rate": float(acceptance),
        "cell_id": int(args.cell_id),
        "input": {
            "intervals": [list(item) for item in INTERVALS],
            "feature_names": list(FEATURE_NAMES),
            "feature_count": len(FEATURE_NAMES),
            "training_rows": int(theta.shape[0]),
            "candidate_count": int(np.unique(theta, axis=0).shape[0]),
            "11d_parameters_included": bool(eleven_cache),
            "simulated_support_low": support_low.tolist(),
            "simulated_support_high": support_high.tolist(),
            "between_rpt_full_qv_available": False,
            "between_rpt_capacity_history_used": True,
        },
        "validation": _validation(models, samples, targets, feature_stds),
        "acceptance": {
            "posterior_range_within_one_decade": bool(np.all(width <= 1.0)),
            "surrogate_validation_passed": False,  # filled below
            "p2d_closed_loop_validated": False,
        },
        "parameter_truth_available": False,
        "verdict_emitted": False,
        "scientific_acceptance": False,
    })
    inside_support = np.all((samples >= support_low) & (samples <= support_high), axis=1)
    posterior["simulated_support_sample_fraction"] = float(inside_support.mean())
    posterior["acceptance"]["surrogate_validation_passed"] = posterior["validation"]["surrogate_validation_passed"]

    output.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=f".{output.name}.staging_", dir=output.parent))
    try:
        np.save(stage / "posterior_samples_log10.npy", samples)
        _write_json(stage / "summary.json", posterior)
        _write_json(stage / "provenance.json", {
            "project_root": str(args.project_root),
            "cell_id": int(args.cell_id),
            "training_intervals": [list(item) for item in interval_labels],
            "target_intervals": [list(item) for item in target_intervals],
            "gp_kernel": models[0]["kernel"],
            "training_rows": int(theta.shape[0]),
            "feature_names": list(FEATURE_NAMES),
        })
        (stage / "README.md").write_text(
            "# 7D adjacent-RPT interval identification\n\n"
            "Inputs: adjacent RPT Q-V curves (0.1C full discharge), their voltage difference on a normalized-capacity grid, "
            "per-cycle discharge capacity between the RPTs, and RPT capacities. The released Joule package has no full Q-V "
            "curve for every cycling discharge, so that channel is marked unavailable rather than reconstructed. Adjacent "
            "11D posterior means are included from the candidate cache built by "
            "`scripts/joule_mj1_7d_interval_11d_cache.py`.\n\n"
            "Output: 7D log10 posterior from a GP surrogate and bounded Metropolis. Parameter truth is unavailable. "
            "Validation here is surrogate interval reconstruction, not P2D closed-loop acceptance.\n",
            encoding="utf-8",
        )
        stage.rename(output)
    except BaseException:
        shutil.rmtree(stage, ignore_errors=True)
        raise
    print(json.dumps({
        "status": "completed",
        "output": str(output),
        "sample_count": int(samples.shape[0]),
        "range_within_one_decade": posterior["range_within_one_decade"],
        "surrogate_validation_passed": posterior["acceptance"]["surrogate_validation_passed"],
    }))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
