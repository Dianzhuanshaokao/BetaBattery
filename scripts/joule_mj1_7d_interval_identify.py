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
    CYCLE_POINTS,
    FEATURE_NAMES,
    INTERVALS,
    QV_POINTS,
    candidate_training_set,
    load_11d_cache,
    load_candidate_theta,
    load_real_11d_map,
    load_real_11d_std_map,
    real_target_features,
)


def _write_json(path: Path, payload) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _multi_interval_log_posterior(models, targets, noise_matrix, prior):
    targets = np.asarray(targets, dtype=np.float64)
    noise_matrix = np.asarray(noise_matrix, dtype=np.float64)
    if noise_matrix.ndim == 1:
        noise_matrix = np.tile(noise_matrix, (targets.shape[0], 1))
    if len(models) != len(targets) or noise_matrix.shape != targets.shape:
        raise ValueError("one GP model and noise vector are required for each target interval")

    def log_posterior(theta):
        theta = np.asarray(theta, dtype=np.float64)
        prior_value = float(prior_logpdf(theta, prior))
        if not np.isfinite(prior_value):
            return -np.inf
        total = prior_value
        for model, observed, noise in zip(models, targets, noise_matrix, strict=True):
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
        qv_slice = slice(3, 3 + 3 * QV_POINTS)
        cycle_slice = slice(3 + 3 * QV_POINTS, 3 + 3 * QV_POINTS + CYCLE_POINTS)
        errors.append({
            "interval": list(INTERVALS[index]),
            "capacity_delta_rmse_ah": float(abs(residual[2])),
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
    parser.add_argument("--gp-jobs", type=int, default=1)
    parser.add_argument("--anchor-candidate", type=int, default=None,
                        help="run a local trust-region posterior around a P2D-validated candidate")
    parser.add_argument("--anchor-width", type=float, default=0.4,
                        help="half-width in log10 around the anchor")
    parser.add_argument("--lam-prior-width", type=float, default=None,
                        help="optional order-of-magnitude prior half-width for LAM/k_cr")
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
        models.append(fit_gp(theta[rows], train_rows, seed=args.seed, restarts=0, n_jobs=args.gp_jobs))
        feature_stds.append(np.std(train_rows, axis=0))
    feature_stds = np.asarray(feature_stds)
    physical_noise = np.empty(len(FEATURE_NAMES), dtype=np.float64)
    for index, name in enumerate(FEATURE_NAMES):
        if name.startswith("rpt_capacity_"):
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
    # Use the actual 11D posterior spread for the adjacent-11D features instead
    # of a blanket 0.5 log10/linear scale.  The three interval rows can carry
    # different 11D noise because the start/end RPTs differ.
    noise_matrix = np.tile(noise_std, (len(INTERVALS), 1))
    std_map = load_real_11d_std_map(args.project_root)
    start_index = FEATURE_NAMES.index("rpt_11d_start_00")
    end_index = FEATURE_NAMES.index("rpt_11d_end_00")
    delta_index = FEATURE_NAMES.index("rpt_11d_delta_00")
    for row, (start, end) in enumerate(INTERVALS):
        std_start = std_map[(args.cell_id, start)]
        std_end = std_map[(args.cell_id, end)]
        noise_matrix[row, start_index:start_index + 11] = np.maximum(std_start, 1e-6)
        noise_matrix[row, end_index:end_index + 11] = np.maximum(std_end, 1e-6)
        noise_matrix[row, delta_index:delta_index + 11] = np.maximum(
            np.sqrt(std_start**2 + std_end**2), 1e-6,
        )
    prior = load_prior()
    prior_scenario = "registered"
    if args.lam_prior_width is not None:
        width = float(args.lam_prior_width)
        if width <= 0.0:
            raise ValueError("LAM prior width must be positive")
        for margin in prior:
            if margin["name"] in {
                "dead_lithium_decay_constant",
                "positive_lam_rate", "negative_lam_rate", "negative_cracking_rate_factor",
            }:
                mode = float(margin["center"])
                margin["bounds"] = [mode - width, mode + width]
        prior_scenario = f"lam_kcr_mode_plus_minus_{width:g}_decade"
    low, high = prior_bounds(prior)
    # The P2D forward has only been exercised on the successful candidate draws.
    # Report that support but do not use it as a hard box for the global run: a
    # hard box makes the posterior pile up on its boundary.
    support_low = theta.min(axis=0)
    support_high = theta.max(axis=0)
    anchor = None
    sampling_low, sampling_high = low.copy(), high.copy()
    if args.anchor_candidate is not None:
        anchor = load_candidate_theta(args.project_root, args.anchor_candidate)
        if np.any(anchor < low) or np.any(anchor > high):
            raise ValueError("anchor lies outside the registered prior support")
        width = float(args.anchor_width)
        if width <= 0.0:
            raise ValueError("anchor width must be positive")
        sampling_low = np.maximum.reduce([low, anchor - width, support_low])
        sampling_high = np.minimum.reduce([high, anchor + width, support_high])
        if np.any(sampling_low >= sampling_high):
            raise ValueError("anchor trust region is empty")
        initial = anchor
        posterior_kind = "local_trust_region_around_validated_p2d_anchor"
    else:
        initial = np.asarray([float(item["center"]) for item in prior])
        posterior_kind = "global_registered_prior"
    log_posterior = _multi_interval_log_posterior(models, targets, noise_matrix, prior)
    samples, acceptance = _mcmc(
        log_posterior, initial, sampling_low, sampling_high,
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
        "posterior_kind": posterior_kind,
        "prior_scenario": prior_scenario,
        "anchor_candidate_id": args.anchor_candidate,
        "anchor_theta_log10": None if anchor is None else anchor.tolist(),
        "anchor_half_width_log10": None if anchor is None else float(args.anchor_width),
        "local_trust_region_low": sampling_low.tolist(),
        "local_trust_region_high": sampling_high.tolist(),
        "global_identification": bool(anchor is None),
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
        mode_note = (
            "This run is a local trust-region posterior around completed candidate "
            f"{args.anchor_candidate}: the sampling box is the registered prior intersected "
            f"with the simulated support and +/-{args.anchor_width:g} log10 around the anchor. "
            "It is not a global prior-only 7D identification.\n\n"
            if anchor is not None else
            "This run samples the global registered prior without a trust region.\n\n"
        )
        (stage / "README.md").write_text(
            "# 7D adjacent-RPT interval identification\n\n"
            "Inputs: adjacent RPT Q-V curves (0.1C full discharge), their voltage difference on a normalized-capacity grid, "
            "per-cycle discharge capacity between the RPTs, and RPT capacities. The released Joule package has no full Q-V "
            "curve for every cycling discharge, so that channel is marked unavailable rather than reconstructed. Adjacent "
            "11D posterior means are included from the candidate cache built by "
            "`scripts/joule_mj1_7d_interval_11d_cache.py`.\n\n"
            + mode_note +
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
