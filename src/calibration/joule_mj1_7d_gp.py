"""GP surrogate and random-walk Metropolis for a fixed 7D summary.

The registered 7D prior is a product of independent log10 triangular marginals.
The forward simulation is expensive, so a Gaussian-process surrogate is fitted
on the successful candidate draws and their fixed summary vectors. The posterior
is evaluated with a random-walk Metropolis sampler in log10 coordinates.

The surrogate is an approximation and the likelihood treats summary dimensions
as independent given the working-error projection; both facts are recorded in
the returned diagnostics and must not be reported as an exact likelihood.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path

from project_paths import resolve_config_path

import numpy as np


_DEFAULT_PRIOR = Path(__file__).resolve().parents[2] / "configs/internal/joule_mj1_7d_prior_margins.json"


def load_prior(path=None) -> list[dict]:
    """Load the registered 7D log10 triangular prior."""
    source = resolve_config_path(path) if path is not None else _DEFAULT_PRIOR
    payload = json.loads(source.read_text(encoding="utf-8"))
    if not isinstance(payload, list) or len(payload) != 7:
        raise ValueError("7D prior must contain seven registered margins")
    for margin in payload:
        if margin.get("prior_type") != "triangular" or margin.get("transform") != "log10":
            raise ValueError("7D prior margins must be log10 triangular")
        bounds = margin.get("bounds")
        if not isinstance(bounds, list) or len(bounds) != 2 or not bounds[0] < margin["center"] < bounds[1]:
            raise ValueError("7D prior margin bounds must bracket its mode")
    return payload


def prior_logpdf(theta, prior: Sequence[Mapping]) -> np.ndarray:
    """Evaluate the product log-density in log10 coordinates."""
    values = np.asarray(theta, dtype=np.float64)
    if values.shape[-1] != len(prior):
        raise ValueError("theta must have seven log10 coordinates")
    total = np.zeros(values.shape[:-1], dtype=np.float64)
    for index, margin in enumerate(prior):
        low, high = (float(item) for item in margin["bounds"])
        mode = float(margin["center"])
        coordinate = values[..., index]
        inside = (coordinate >= low) & (coordinate <= high)
        with np.errstate(divide="ignore", invalid="ignore"):
            left = math.log(2.0 / (high - low)) + np.log((coordinate - low) / (mode - low))
            right = math.log(2.0 / (high - low)) + np.log((high - coordinate) / (high - mode))
        term = np.where(coordinate <= mode, left, right)
        total = total + np.where(inside, term, -np.inf)
    return total


def prior_bounds(prior: Sequence[Mapping]) -> tuple[np.ndarray, np.ndarray]:
    low = np.asarray([float(item["bounds"][0]) for item in prior], dtype=np.float64)
    high = np.asarray([float(item["bounds"][1]) for item in prior], dtype=np.float64)
    return low, high


def fit_gp(
    theta,
    summary,
    *,
    valid=None,
    seed: int = 0,
    restarts: int = 1,
    n_jobs: int = 1,
) -> dict:
    """Fit one GP per valid summary dimension on candidate draws."""
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel

    theta = np.asarray(theta, dtype=np.float64)
    summary = np.asarray(summary, dtype=np.float64)
    if theta.ndim != 2 or theta.shape[1] != 7:
        raise ValueError("theta must have shape (n, 7)")
    if summary.ndim != 2 or summary.shape[0] != theta.shape[0]:
        raise ValueError("summary must have shape (n, d)")
    dimension = int(summary.shape[1])
    if valid is None:
        valid = np.all(np.isfinite(summary), axis=0)
    valid = np.array(valid, dtype=bool, copy=True)
    if valid.shape != (dimension,):
        raise ValueError("valid must match the summary dimension")
    theta_mean = theta.mean(axis=0)
    theta_std = theta.std(axis=0)
    theta_std[theta_std == 0.0] = 1.0
    normalized = (theta - theta_mean) / theta_std

    models: list[dict | None] = []
    def fit_feature(feature):
        if not valid[feature]:
            return None, False
        target = summary[:, feature]
        rows = np.isfinite(target)
        if rows.sum() < 8:
            return None, False
        y_mean = float(target[rows].mean())
        y_std = float(target[rows].std())
        y_std = y_std if y_std > 0.0 else 1.0
        kernel = (
            ConstantKernel(1.0, (1e-3, 1e3))
            * Matern(length_scale=np.ones(7), length_scale_bounds=(1e-2, 1e2), nu=2.5)
            + WhiteKernel(1e-6, (1e-10, 1e-2))
        )
        gp = GaussianProcessRegressor(
            kernel=kernel,
            normalize_y=False,
            alpha=1e-8,
            n_restarts_optimizer=int(restarts),
            random_state=int(seed),
        )
        gp.fit(normalized[rows], (target[rows] - y_mean) / y_std)
        return {"gp": gp, "y_mean": y_mean, "y_std": y_std}, True

    if int(n_jobs) == 1:
        fitted = [fit_feature(feature) for feature in range(dimension)]
    else:
        from joblib import Parallel, delayed
        fitted = Parallel(n_jobs=int(n_jobs))(delayed(fit_feature)(feature) for feature in range(dimension))
    for feature, (model, keep_valid) in enumerate(fitted):
        valid[feature] = bool(keep_valid)
        models.append(model)
    return {
        "theta_mean": theta_mean,
        "theta_std": theta_std,
        "models": models,
        "valid": valid,
        "dimension": dimension,
        "n_train": int(theta.shape[0]),
        "kernel": "constant*matern2.5+white",
    }


def gp_predict(model: Mapping, theta) -> tuple[np.ndarray, np.ndarray]:
    """Return summary mean and standard deviation in the original units."""
    values = np.asarray(theta, dtype=np.float64)
    if values.ndim == 1:
        values = values[None, :]
    if values.shape[1] != 7:
        raise ValueError("theta must have seven coordinates")
    normalized = (values - model["theta_mean"]) / model["theta_std"]
    dimension = len(model["models"])
    mean = np.full((values.shape[0], dimension), np.nan)
    std = np.full((values.shape[0], dimension), np.nan)
    for feature, entry in enumerate(model["models"]):
        if entry is None:
            continue
        mu, sigma = entry["gp"].predict(normalized, return_std=True)
        mean[:, feature] = mu * entry["y_std"] + entry["y_mean"]
        std[:, feature] = sigma * entry["y_std"]
    return mean, std


def make_log_posterior(
    model: Mapping,
    observed,
    *,
    observed_valid,
    prior: Sequence[Mapping],
    noise_std,
):
    """Return a log-posterior callable using diagonal GP + noise variances."""
    observed = np.asarray(observed, dtype=np.float64)
    observed_valid = np.asarray(observed_valid, dtype=bool)
    noise_std = np.asarray(noise_std, dtype=np.float64)
    if observed.ndim != 1 or observed_valid.shape != observed.shape or noise_std.shape != observed.shape:
        raise ValueError("observed, mask and noise must share one summary dimension")
    dimension = int(observed.shape[0])
    minimum = min(7, dimension)
    active = observed_valid & np.isfinite(observed) & model["valid"]
    if active.sum() < minimum:
        raise ValueError("fewer than the minimum identifiable summary dimensions")

    def log_posterior(theta):
        theta = np.asarray(theta, dtype=np.float64)
        prior_value = float(prior_logpdf(theta, prior))
        if not np.isfinite(prior_value):
            return -np.inf
        mean, std = gp_predict(model, theta)
        variance = std[0] ** 2 + noise_std**2
        usable = active & np.isfinite(mean[0]) & (variance > 0.0)
        if usable.sum() < minimum:
            return -np.inf
        residual = observed[usable] - mean[0, usable]
        log_likelihood = -0.5 * np.sum(
            np.log(2.0 * np.pi * variance[usable]) + residual**2 / variance[usable]
        )
        return prior_value + float(log_likelihood)

    return log_posterior


def run_mcmc(
    log_posterior,
    initial,
    *,
    low,
    high,
    steps: int = 5000,
    burn_in: int = 1000,
    thin: int = 5,
    proposal_scale: float = 0.05,
    seed: int = 7,
) -> dict:
    """Random-walk Metropolis in bounded log10 coordinates."""
    low = np.asarray(low, dtype=np.float64)
    high = np.asarray(high, dtype=np.float64)
    current = np.asarray(initial, dtype=np.float64)
    if current.shape != low.shape or high.shape != low.shape:
        raise ValueError("initial, low and high must share the seven-parameter shape")
    if not np.all((current >= low) & (current <= high)):
        raise ValueError("initial point must lie inside the prior support")
    if steps <= burn_in or thin < 1:
        raise ValueError("steps must exceed burn_in and thin must be positive")
    rng = np.random.default_rng(int(seed))
    scale = float(proposal_scale) * (high - low)
    current_logp = float(log_posterior(current))
    if not np.isfinite(current_logp):
        raise ValueError("initial point has non-finite log posterior")
    kept = []
    trace = []
    accepted = 0
    for step in range(int(steps)):
        proposal = current + rng.normal(0.0, scale)
        if np.any(proposal < low) or np.any(proposal > high):
            trace.append(current_logp)
            continue
        proposal_logp = float(log_posterior(proposal))
        if np.log(rng.random()) < proposal_logp - current_logp:
            current = proposal
            current_logp = proposal_logp
            accepted += 1
        trace.append(current_logp)
        if step >= burn_in and (step - burn_in) % thin == 0:
            kept.append(current.copy())
    if not kept:
        raise RuntimeError("MCMC produced no post-burn-in samples")
    return {
        "samples": np.asarray(kept),
        "acceptance_rate": accepted / float(steps),
        "logp_trace": np.asarray(trace),
        "steps": int(steps),
        "burn_in": int(burn_in),
        "thin": int(thin),
        "proposal_scale": float(proposal_scale),
        "seed": int(seed),
        "likelihood_approximation": "diagonal_gp_plus_working_error",
    }


def summarize_samples(samples, prior: Sequence[Mapping]) -> dict:
    """Return posterior means, standard deviations and 10/90 percentiles."""
    samples = np.asarray(samples, dtype=np.float64)
    if samples.ndim != 2 or samples.shape[1] != 7:
        raise ValueError("samples must have shape (n, 7)")
    return {
        "mean": samples.mean(axis=0).tolist(),
        "std": samples.std(axis=0, ddof=1).tolist(),
        "q10": np.percentile(samples, 10, axis=0).tolist(),
        "q90": np.percentile(samples, 90, axis=0).tolist(),
        "parameter_names": [item["name"] for item in prior],
        "sample_count": int(samples.shape[0]),
        "parameter_truth_available": False,
        "scientific_acceptance": False,
    }
