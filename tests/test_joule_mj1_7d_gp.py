"""GP surrogate and bounded Metropolis sampler on the fixed 19D summary."""

import numpy as np
import pytest
from scipy.stats import triang

from calibration import joule_mj1_7d_gp as gp


def test_prior_logpdf_matches_scipy_triangular_marginals():
    prior = gp.load_prior()
    rng = np.random.default_rng(3)
    for margin in prior:
        low, high = margin["bounds"]
        mode = margin["center"]
        samples = rng.uniform(low, high, size=64)
        expected = triang.pdf(
            samples, c=(mode - low) / (high - low), loc=low, scale=high - low
        )
        actual = np.exp(gp.prior_logpdf(samples[:, None], [margin]))
        assert actual == pytest.approx(expected, rel=1e-10, abs=1e-12)


def test_prior_logpdf_is_negative_infinity_outside_support():
    prior = gp.load_prior()
    low, high = gp.prior_bounds(prior)
    outside = (low + high) / 2.0
    outside[0] = high[0] + 1.0
    assert np.isneginf(gp.prior_logpdf(outside, prior))


def _toy_data(n=40, seed=11):
    prior = gp.load_prior()
    low, high = gp.prior_bounds(prior)
    rng = np.random.default_rng(seed)
    theta = rng.uniform(low, high, size=(n, 7))
    weights = rng.normal(size=(19, 7))
    summary = theta @ weights.T + 0.01 * rng.normal(size=(n, 19))
    return theta, summary, weights, prior, low, high


def test_gp_surrogate_interpolates_the_training_summaries():
    theta, summary, _, _, _, _ = _toy_data()
    model = gp.fit_gp(theta, summary, restarts=0, seed=5)
    mean, std = gp.gp_predict(model, theta)
    assert np.isfinite(mean).all() and np.isfinite(std).all()
    error = np.abs(mean - summary)
    assert np.median(error) < 0.05 * np.std(summary, axis=0).mean() + 0.02


def test_gp_posterior_prefers_the_generating_parameter():
    theta, summary, _, prior, low, high = _toy_data()
    model = gp.fit_gp(theta, summary, restarts=0, seed=5)
    truth = (low + high) / 2.0
    truth[0] = low[0] + 0.4 * (high[0] - low[0])
    observed = gp.gp_predict(model, truth[None, :])[0][0]
    noise = np.full(19, 0.01)
    logp = gp.make_log_posterior(
        model, observed, observed_valid=np.ones(19, dtype=bool), prior=prior, noise_std=noise
    )
    assert np.isfinite(logp(truth))
    far = truth.copy()
    far[0] = high[0] - 1e-6
    assert logp(truth) >= logp(far)


def test_mcmc_stays_inside_support_and_returns_diagnostics():
    prior = gp.load_prior()
    low, high = gp.prior_bounds(prior)

    def prior_only(theta):
        return float(gp.prior_logpdf(theta, prior))

    initial = (low + high) / 2.0
    result = gp.run_mcmc(
        prior_only, initial, low=low, high=high,
        steps=2000, burn_in=500, thin=5, proposal_scale=0.05, seed=9,
    )
    samples = result["samples"]
    assert samples.shape[1] == 7
    assert np.all(samples >= low) and np.all(samples <= high)
    assert 0.0 < result["acceptance_rate"] <= 1.0
    assert result["likelihood_approximation"] == "diagonal_gp_plus_working_error"
    summary = gp.summarize_samples(samples, prior)
    assert summary["parameter_truth_available"] is False
    assert summary["sample_count"] == len(samples)


def test_gp_supports_a_ten_dimension_summary():
    theta, summary, _, _, _, _ = _toy_data()
    subset = summary[:, :10]
    model = gp.fit_gp(theta, subset, restarts=0, seed=5)
    mean, std = gp.gp_predict(model, theta)
    assert mean.shape == (len(theta), 10)
    assert std.shape == (len(theta), 10)
    assert model["dimension"] == 10
