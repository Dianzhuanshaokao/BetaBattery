from dataclasses import replace

import numpy as np
import pytest
import torch
from scipy.stats import triang

import calibration.joule_mj1_7d_prior as prior_module
from calibration.joule_mj1_7d_prior import JouleMj1SevenDPrior
from degradation.li2025_7d_parameters import load_li2025_7d_prior


def _prior(seed=17):
    generator = torch.Generator(device="cpu").manual_seed(seed)
    return JouleMj1SevenDPrior(generator=generator)


def test_prior_uses_registered_order_and_exact_log10_triangle_values():
    specs = load_li2025_7d_prior()
    prior = _prior()

    assert prior.batch_shape == torch.Size()
    assert prior.event_shape == torch.Size([7])
    assert tuple(spec.name for spec in prior.specs) == tuple(spec.name for spec in specs)
    assert tuple(spec.name for spec in prior.specs) == (
        "sei_lithium_diffusivity",
        "inner_outer_sei_partial_molar_volume",
        "dead_lithium_decay_constant",
        "plating_rate_constant",
        "positive_lam_rate",
        "negative_lam_rate",
        "negative_cracking_rate_factor",
    )
    for actual, expected in zip(prior.specs, specs, strict=True):
        assert (actual.lower, actual.mode, actual.upper) == (
            expected.lower,
            expected.mode,
            expected.upper,
        )


def test_sample_shapes_are_vectorized_float64_and_stay_in_registered_support():
    prior = _prior()

    single = prior.sample()
    batch = _prior(seed=2).sample((2, 3))

    assert single.shape == (7,)
    assert batch.shape == (2, 3, 7)
    assert single.dtype == torch.float64
    assert batch.dtype == torch.float64
    assert single.device.type == "cpu"
    assert torch.all(prior.support.check(single))
    assert torch.all(prior.support.check(batch))


def test_sample_matches_registered_ordered_inverse_cdf_for_explicit_uniforms():
    specs = load_li2025_7d_prior()
    seed = 123
    prior = JouleMj1SevenDPrior(
        generator=torch.Generator(device="cpu").manual_seed(seed)
    )
    actual = prior.sample((2, 3))
    uniforms = torch.rand(
        (2, 3, 7),
        dtype=torch.float64,
        generator=torch.Generator(device="cpu").manual_seed(seed),
    )
    expected = torch.stack(
        [
            torch.as_tensor(
                triang.ppf(
                    uniforms[..., index].numpy(),
                    c=(spec.mode - spec.lower) / (spec.upper - spec.lower),
                    loc=spec.lower,
                    scale=spec.upper - spec.lower,
                ),
                dtype=torch.float64,
            )
            for index, spec in enumerate(specs)
        ],
        dim=-1,
    )

    assert torch.allclose(actual, expected, rtol=1e-13, atol=1e-13)


def test_sampling_requires_an_explicit_generator_and_never_changes_global_rng():
    with pytest.raises(TypeError):
        JouleMj1SevenDPrior()

    before = torch.random.get_rng_state().clone()
    first = _prior(seed=99).sample((2, 3))
    second = _prior(seed=99).sample((2, 3))

    assert torch.equal(first, second)
    assert torch.equal(before, torch.random.get_rng_state())


def test_log_prob_matches_scipy_triangular_density_in_log10_coordinates():
    specs = load_li2025_7d_prior()
    prior = _prior()
    values = np.asarray(
        [
            spec.lower + 0.31 * (spec.upper - spec.lower)
            if spec.mode == spec.lower or spec.mode == spec.upper
            else spec.lower + 0.37 * (spec.mode - spec.lower)
            for spec in specs
        ],
        dtype=np.float64,
    )
    values[4] = specs[4].mode
    values[5] = specs[5].mode
    actual = prior.log_prob(torch.as_tensor(values))
    expected = sum(
        triang.logpdf(
            value,
            c=(spec.mode - spec.lower) / (spec.upper - spec.lower),
            loc=spec.lower,
            scale=spec.upper - spec.lower,
        )
        for value, spec in zip(values, specs, strict=True)
    )

    assert actual.shape == torch.Size()
    assert actual.dtype == torch.float64
    assert actual.item() == pytest.approx(expected, rel=1e-12, abs=1e-12)
    assert torch.isfinite(prior.log_prob(torch.tensor([spec.mode for spec in specs])))


def test_log_prob_is_joint_normalized_density_without_a_physical_unit_jacobian():
    specs = load_li2025_7d_prior()
    prior = _prior()
    coordinates = torch.tensor([spec.mode for spec in specs], dtype=torch.float64)
    expected = sum(
        triang.logpdf(
            spec.mode,
            c=(spec.mode - spec.lower) / (spec.upper - spec.lower),
            loc=spec.lower,
            scale=spec.upper - spec.lower,
        )
        for spec in specs
    )
    physical_log_jacobian = sum(
        np.log(np.log(10.0)) + spec.mode * np.log(10.0) for spec in specs
    )

    assert prior.log_prob(coordinates).item() == pytest.approx(expected)
    # The registered density is with respect to the seven log10 coordinates.
    assert not np.isclose(prior.log_prob(coordinates).item(), expected - physical_log_jacobian)


def test_mean_variance_and_support_match_independent_triangular_marginals():
    specs = load_li2025_7d_prior()
    prior = _prior()
    expected_mean = torch.tensor(
        [(spec.lower + spec.mode + spec.upper) / 3.0 for spec in specs],
        dtype=torch.float64,
    )
    expected_variance = torch.tensor(
        [
            triang.var(
                c=(spec.mode - spec.lower) / (spec.upper - spec.lower),
                loc=spec.lower,
                scale=spec.upper - spec.lower,
            )
            for spec in specs
        ],
        dtype=torch.float64,
    )

    assert torch.equal(prior.mean, expected_mean)
    assert torch.allclose(prior.variance, expected_variance, rtol=1e-14, atol=1e-14)
    assert not torch.equal(prior.mean, torch.tensor([spec.mode for spec in specs]))
    assert torch.all(prior.support.check(expected_mean))
    assert not torch.all(prior.support.check(expected_mean + torch.tensor([1.0] * 7)))


def test_inverse_cdf_and_log_prob_support_boundary_modes(monkeypatch):
    specs = load_li2025_7d_prior()
    endpoint_specs = (
        replace(specs[0], mode=specs[0].lower),
        replace(specs[1], mode=specs[1].upper),
        *specs[2:],
    )
    monkeypatch.setattr(prior_module, "load_li2025_7d_prior", lambda: endpoint_specs)
    prior = JouleMj1SevenDPrior(generator=torch.Generator().manual_seed(7))
    coordinates = torch.tensor(
        [spec.mode for spec in endpoint_specs], dtype=torch.float64
    )
    expected = sum(
        triang.logpdf(
            spec.mode,
            c=(spec.mode - spec.lower) / (spec.upper - spec.lower),
            loc=spec.lower,
            scale=spec.upper - spec.lower,
        )
        for spec in endpoint_specs
    )

    assert torch.isfinite(prior.log_prob(coordinates))
    assert prior.log_prob(coordinates).item() == pytest.approx(expected)
    assert torch.all(prior.support.check(prior.sample((2,))))


@pytest.mark.parametrize("bad_value", [float("nan"), float("inf"), -float("inf")])
def test_log_prob_returns_negative_infinity_for_nonfinite_or_out_of_support_values(bad_value):
    specs = load_li2025_7d_prior()
    prior = _prior()
    coordinates = torch.tensor([spec.mode for spec in specs], dtype=torch.float64)
    outside_low = coordinates.clone()
    outside_low[0] = specs[0].lower - 1e-6
    outside_high = coordinates.clone()
    outside_high[1] = specs[1].upper + 1e-6
    nonfinite = coordinates.clone()
    nonfinite[2] = bad_value

    assert prior.log_prob(outside_low).item() == -float("inf")
    assert prior.log_prob(outside_high).item() == -float("inf")
    assert prior.log_prob(nonfinite).item() == -float("inf")


@pytest.mark.parametrize("shape", [(7, 1), (), (6,)])
def test_log_prob_rejects_values_without_a_seven_coordinate_event_axis(shape):
    prior = _prior()
    with pytest.raises(ValueError, match="last dimension|event"):
        prior.log_prob(torch.zeros(shape))


def test_sbi_process_prior_accepts_distribution_and_reports_float32_boundary_rounding():
    from sbi.utils.user_input_checks import process_prior

    prior = _prior(seed=31)
    processed, parameter_count, returns_numpy = process_prior(prior)

    assert parameter_count == 7
    assert returns_numpy is False
    assert processed.sample().shape == (7,)
    assert processed.sample((3,)).shape == (3, 7)
    assert processed.sample().dtype == torch.float32
    assert processed.log_prob(processed.sample((3,))).shape == (3,)
    assert prior.mean.dtype == torch.float64

    lower = torch.tensor([spec.lower for spec in prior.specs], dtype=torch.float64)
    upper = torch.tensor([spec.upper for spec in prior.specs], dtype=torch.float64)
    assert torch.all(prior.support.check(lower))
    assert torch.all(prior.support.check(upper))
    assert not torch.all(prior.support.check(lower.float().double()))
    assert not torch.all(prior.support.check(upper.float().double()))
