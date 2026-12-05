from dataclasses import replace
import json

import numpy as np
import pytest
import torch
from scipy.stats import triang

import identification_7d.prior as prior_module
from identification_7d.prior import JouleMj1SevenDPrior
from identification_7d.prior import load_li2025_7d_prior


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


_OUTSIDE_DSEI_VECTOR = [-16.5, -4.522879, -5.60206, -8.60206, -8.0, -8.0, -20.0]


def test_default_decode_and_apply_still_reject_outside_registered_prior():
    from identification_7d.prior import Li2025SevenDParameterError
    from identification_7d.prior import apply_li2025_7d_parameters
    from identification_7d.prior import decode_li2025_7d

    with pytest.raises(Li2025SevenDParameterError, match="outside the registered prior"):
        decode_li2025_7d(_OUTSIDE_DSEI_VECTOR)
    with pytest.raises(Li2025SevenDParameterError, match="outside the registered prior"):
        apply_li2025_7d_parameters(
            _complete_parameter_mapping(), _OUTSIDE_DSEI_VECTOR
        )


def test_keyword_opt_in_decodes_finite_positive_values_for_labelled_probe():
    from identification_7d.prior import decode_li2025_7d

    decoded = decode_li2025_7d(
        _OUTSIDE_DSEI_VECTOR, allow_outside_registered_prior=True
    )

    assert set(decoded) == set(prior_module.PARAMETER_ORDER)
    assert all(np.isfinite(value) and value > 0 for value in decoded.values())
    assert decoded["sei_lithium_diffusivity"] == pytest.approx(10.0**-16.5)


def test_keyword_opt_in_still_rejects_nonfinite_and_unrepresentable_values():
    from identification_7d.prior import Li2025SevenDParameterError
    from identification_7d.prior import decode_li2025_7d

    with pytest.raises(Li2025SevenDParameterError, match="finite log10"):
        decode_li2025_7d([float("nan")] * 7, allow_outside_registered_prior=True)
    overflow = list(_OUTSIDE_DSEI_VECTOR)
    overflow[0] = 400.0
    with pytest.raises(Li2025SevenDParameterError, match="finite and positive"):
        decode_li2025_7d(overflow, allow_outside_registered_prior=True)


def test_outside_prior_scope_allows_then_restores_strict_decoding():
    from identification_7d.prior import Li2025SevenDParameterError
    from identification_7d.prior import decode_li2025_7d
    from identification_7d.prior import outside_registered_7d_prior_diagnostic
    from identification_7d.prior import outside_registered_7d_prior_diagnostic_active

    assert outside_registered_7d_prior_diagnostic_active() is False
    with outside_registered_7d_prior_diagnostic():
        assert outside_registered_7d_prior_diagnostic_active() is True
        decode_li2025_7d(_OUTSIDE_DSEI_VECTOR)
        with pytest.raises(RuntimeError, match="probe failure"):
            with outside_registered_7d_prior_diagnostic():
                raise RuntimeError("probe failure")
    assert outside_registered_7d_prior_diagnostic_active() is False
    with pytest.raises(Li2025SevenDParameterError, match="outside the registered prior"):
        decode_li2025_7d(_OUTSIDE_DSEI_VECTOR)


def test_fixed_parameter_vector_loader_keeps_default_out_of_box_error_type():
    from identification_7d.fixed_parameters import JouleMJ17DFixedParameterError
    from identification_7d.fixed_parameters import _load_seven_d_vector

    with pytest.raises(
        JouleMJ17DFixedParameterError, match="outside the registered prior"
    ):
        _load_seven_d_vector(_OUTSIDE_DSEI_VECTOR, "feasibility_seed")


def test_outside_prior_diagnostic_scope_is_thread_isolated():
    import threading
    from identification_7d.prior import (
        Li2025SevenDParameterError,
        decode_li2025_7d,
        encode_li2025_7d,
        is_outside_registered_li2025_7d_prior,
        outside_registered_7d_prior_diagnostic,
        strict_registered_7d_prior,
    )

    assert is_outside_registered_li2025_7d_prior(_OUTSIDE_DSEI_VECTOR) is True
    in_box = [spec.mode for spec in prior_module.load_li2025_7d_prior()]
    assert is_outside_registered_li2025_7d_prior(in_box) is False

    entered = threading.Event()
    checked = threading.Event()
    errors: list[str] = []

    def worker_a() -> None:
        with outside_registered_7d_prior_diagnostic():
            entered.set()
            checked.wait(timeout=5.0)
            with strict_registered_7d_prior():
                try:
                    decode_li2025_7d(_OUTSIDE_DSEI_VECTOR)
                    errors.append("strict_registered_7d_prior failed to reject")
                except Li2025SevenDParameterError:
                    pass

    thread = threading.Thread(target=worker_a)
    thread.start()
    try:
        assert entered.wait(timeout=5.0)
        with pytest.raises(Li2025SevenDParameterError, match="outside the registered prior"):
            decode_li2025_7d(_OUTSIDE_DSEI_VECTOR)
        physical = {
            name: 10.0**value
            for name, value in zip(prior_module.PARAMETER_ORDER, _OUTSIDE_DSEI_VECTOR, strict=True)
        }
        with pytest.raises(Li2025SevenDParameterError, match="outside the registered prior"):
            encode_li2025_7d(physical)
    finally:
        checked.set()
        thread.join(timeout=5.0)
    assert not errors


def _complete_parameter_mapping():
    """Minimal in-box parameter mapping with the keys the strict mapper requires."""
    return {
        "SEI lithium interstitial diffusivity [m2.s-1]": 1.0,
        "Inner SEI partial molar volume [m3.mol-1]": 1.0,
        "Dead lithium decay constant [s-1]": 1.0,
        "Lithium plating kinetic rate constant [m.s-1]": 1.0,
        "Positive electrode LAM constant proportional term [s-1]": 1.0,
        "Negative electrode LAM constant proportional term [s-1]": 1.0,
        "Negative electrode cracking rate": 1.0,
        "Dead lithium decay rate [s-1]": 1.0,
        "Exchange-current density for plating [A.m-2]": 1.0,
        "Exchange-current density for stripping [A.m-2]": 1.0,
        "Initial SEI thickness [m]": 5e-9,
        "Ambient temperature [K]": 298.15,
    }
