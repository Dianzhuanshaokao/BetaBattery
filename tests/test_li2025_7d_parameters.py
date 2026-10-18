import numpy as np
import pytest

from degradation.li2025_7d_parameters import (
    PARAMETER_ORDER,
    Li2025SevenDParameterError,
    apply_li2025_7d_parameters,
    build_li2025_7d_dfn,
    decode_li2025_7d,
    encode_li2025_7d,
    li2025_7d_model_options,
    load_li2025_7d_prior,
    sample_li2025_7d_log10,
)


def _mode_vector():
    return np.asarray([spec.mode for spec in load_li2025_7d_prior()], dtype=float)


def _complete_mapping_fixture():
    values = {"Ambient temperature [K]": 300.0}
    for spec in load_li2025_7d_prior():
        for target in spec.targets:
            values[target] = 1.0
    values.update(
        {
            "Initial temperature [K]": 300.0,
            "Reference temperature [K]": 300.0,
            "SEI growth activation energy [J.mol-1]": 1.0,
            "Negative particle diffusivity activation energy [J.mol-1]": 1.0,
        }
    )
    return values


def test_registered_prior_order_and_triangle_contract():
    specs = load_li2025_7d_prior()
    assert tuple(spec.name for spec in specs) == PARAMETER_ORDER
    assert len(specs) == 7
    assert all(spec.lower < spec.mode < spec.upper for spec in specs)
    assert all(spec.targets for spec in specs)


def test_triangular_prior_sampling_is_seeded_bounded_and_column_stable():
    first = sample_li2025_7d_log10(np.random.default_rng(42), 128)
    second = sample_li2025_7d_log10(np.random.default_rng(42), 128)
    assert first.shape == (128, 7)
    np.testing.assert_array_equal(first, second)
    for index, spec in enumerate(load_li2025_7d_prior()):
        assert np.all((first[:, index] >= spec.lower) & (first[:, index] <= spec.upper))


def test_encode_decode_round_trip_at_registered_modes():
    coordinates = _mode_vector()
    physical = decode_li2025_7d(coordinates)
    assert tuple(physical) == PARAMETER_ORDER
    np.testing.assert_allclose(encode_li2025_7d(physical), coordinates, rtol=0, atol=1e-14)


@pytest.mark.parametrize(
    "invalid",
    [
        np.zeros(6),
        np.asarray([0.0] * 6 + [np.nan]),
        np.asarray([0.0] * 6 + [-26.0]),
        {"sei_lithium_diffusivity": 0.0},
    ],
)
def test_invalid_coordinates_are_rejected(invalid):
    with pytest.raises(Li2025SevenDParameterError):
        decode_li2025_7d(invalid)


def test_parameter_application_is_copying_strict_and_uses_registered_targets():
    original = _complete_mapping_fixture()
    updated = apply_li2025_7d_parameters(original, _mode_vector())
    assert updated is not original
    assert original["Ambient temperature [K]"] == 300.0

    specs = load_li2025_7d_prior()
    for spec in specs:
        expected = 10.0**spec.mode
        for target in spec.targets:
            value = updated[target]
            if spec.name == "negative_cracking_rate_factor":
                assert callable(value)
                assert value(298.15) == pytest.approx(expected)
                assert value(310.0) == pytest.approx(expected)
            else:
                assert value == pytest.approx(expected)

    assert updated["Ambient temperature [K]"] == 298.15
    assert updated["Initial temperature [K]"] == 298.15
    assert updated["Reference temperature [K]"] == 298.15
    assert updated["SEI growth activation energy [J.mol-1]"] == 5000.0
    assert updated["Negative particle diffusivity activation energy [J.mol-1]"] == 20000.0


def test_missing_pybamm_target_fails_without_inserting_parameters():
    original = _complete_mapping_fixture()
    missing_key = "Negative electrode LAM constant proportional term [s-1]"
    original.pop(missing_key)
    before = dict(original)

    with pytest.raises(Li2025SevenDParameterError, match="negative_lam_rate"):
        apply_li2025_7d_parameters(original, _mode_vector())

    assert original == before
    assert missing_key not in original


def test_bol_only_mj1_parameter_set_is_not_silently_promoted_to_ageing_model():
    from configs.cell_specs.lg_mj1_spec import get_base_params_mj1

    with pytest.raises(Li2025SevenDParameterError, match="sei_lithium_diffusivity"):
        apply_li2025_7d_parameters(get_base_params_mj1(), _mode_vector())


def test_pybamm_options_construct_but_incomplete_ageing_values_are_rejected():
    import pybamm

    base_values = pybamm.ParameterValues(_complete_mapping_fixture())
    model = pybamm.lithium_ion.DFN(options=li2025_7d_model_options())

    assert model.options["SEI"][0] == "interstitial-diffusion limited"
    assert model.options["SEI on cracks"] == ("true", "false")
    assert model.options["SEI porosity change"] == "true"
    assert model.options["lithium plating"] == ("partially reversible", "none")
    assert model.options["lithium plating porosity change"] == "true"
    assert model.options["loss of active material"] == "stress-driven"
    assert model.options["particle mechanics"] == ("swelling and cracking", "swelling only")
    assert model.options["thermal"] == "isothermal"
    assert base_values["SEI lithium interstitial diffusivity [m2.s-1]"] == 1.0
    with pytest.raises(Li2025SevenDParameterError, match="additional parameter keys"):
        build_li2025_7d_dfn(base_values, _mode_vector())
