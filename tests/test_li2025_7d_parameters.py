import json

import numpy as np
import pytest

from degradation.li2025_7d_parameters import (
    PARAMETER_ORDER,
    Li2025SevenDParameterError,
    _load_frozen_activation_energies,
    apply_li2025_7d_parameters,
    build_li2025_7d_dfn,
    build_li2025_7d_parameter_updates,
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
            "Initial SEI thickness [m]": 2.5e-9,
            "Dead lithium decay rate [s-1]": 1.0,
            "Exchange-current density for plating [A.m-2]": 1.0,
            "Exchange-current density for stripping [A.m-2]": 1.0,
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
    original_before = dict(original)
    updated = apply_li2025_7d_parameters(original, _mode_vector())
    assert updated is not original
    assert original == original_before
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
    assert callable(updated["Dead lithium decay rate [s-1]"])
    assert callable(updated["Exchange-current density for plating [A.m-2]"])
    assert callable(updated["Exchange-current density for stripping [A.m-2]"])
    assert updated["Initial SEI thickness [m]"] == 2.5e-9


def test_parameter_application_accepts_an_explicit_source_audit_path(tmp_path):
    source_path = tmp_path / "li2025_7d_source_audit.json"
    source_path.write_text(
        json.dumps(
            {
                "frozen_25c_context": {
                    "sei_growth_activation_energy_j_per_mol": 4321.0,
                    "negative_solid_diffusivity_activation_energy_j_per_mol": 23456.0,
                }
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(TypeError):
        _load_frozen_activation_energies(source_path)
    loaded = _load_frozen_activation_energies(source_audit_path=source_path)
    assert loaded["SEI growth activation energy [J.mol-1]"] == 4321.0
    assert loaded["Negative electrode diffusivity activation energy [J.mol-1]"] == 23456.0

    mapping = _complete_mapping_fixture()
    mode = _mode_vector()
    with pytest.raises(TypeError):
        build_li2025_7d_parameter_updates(mapping, mode, source_path)
    updates = build_li2025_7d_parameter_updates(
        mapping, mode, source_audit_path=source_path
    )
    assert updates["SEI growth activation energy [J.mol-1]"] == 4321.0
    assert updates["Negative particle diffusivity activation energy [J.mol-1]"] == 23456.0

    with pytest.raises(TypeError):
        apply_li2025_7d_parameters(mapping, mode, source_path)
    updated = apply_li2025_7d_parameters(
        mapping,
        mode,
        source_audit_path=source_path,
    )

    assert updated["SEI growth activation energy [J.mol-1]"] == 4321.0
    assert updated["Negative particle diffusivity activation energy [J.mol-1]"] == 23456.0

    with pytest.raises(TypeError):
        build_li2025_7d_dfn(mapping, mode, source_path)
    with pytest.raises(Li2025SevenDParameterError, match="missing_audit"):
        build_li2025_7d_dfn(
            mapping,
            mode,
            source_audit_path=tmp_path / "missing_audit.json",
        )


def test_registered_gamma_and_plating_bridges_keep_their_explicit_dependencies():
    import pybamm

    updated = apply_li2025_7d_parameters(_complete_mapping_fixture(), _mode_vector())
    specs = {spec.name: spec for spec in load_li2025_7d_prior()}
    gamma0 = 10.0**specs["dead_lithium_decay_constant"].mode
    k_li = 10.0**specs["plating_rate_constant"].mode
    l0 = 2.5e-9
    parameters = pybamm.ParameterValues({
        "Dead lithium decay constant [s-1]": gamma0,
        "Lithium plating kinetic rate constant [m.s-1]": k_li,
        "Initial SEI thickness [m]": l0,
    })

    def evaluate(symbol):
        return float(parameters.process_symbol(symbol).evaluate())

    decay = updated["Dead lithium decay rate [s-1]"]
    assert evaluate(decay(pybamm.Scalar(l0))) == pytest.approx(gamma0)
    assert evaluate(decay(pybamm.Scalar(2.0 * l0))) == pytest.approx(gamma0 / 2.0)

    plating = updated["Exchange-current density for plating [A.m-2]"]
    stripping = updated["Exchange-current density for stripping [A.m-2]"]
    f_times_k = float(pybamm.constants.F.evaluate()) * k_li
    j_plating = evaluate(plating(
        pybamm.Scalar(1200.0), pybamm.Scalar(0.0), pybamm.Scalar(298.15),
    ))
    j_plating_changed_ignored_inputs = evaluate(plating(
        pybamm.Scalar(1200.0), pybamm.Scalar(75.0), pybamm.Scalar(333.15),
    ))
    assert j_plating == pytest.approx(f_times_k * 1200.0)
    assert j_plating_changed_ignored_inputs == pytest.approx(j_plating)
    assert evaluate(plating(
        pybamm.Scalar(2400.0), pybamm.Scalar(0.0), pybamm.Scalar(298.15),
    )) == pytest.approx(2.0 * j_plating)

    j_stripping = evaluate(stripping(
        pybamm.Scalar(1200.0), pybamm.Scalar(0.5), pybamm.Scalar(298.15),
    ))
    j_stripping_changed_ignored_inputs = evaluate(stripping(
        pybamm.Scalar(2400.0), pybamm.Scalar(0.5), pybamm.Scalar(333.15),
    ))
    assert j_stripping == pytest.approx(f_times_k * 0.5)
    assert j_stripping_changed_ignored_inputs == pytest.approx(j_stripping)
    assert evaluate(stripping(
        pybamm.Scalar(1200.0), pybamm.Scalar(0.0), pybamm.Scalar(298.15),
    )) == pytest.approx(0.0)


def test_gamma_bridge_responds_to_explicit_l0_with_fixed_sei_thickness():
    import pybamm

    mode = _mode_vector()
    gamma_spec = next(
        spec for spec in load_li2025_7d_prior()
        if spec.name == "dead_lithium_decay_constant"
    )
    gamma0 = 10.0**gamma_spec.mode
    l_sei = 4.0e-9
    evaluated = []
    for l0 in (2.5e-9, 5.0e-9):
        raw = _complete_mapping_fixture()
        raw["Initial SEI thickness [m]"] = l0
        updated = apply_li2025_7d_parameters(
            pybamm.ParameterValues(raw), mode,
        )
        decay = updated["Dead lithium decay rate [s-1]"]
        evaluated.append(float(updated.process_symbol(
            decay(pybamm.Scalar(l_sei))
        ).evaluate()))

    assert evaluated[0] == pytest.approx(gamma0 * 2.5e-9 / l_sei)
    assert evaluated[1] == pytest.approx(gamma0 * 5.0e-9 / l_sei)
    assert evaluated[1] == pytest.approx(2.0 * evaluated[0])


def test_applied_bridge_functions_follow_nonmode_registered_gamma_and_k_coordinates():
    import pybamm

    specs = {spec.name: spec for spec in load_li2025_7d_prior()}
    mode = _mode_vector()
    gamma_spec = specs["dead_lithium_decay_constant"]
    k_spec = specs["plating_rate_constant"]
    gamma_coordinate = (gamma_spec.lower + gamma_spec.mode) / 2.0
    k_coordinate = (k_spec.lower + k_spec.mode) / 2.0
    assert gamma_spec.lower < gamma_coordinate < gamma_spec.mode
    assert k_spec.lower < k_coordinate < k_spec.mode

    gamma_vector = mode.copy()
    gamma_vector[PARAMETER_ORDER.index(gamma_spec.name)] = gamma_coordinate
    gamma_values = apply_li2025_7d_parameters(
        pybamm.ParameterValues(_complete_mapping_fixture()), gamma_vector,
    )
    gamma0 = float(gamma_values["Dead lithium decay constant [s-1]"])
    l0 = float(gamma_values["Initial SEI thickness [m]"])
    l_sei = 4.0e-9
    gamma_expression = gamma_values["Dead lithium decay rate [s-1]"](
        pybamm.Scalar(l_sei)
    )
    gamma_result = float(gamma_values.process_symbol(gamma_expression).evaluate())
    assert gamma0 == pytest.approx(10.0**gamma_coordinate)
    assert gamma_result == pytest.approx(gamma0 * l0 / l_sei)

    k_vector = mode.copy()
    k_vector[PARAMETER_ORDER.index(k_spec.name)] = k_coordinate
    k_values = apply_li2025_7d_parameters(
        pybamm.ParameterValues(_complete_mapping_fixture()), k_vector,
    )
    k_li = float(k_values["Lithium plating kinetic rate constant [m.s-1]"])
    f_times_k = float(pybamm.constants.F.evaluate()) * k_li
    plating = k_values["Exchange-current density for plating [A.m-2]"]
    stripping = k_values["Exchange-current density for stripping [A.m-2]"]
    j_plating = float(k_values.process_symbol(plating(
        pybamm.Scalar(900.0), pybamm.Scalar(0.0), pybamm.Scalar(298.15),
    )).evaluate())
    j_stripping = float(k_values.process_symbol(stripping(
        pybamm.Scalar(900.0), pybamm.Scalar(0.25), pybamm.Scalar(298.15),
    )).evaluate())
    assert k_li == pytest.approx(10.0**k_coordinate)
    assert j_plating == pytest.approx(f_times_k * 900.0)
    assert j_stripping == pytest.approx(f_times_k * 0.25)


@pytest.mark.parametrize(
    ("missing_key", "message"),
    [
        ("Dead lithium decay rate [s-1]", "dead_lithium_decay_constant"),
        ("Exchange-current density for plating [A.m-2]", "plating_rate_constant"),
        ("Exchange-current density for stripping [A.m-2]", "plating_rate_constant"),
        ("Initial SEI thickness [m]", "Initial SEI thickness"),
    ],
)
def test_every_required_bridge_key_rejects_without_inserting_or_mutating(missing_key, message):
    original = _complete_mapping_fixture()
    original.pop(missing_key)
    before = dict(original)

    with pytest.raises(Li2025SevenDParameterError, match=message):
        apply_li2025_7d_parameters(original, _mode_vector())

    assert original == before
    assert missing_key not in original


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
