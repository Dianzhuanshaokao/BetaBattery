"""Toy-symbol tests for read-only Joule volume diagnostics."""

from types import SimpleNamespace

import numpy as np
import pybamm
import pytest

from degradation.joule_mj1_volume_observation import (
    _DIAGNOSTIC_VARIABLES,
    add_volume_diagnostic_variables,
    extract_volume_diagnostic,
)


def _field(name, domain):
    return pybamm.Variable(
        name,
        domain=f"{domain} electrode",
        auxiliary_domains={"secondary": "current collector"},
    )


def _toy_model():
    model = pybamm.BaseModel()
    model.options = SimpleNamespace(
        negative={
            "particle phases": "1",
            "SEI": "interstitial-diffusion limited",
            "SEI on cracks": "true",
            "lithium plating": "partially reversible",
            "SEI porosity change": "true",
            "lithium plating porosity change": "true",
        },
        positive={
            "particle phases": "1",
            "SEI": "none",
            "SEI on cracks": "true",
            "lithium plating": "none",
            "SEI porosity change": "true",
            "lithium plating porosity change": "true",
        },
    )
    model.param = SimpleNamespace(
        physical_electrode_area=pybamm.Scalar(0.076),
        V_bar_Li=pybamm.Scalar(1.3e-5),
        n=SimpleNamespace(
            L=pybamm.Scalar(85e-6),
            prim=SimpleNamespace(
                a_typ=pybamm.Scalar(1.0e5),
                L_sei_0=pybamm.Parameter("Toy negative Initial SEI thickness [m]"),
                L_sei_cr0=pybamm.Parameter("Toy negative Initial SEI on cracks thickness [m]"),
            ),
        ),
        p=SimpleNamespace(
            L=pybamm.Scalar(72e-6),
            prim=SimpleNamespace(
                a_typ=pybamm.Scalar(2.0e5),
                L_sei_0=pybamm.Parameter("Toy positive Initial SEI thickness [m]"),
                L_sei_cr0=pybamm.Parameter("Toy positive Initial SEI on cracks thickness [m]"),
            ),
        ),
    )
    for domain in ("negative", "positive"):
        Domain = domain.capitalize()
        model.variables[f"{Domain} electrode surface area to volume ratio [m-1]"] = _field(
            f"{domain} a_k", domain
        )
        model.variables[f"{Domain} electrode active material volume fraction"] = _field(
            f"{domain} eps_solid", domain
        )
    for name in (
        "Negative SEI thickness [m]",
        "Negative SEI on cracks thickness [m]",
        "Negative electrode roughness ratio",
        "Negative lithium plating thickness [m]",
        "Negative dead lithium thickness [m]",
        "Negative lithium plating concentration [mol.m-3]",
        "Negative dead lithium concentration [mol.m-3]",
    ):
        model.variables[name] = _field(name, "negative")

    state = pybamm.Variable("toy state")
    model.rhs = {state: pybamm.Scalar(0)}
    model.algebraic = {}
    model.initial_conditions = {state: pybamm.Scalar(0)}
    model.events = []
    return model


def _nodes(symbol):
    yield symbol
    for child in getattr(symbol, "children", ()):
        yield from _nodes(child)


def test_add_observables_preserves_model_equations_and_averages_products():
    model = _toy_model()
    rhs, algebraic, initial_conditions, events = (
        model.rhs,
        model.algebraic,
        model.initial_conditions,
        model.events,
    )
    original_variables = dict(model.variables)

    returned = add_volume_diagnostic_variables(model, accessible_fraction=0.8)

    assert returned is model
    assert model.rhs is rhs
    assert model.algebraic is algebraic
    assert model.initial_conditions is initial_conditions
    assert model.events is events
    assert all(model.variables[name] is value for name, value in original_variables.items())
    assert set(_DIAGNOSTIC_VARIABLES.values()).issubset(model.variables)

    expression = model.variables[
        _DIAGNOSTIC_VARIABLES["negative_planar_sei_displacement_m3"]
    ]
    x_averages = [node for node in _nodes(expression) if type(node).__name__ == "XAverage"]
    assert len(x_averages) == 1
    averaged_product = x_averages[0].children[0]
    assert type(averaged_product).__name__ == "Multiplication"
    assert any(node.name == "negative a_k" for node in _nodes(averaged_product))
    assert any(node.name == "Negative SEI thickness [m]" for node in _nodes(averaged_product))


def test_positive_sei_none_uses_zero_initial_reference_not_negative_reference():
    model = _toy_model()
    add_volume_diagnostic_variables(model, accessible_fraction=1.0)

    positive_planar = model.variables[
        _DIAGNOSTIC_VARIABLES["positive_planar_sei_displacement_m3"]
    ]
    positive_initial = model.variables[
        _DIAGNOSTIC_VARIABLES["positive_planar_sei_initial_reference_m3"]
    ]
    positive_sei_l0 = model.variables[
        _DIAGNOSTIC_VARIABLES["positive_sei_initial_thickness_m"]
    ]
    assert positive_planar.is_constant()
    assert positive_planar.evaluate() == 0
    assert positive_initial.is_constant()
    assert positive_initial.evaluate() == 0
    assert positive_sei_l0.is_constant()
    assert positive_sei_l0.evaluate() == 0


def test_pp_lithium_ion_parameter_symbol_hierarchy_is_phase_scoped():
    from degradation.li2025_7d_parameters import li2025_7d_model_options

    options = pybamm.BatteryModelOptions(li2025_7d_model_options())
    parameters = pybamm.LithiumIonParameters(options)

    for short_domain in ("n", "p"):
        domain_parameters = getattr(parameters, short_domain)
        primary = domain_parameters.prim
        assert not hasattr(domain_parameters, "a_typ")
        assert isinstance(primary.a_typ, pybamm.Symbol)
        assert isinstance(primary.L_sei_0, pybamm.Symbol)
        assert isinstance(primary.L_sei_cr0, pybamm.Symbol)
        assert primary.L_sei_0.name == "Initial SEI thickness [m]"
        assert primary.L_sei_cr0.name == "Initial SEI on cracks thickness [m]"


def test_inventory_volume_and_pore_displacement_use_their_registered_sources():
    model = _toy_model()
    add_volume_diagnostic_variables(model, accessible_fraction=0.6)

    pore_term = model.variables[
        _DIAGNOSTIC_VARIABLES["negative_plated_dead_displacement_m3"]
    ]
    typical_area_term = model.variables[
        _DIAGNOSTIC_VARIABLES["negative_plated_dead_typical_area_volume_m3"]
    ]
    inventory_moles = model.variables[
        _DIAGNOSTIC_VARIABLES["negative_plated_dead_inventory_mol"]
    ]
    inventory_volume = model.variables[
        _DIAGNOSTIC_VARIABLES["negative_plated_dead_inventory_volume_m3"]
    ]
    assert any(node.name == "negative a_k" for node in _nodes(pore_term))
    assert any(
        node.name == "Negative lithium plating thickness [m]"
        for node in _nodes(pore_term)
    )
    assert any(
        node.name == "Negative lithium plating concentration [mol.m-3]"
        for node in _nodes(inventory_moles)
    )
    assert any(
        node.name == "Negative dead lithium concentration [mol.m-3]"
        for node in _nodes(inventory_moles)
    )
    assert any(
        node.name == "Negative lithium plating thickness [m]"
        for node in _nodes(typical_area_term)
    )
    assert inventory_volume is not inventory_moles
    for field in (
        "positive_plated_dead_displacement_m3",
        "positive_plated_dead_typical_area_volume_m3",
        "positive_plated_dead_inventory_mol",
        "positive_plated_dead_inventory_volume_m3",
    ):
        assert model.variables[_DIAGNOSTIC_VARIABLES[field]].is_constant()
        assert model.variables[_DIAGNOSTIC_VARIABLES[field]].evaluate() == 0


class _ProcessedVariable:
    def __init__(self, entries):
        self.entries = np.asarray(entries, dtype=np.float64)


class _ToySolution:
    cycles = []

    def __init__(self, times, values):
        self.t = np.asarray(times, dtype=np.float64)
        self._values = values

    def __getitem__(self, name):
        return _ProcessedVariable(self._values[name])


def test_extract_returns_finite_batch_endpoints_for_every_registered_scalar():
    values = {
        name: [index, index + 0.5, index + 1.0]
        for index, name in enumerate(_DIAGNOSTIC_VARIABLES.values(), start=1)
    }
    result = extract_volume_diagnostic(_ToySolution([0.0, 1.0, 2.0], values))

    assert result["start_time_s"] == 0.0
    assert result["end_time_s"] == 2.0
    assert result["endpoint_values"] == {
        field: [values[name][0], values[name][-1]]
        for field, name in _DIAGNOSTIC_VARIABLES.items()
    }


def test_extract_rejects_nonfinite_values_and_bad_time():
    values = {name: [0.0, 1.0, 2.0] for name in _DIAGNOSTIC_VARIABLES.values()}
    field = next(iter(values))
    values[field] = [0.0, np.nan, 2.0]
    with pytest.raises(ValueError, match="nonfinite"):
        extract_volume_diagnostic(_ToySolution([0.0, 1.0, 2.0], values))

    values[field] = [0.0, 1.0, 2.0]
    with pytest.raises(ValueError, match="time"):
        extract_volume_diagnostic(_ToySolution([0.0, 1.0, 1.0], values))


def test_add_rejects_multiphase_models_and_invalid_fractions():
    model = _toy_model()
    model.options.negative["particle phases"] = "2"
    with pytest.raises(ValueError, match="single-phase"):
        add_volume_diagnostic_variables(model, accessible_fraction=1.0)

    model = _toy_model()
    with pytest.raises(ValueError, match="accessible_fraction"):
        add_volume_diagnostic_variables(model, accessible_fraction=0.0)

    model = _toy_model()
    model._variables_processed = True
    with pytest.raises(ValueError, match="before parameter processing"):
        add_volume_diagnostic_variables(model, accessible_fraction=1.0)
