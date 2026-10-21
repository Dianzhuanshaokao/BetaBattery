"""Manufactured spatial fields for the registered PyBaMM averaging backport."""

import numpy as np
import pybamm
import pytest

from degradation.joule_mj1_spatial_average import corrected_spatial_averages


def _field():
    x, r = pybamm.standard_spatial_vars.x_n, pybamm.standard_spatial_vars.r_n
    mesh = pybamm.Mesh(
        {"negative electrode": {x: {"min": 0, "max": 1}}, "negative particle": {r: {"min": 0, "max": 1}}},
        {"negative electrode": pybamm.Uniform1DSubMesh, "negative particle": pybamm.Uniform1DSubMesh},
        {x: 5, r: 3},
    )
    epsilon = pybamm.Variable("probe epsilon", domain="negative electrode")
    concentration = pybamm.Variable(
        "probe concentration", domain="negative particle", auxiliary_domains={"secondary": "negative electrode"},
    )
    disc = pybamm.Discretisation(mesh, {"negative electrode": pybamm.FiniteVolume(), "negative particle": pybamm.FiniteVolume()})
    disc.set_variable_slices([epsilon, concentration])
    nodes = mesh["negative electrode"].nodes
    state = np.r_[.2 + .4 * nodes, np.repeat(1 + 2 * nodes, 3)][:, None]
    return disc, epsilon, pybamm.r_average(concentration), x, state


def _value(disc, symbol, state):
    return float(np.asarray(disc.process_symbol(symbol).evaluate(y=state)).item())


def test_auxiliary_x_dependency_preserves_mean_of_product():
    disc, epsilon, concentration, x, state = _field()
    reference = _value(disc, pybamm.Integral(epsilon * concentration, x), state)
    with corrected_spatial_averages():
        corrected = _value(disc, pybamm.x_average(epsilon * concentration), state)
    assert reference == pytest.approx(.864)
    assert corrected == pytest.approx(reference, abs=1e-14)


def test_constant_numerator_cannot_be_pulled_across_variable_denominator():
    disc, _, concentration, x, state = _field()
    reference = _value(disc, pybamm.Integral(1 / concentration, x), state)
    with corrected_spatial_averages():
        corrected = _value(disc, pybamm.x_average(1 / concentration), state)
    assert corrected == pytest.approx(reference, abs=1e-14)


def test_constant_factor_and_linearity_remain_valid():
    disc, epsilon, concentration, _, state = _field()
    with corrected_spatial_averages():
        left = _value(disc, pybamm.x_average(2 * epsilon + concentration), state)
        right = _value(disc, 2 * pybamm.x_average(epsilon) + pybamm.x_average(concentration), state)
    assert left == pytest.approx(right, abs=1e-14)


def test_backend_restored_after_nested_context_and_exception():
    import pybamm.expression_tree.averages as averages

    original = averages._is_independent_of
    descriptor = averages._BaseAverage.__dict__["_try_separable"]
    with pytest.raises(RuntimeError, match="probe interruption"):
        with corrected_spatial_averages():
            outer = averages._is_independent_of
            assert outer is not original
            with corrected_spatial_averages():
                pass
            assert averages._is_independent_of is outer
            raise RuntimeError("probe interruption")
    assert averages._is_independent_of is original
    assert averages._BaseAverage.__dict__["_try_separable"] is descriptor


def test_unregistered_backend_version_is_rejected(monkeypatch):
    monkeypatch.setattr(pybamm, "__version__", "unregistered")
    with pytest.raises(ValueError, match="26.4.3"):
        with corrected_spatial_averages():
            pass


@pytest.mark.parametrize("domain", ["negative", "positive"])
def test_project_particle_inventory_keeps_correlated_spatial_fields_together(domain):
    import pybamm.expression_tree.averages as averages
    from degradation.joule_mj1_wetted_domain import build_joule_mj1_wetted_domain_dfn

    with corrected_spatial_averages():
        model = build_joule_mj1_wetted_domain_dfn()
        total = model.variables[f"Total lithium in {domain} electrode [mol]"]
        names = {f"{domain.capitalize()} electrode active material volume fraction", f"{domain.capitalize()} particle concentration [mol.m-3]"}
        integrals = [node for node in total.pre_order() if isinstance(node, averages.XAverage)]
        assert any(names.issubset({leaf.name for leaf in node.child.pre_order()}) for node in integrals)


@pytest.mark.parametrize("domain", ["negative", "positive"])
def test_project_lam_counter_integrates_product_of_correlated_fields(domain):
    import pybamm.expression_tree.averages as averages
    from degradation.joule_mj1_wetted_domain import build_joule_mj1_wetted_domain_dfn

    with corrected_spatial_averages():
        model = build_joule_mj1_wetted_domain_dfn()
        name = f"Loss of lithium due to loss of active material in {domain} electrode [mol]"
        counter = next(variable for variable in model.rhs if variable.name == name)
        integrals = [node for node in model.rhs[counter].pre_order() if isinstance(node, averages.XAverage)]
        assert any(
            isinstance(node.child, pybamm.Multiplication)
            and all(not averages.XAverage.symbol_is_constant(factor) for factor in node.child.children)
            for node in integrals
        )


def test_input_parameter_auxiliary_domain_is_not_treated_as_constant():
    import pybamm.expression_tree.averages as averages

    field = pybamm.InputParameter("spatial input", domain="negative particle")
    field.domains = {"primary": ["negative particle"], "secondary": ["negative electrode"]}
    with corrected_spatial_averages():
        assert not averages.XAverage.symbol_is_constant(field)
