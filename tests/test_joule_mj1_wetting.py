"""Conservation checks for the optional wet reaction-area source terms."""

import numpy as np
import pybamm
import pytest

from degradation.joule_mj1_wetting import (
    WETTING_INPUT,
    build_joule_mj1_transport_wetting_dfn,
    require_wetting_fraction,
)


@pytest.fixture(scope="module")
def wet_model():
    return build_joule_mj1_transport_wetting_dfn(reaction_area_feedback=True)


@pytest.mark.parametrize("value", [0, -0.1, 1.01, np.nan, np.inf])
def test_nonphysical_wetting_fraction_is_rejected(value):
    with pytest.raises(ValueError):
        require_wetting_fraction(value)


def _area_variables(submodel):
    reaction = submodel.reaction_name
    return {
        "Negative electrode surface area to volume ratio [m-1]": pybamm.Scalar(5),
        "X-averaged negative electrode surface area to volume ratio [m-1]": pybamm.Scalar(5),
        f"Negative electrode {reaction}interfacial current density [A.m-2]": pybamm.Scalar(-2),
        "Negative electrode roughness ratio": pybamm.Scalar(3),
        "X-averaged negative electrode roughness ratio": pybamm.Scalar(3),
    }


@pytest.mark.parametrize("key,roughness", [
    ("negative primary sei", 1),
    ("negative primary sei on cracks", 2),
])
@pytest.mark.parametrize("fraction", [0.25, 1.0])
def test_sei_current_and_inventory_share_one_wet_area(wet_model, key, roughness, fraction):
    submodel = wet_model.submodels[key]
    variables = _area_variables(submodel)
    concentration = pybamm.Variable("probe SEI concentration")
    variables[f"Negative {submodel.reaction_name}concentration [mol.m-3]"] = concentration
    output = submodel._get_standard_volumetric_current_density_variables(variables)
    submodel.set_rhs(variables)
    current = output[
        f"Negative electrode {submodel.reaction_name}volumetric interfacial current density [A.m-3]"
    ]
    values = pybamm.ParameterValues({submodel.phase_param.z_sei.name: 2.0})
    source = values.process_symbol(submodel.rhs[concentration])
    inputs = {WETTING_INPUT: fraction}
    assert current.evaluate(inputs=inputs) == pytest.approx(-10 * roughness * fraction)
    faraday = float(submodel.param.F.evaluate())
    assert 2 * faraday * source.evaluate(inputs=inputs) + current.evaluate(inputs=inputs) == pytest.approx(0)
    assert variables["Negative electrode surface area to volume ratio [m-1]"].evaluate() == 5


@pytest.mark.parametrize("fraction", [0.25, 1.0])
def test_plating_wets_reaction_but_preserves_internal_dead_lithium_transfer(wet_model, fraction):
    submodel = wet_model.submodels["negative primary lithium plating"]
    variables = _area_variables(submodel)
    plated = pybamm.InputParameter("probe plated lithium")
    dead = pybamm.InputParameter("probe dead lithium")
    variables.update({
        "Negative lithium plating concentration [mol.m-3]": plated,
        "Negative dead lithium concentration [mol.m-3]": dead,
        "Negative SEI thickness [m]": pybamm.Scalar(1e-8),
    })
    output = submodel._get_standard_volumetric_current_density_variables(variables)
    variables.update(output)
    submodel.set_rhs(variables)
    parameters = pybamm.ParameterValues({"Dead lithium decay rate [s-1]": lambda thickness: 0.3})
    inputs = {WETTING_INPUT: fraction, "probe plated lithium": 2, "probe dead lithium": 0}
    rate_plated = parameters.process_symbol(submodel.rhs[plated]).evaluate(inputs=inputs)
    rate_dead = parameters.process_symbol(submodel.rhs[dead]).evaluate(inputs=inputs)
    assert rate_dead == pytest.approx(0.6)
    faraday = float(submodel.param.F.evaluate())
    assert rate_plated + rate_dead == pytest.approx(10 * fraction / faraday)
