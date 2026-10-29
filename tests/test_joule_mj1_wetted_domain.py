"""Check that accessible volume and current density use one domain fraction."""

import sys
from types import ModuleType, SimpleNamespace

import numpy as np
import pybamm
import pytest

from configs.cell_specs.lg_mj1_spec import get_base_params_mj1
from degradation.joule_mj1_wetted_domain import (
    ACCESSIBLE_DOMAIN_INPUT,
    SolidLithiumInventory,
    build_joule_mj1_wetted_domain_dfn,
    initialise_wetted_domain_from_state,
    transfer_solid_to_dry_domain,
)
from degradation.li2025_7d_parameters import li2025_7d_model_options


@pytest.fixture(scope="module")
def models():
    return (
        pybamm.lithium_ion.DFN(options=li2025_7d_model_options()),
        build_joule_mj1_wetted_domain_dfn(),
        pybamm.ParameterValues(get_base_params_mj1()),
    )


def _evaluate(values, symbol, fraction):
    return float(values.process_symbol(symbol).evaluate(t=0, inputs={ACCESSIBLE_DOMAIN_INPUT: fraction}))


@pytest.mark.parametrize("fraction", [0.25, 1.0])
def test_accessible_lithium_and_capacity_scale_once_with_domain(models, fraction):
    original, accessible, values = models
    for name in ("n_Li_e_init", "n_Li_particles_init", "n_Li_init"):
        before = _evaluate(values, getattr(original.param, name), 1)
        after = _evaluate(values, getattr(accessible.param, name), fraction)
        assert after == pytest.approx(fraction * before)
    for domain in ("n", "p"):
        before = _evaluate(values, getattr(original.param, domain).Q_init, 1)
        after = _evaluate(values, getattr(accessible.param, domain).Q_init, fraction)
        assert after == pytest.approx(fraction * before)


@pytest.mark.parametrize("fraction", [0.25, 1.0])
def test_current_density_increases_as_accessible_area_shrinks(models, fraction):
    original, accessible, values = models
    old_density = _evaluate(values, original.param.current_density_with_time, 1)
    new_density = _evaluate(values, accessible.param.current_density_with_time, fraction)
    assert new_density == pytest.approx(old_density / fraction)
    # Experiment steps recreate their external circuit using model.param.
    circuit = pybamm.external_circuit.ExplicitCurrentControl(accessible.param, accessible.options)
    variables = circuit.get_fundamental_variables()
    assert _evaluate(values, variables["Total current density [A.m-2]"], fraction) == pytest.approx(new_density)


def test_physical_geometry_nominal_capacity_and_mechanisms_are_preserved(models):
    original, accessible, values = models
    for name in ("L_x", "L_y", "L_z", "Q"):
        assert _evaluate(values, getattr(accessible.param, name), 0.25) == pytest.approx(
            _evaluate(values, getattr(original.param, name), 1)
        )
    assert accessible.param.V_cell == original.param.V_cell
    assert _evaluate(values, accessible.param.physical_electrode_area, 0.25) == pytest.approx(0.076)
    assert _evaluate(values, accessible.param.A_cc, 0.25) == pytest.approx(0.019)
    assert dict(accessible.options) == dict(original.options)


@pytest.mark.parametrize("fraction", [0.25, 1.0])
@pytest.mark.parametrize("key", [
    "negative primary sei", "negative primary sei on cracks",
    "negative primary lithium plating",
])
def test_side_reaction_loss_outputs_use_accessible_volume(models, fraction, key):
    original, accessible, base_values = models
    reference = original.submodels[key]
    adjusted = accessible.submodels[key]
    values = base_values.copy()
    phase = reference.phase_param
    # Explicit algebraic fixtures, not a proposed MJ1 ageing parameter set.
    values.update({
        phase.L_sei_0.name: 5e-9,
        phase.L_sei_cr0.name: 5e-13,
        phase.V_bar_sei.name: 5e-5,
        phase.z_sei.name: 2.0,
        reference.param.V_bar_Li.name: 1.3e-5,
    }, check_already_exists=False)
    args = (pybamm.Scalar(1000), pybamm.Scalar(3)) if "plating" in key else (pybamm.Scalar(1000),)
    before = reference._get_standard_concentration_variables(*args)
    after = adjusted._get_standard_concentration_variables(*args)
    losses = [name for name in before if name.startswith(("Loss of lithium to ", "Loss of capacity to "))]
    assert len(losses) == 2
    for name in losses:
        assert _evaluate(values, after[name], fraction) == pytest.approx(
            fraction * _evaluate(values, before[name], 1)
        )
    for name in before.keys() - set(losses):
        assert _evaluate(values, after[name], fraction) == pytest.approx(
            _evaluate(values, before[name], 1)
        )


def test_domain_reduction_conserves_each_solid_lithium_pool():
    wet = SolidLithiumInventory(0.08, 0.07, 1e-4, 2e-4, 1e-6, 2e-6)
    prior_dry = SolidLithiumInventory(0.01, 0.02, 1e-5, 2e-5, 1e-7, 2e-7)
    result = transfer_solid_to_dry_domain(
        wet, prior_dry, fraction_before=0.8, fraction_after=0.6
    )
    for name in wet.__dataclass_fields__:
        assert getattr(result.wetted, name) == pytest.approx(0.75 * getattr(wet, name))
        assert getattr(result.transferred, name) == pytest.approx(0.25 * getattr(wet, name))
        assert getattr(result.wetted, name) + getattr(result.dry_increment, name) == pytest.approx(
            getattr(wet, name) + getattr(prior_dry, name)
        )


def test_unchanged_domain_does_not_create_dry_lithium():
    wet = SolidLithiumInventory(0.08, 0.07, 1e-4, 2e-4, 1e-6, 2e-6)
    zero = SolidLithiumInventory(0, 0, 0, 0, 0, 0)
    result = transfer_solid_to_dry_domain(wet, zero, fraction_before=1, fraction_after=1)
    assert result.wetted == wet
    assert result.transferred == zero
    assert result.dry_increment == zero


def test_rewetting_requires_an_explicit_dry_state_model():
    zero = SolidLithiumInventory(0, 0, 0, 0, 0, 0)
    with pytest.raises(ValueError, match="rewetting"):
        transfer_solid_to_dry_domain(zero, zero, fraction_before=0.6, fraction_after=0.8)


@pytest.mark.parametrize("value", [-1e-9, float("nan"), float("inf")])
def test_nonphysical_inventory_cannot_enter_dry_pool(value):
    with pytest.raises(ValueError):
        SolidLithiumInventory(value, 0, 0, 0, 0, 0)


def _install_fake_wetted_builder_for_porosity(monkeypatch):
    """Install an unprocessed fake DFN to check factory candidate wiring."""
    import degradation.joule_mj1_wetted_domain as wetted_domain
    import degradation.li2025_7d_parameters as seven_d_parameters

    events = []

    class FakeParameters:
        def __init__(self, options):
            self.options = options
            self.geo = SimpleNamespace(A_cc=pybamm.Scalar(0.076))
            self.current_with_time = pybamm.Scalar(0.35)
            self._set_parameters()

        @property
        def A_cc(self):
            return self.geo.A_cc

        @A_cc.setter
        def A_cc(self, value):
            self.geo.A_cc = value

        def _set_parameters(self):
            self.A_cc = self.geo.A_cc

    class FakeSEIGrowth:
        def __init__(self, *args, **kwargs):
            self.domain = args[1] if len(args) > 1 else kwargs.get("domain", "negative")
            self.phase = args[3] if len(args) > 3 else kwargs.get("phase", "primary")
            self.reaction = "SEI on cracks" if kwargs.get("cracks", False) else "SEI"

    class FakePlating:
        def __init__(self, *args, **kwargs):
            self.domain = args[1] if len(args) > 1 else kwargs.get("domain", "negative")
            self.x_average = args[2] if len(args) > 2 else kwargs.get("x_average", False)
            self.phase = args[4] if len(args) > 4 else kwargs.get("phase", "primary")

    class FakeModel:
        def __init__(self, *, options, build):
            assert build is False
            self.options = options
            self.param = None
            self.submodels = {}
            self.variables = {}
            self.name = "fake"
            self.is_discretised = False
            self._built = False
            events.append("DFN constructor")

        def set_standard_output_variables(self):
            events.append("standard outputs")

        def set_submodels(self, *, build):
            assert build is False
            self.submodels = {
                "negative primary sei": FakeSEIGrowth(domain="negative"),
                "negative primary sei on cracks": FakeSEIGrowth(domain="negative", cracks=True),
                "negative primary lithium plating": FakePlating(domain="negative"),
                "positive primary interface": SimpleNamespace(kind="original positive"),
                "porosity": SimpleNamespace(kind="original porosity"),
            }
            events.append("set_submodels")

        def build_model(self):
            events.append("build_model")
            self._built = True

        def solve(self, *args, **kwargs):
            pytest.fail("factory wiring must not solve a model")

    monkeypatch.setattr(pybamm, "LithiumIonParameters", FakeParameters)
    monkeypatch.setattr(pybamm.sei, "SEIGrowth", FakeSEIGrowth)
    monkeypatch.setattr(pybamm.lithium_plating, "Plating", FakePlating)
    monkeypatch.setattr(pybamm.lithium_ion, "DFN", FakeModel)
    options = {"fake": "options"}
    monkeypatch.setattr(seven_d_parameters, "li2025_7d_model_options", lambda: options)
    return wetted_domain, events


def _fake_material_porosity_module(monkeypatch, replace):
    module = ModuleType("degradation.joule_mj1_porosity")
    module.replace_material_volume_porosity_submodel = replace
    monkeypatch.setitem(sys.modules, module.__name__, module)


def test_material_volume_porosity_candidate_is_disabled_by_default(monkeypatch):
    wetted_domain, events = _install_fake_wetted_builder_for_porosity(monkeypatch)

    def unexpected_replacement(model):
        pytest.fail("default factory must not install the material-volume candidate")

    _fake_material_porosity_module(monkeypatch, unexpected_replacement)
    model = wetted_domain.build_joule_mj1_wetted_domain_dfn()

    assert model._built is True
    assert model.is_discretised is False
    assert events[-1] == "build_model"
    assert events.count("DFN constructor") == 1
    assert model.name == "Joule MJ1 DFN with accessible domain"


@pytest.mark.parametrize("flag", ["false", 1, None])
def test_material_volume_porosity_requires_an_explicit_boolean(monkeypatch, flag):
    wetted_domain, events = _install_fake_wetted_builder_for_porosity(monkeypatch)
    _fake_material_porosity_module(monkeypatch, lambda model: pytest.fail("invalid flag enabled candidate"))
    with pytest.raises(TypeError, match="must be a bool"):
        wetted_domain.build_joule_mj1_wetted_domain_dfn(material_volume_porosity_candidate=flag)
    assert "DFN constructor" not in events


def test_material_volume_porosity_candidate_is_installed_before_build(monkeypatch):
    wetted_domain, events = (
        _install_fake_wetted_builder_for_porosity(monkeypatch)
    )

    def replace(model):
        assert (
            type(model.submodels["negative primary sei"]).__name__
            == "AccessibleSEIGrowth"
        )
        assert (
            type(model.submodels["negative primary sei on cracks"]).__name__
            == "AccessibleSEIGrowth"
        )
        assert (
            type(model.submodels["negative primary lithium plating"]).__name__
            == "AccessiblePlating"
        )
        assert model.submodels["porosity"].kind == "original porosity"
        model.submodels["porosity"] = SimpleNamespace(kind="material-volume candidate")
        events.append("material-volume candidate")
        return model.submodels["porosity"]

    _fake_material_porosity_module(monkeypatch, replace)
    model = wetted_domain.build_joule_mj1_wetted_domain_dfn(
        material_volume_porosity_candidate=True
    )

    assert events.index("set_submodels") < events.index("material-volume candidate")
    assert events.index("material-volume candidate") < events.index("build_model")
    assert model.submodels["porosity"].kind == "material-volume candidate"
    assert model.is_discretised is False
    assert model.name.endswith("and material-volume porosity candidate")


def test_material_volume_porosity_candidate_combines_with_positive_current_candidate(
    monkeypatch,
):
    wetted_domain, events = _install_fake_wetted_builder_for_porosity(monkeypatch)
    import degradation.joule_mj1_positive_current as positive_current

    def replace_positive(model):
        model.submodels["positive primary interface"] = SimpleNamespace(
            kind="positive current candidate"
        )
        events.append("positive-current candidate")

    def replace_porosity(model):
        model.submodels["porosity"] = SimpleNamespace(kind="material-volume candidate")
        events.append("material-volume candidate")

    monkeypatch.setattr(
        positive_current, "replace_positive_current_submodel", replace_positive
    )
    _fake_material_porosity_module(monkeypatch, replace_porosity)

    model = wetted_domain.build_joule_mj1_wetted_domain_dfn(
        positive_current_candidate=True,
        material_volume_porosity_candidate=True,
    )

    assert model.submodels["positive primary interface"].kind == "positive current candidate"
    assert model.submodels["porosity"].kind == "material-volume candidate"
    assert events.index("set_submodels") < events.index("positive-current candidate")
    assert (
        events.index("positive-current candidate")
        < events.index("material-volume candidate")
    )
    assert events.index("material-volume candidate") < events.index("build_model")
    assert model.is_discretised is False


def test_domain_handoff_preserves_solid_states_and_maps_liquid_amount():
    from degradation.joule_mj1_state_transfer import cache_physical_state

    solid = pybamm.Variable("probe solid concentration")
    electrolyte = pybamm.Variable("Porosity times concentration [mol.m-3]", scale=1000)
    source_model = pybamm.BaseModel()
    source_model.options = {"probe": "same model"}
    source_model.rhs = {solid: pybamm.Scalar(0), electrolyte: pybamm.Scalar(0)}
    source_model.y_slices = {solid: [slice(0, 1)], electrolyte: [slice(1, 3)]}
    source = pybamm.Solution(
        np.array([0., 1.]), np.array([[0.7, 0.7], [1.2, 1.2], [1.4, 1.4]]), source_model, {}
    )
    original = source.y.copy()
    cache_physical_state(source)
    target = pybamm.BaseModel()
    target.options = source_model.options.copy()
    target.param = SimpleNamespace(physical_electrode_area=pybamm.Scalar(0.076))
    target.variables[ACCESSIBLE_DOMAIN_INPUT] = pybamm.InputParameter(ACCESSIBLE_DOMAIN_INPUT)
    target.initial_conditions = {solid: pybamm.Scalar(0), electrolyte: pybamm.Scalar(0)}
    report = initialise_wetted_domain_from_state(
        target, source,
        fraction_before=1, fraction_after=0.8,
        liquid_lithium_before_mol=0.005, liquid_lithium_after_mol=0.0055,
    )
    assert float(target.initial_conditions[solid].evaluate().item()) == pytest.approx(0.7)
    mapped = target.initial_conditions[electrolyte].evaluate().reshape(-1)
    np.testing.assert_allclose(mapped, np.array([1200, 1400]) * 1.1 / 0.8)
    assert report["electrolyte_concentration_multiplier"] == pytest.approx(1.375)
    np.testing.assert_array_equal(source.y, original)
