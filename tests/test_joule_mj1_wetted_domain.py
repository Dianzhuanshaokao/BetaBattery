"""Check that accessible volume and current density use one domain fraction."""

import sys
from types import ModuleType, SimpleNamespace

import numpy as np
import pybamm
import pytest

from configs.cell_specs.lg_mj1_spec import get_base_params_mj1
from cccv_simulation.wetted_domain import (
    ACCESSIBLE_DOMAIN_INPUT,
    SolidLithiumInventory,
    build_joule_mj1_wetted_domain_dfn,
    initialise_wetted_domain_from_state,
    transfer_solid_to_dry_domain,
)
from cccv_simulation.equation_diagnostic import (
    EquationDiagnosticSpec,
    add_external_reservoir_increment,
    audit_differential_physical_state_transfer,
    build_equation_diagnostic_roster,
    transfer_differential_physical_state,
)
from identification_7d.prior import li2025_7d_model_options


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
    import cccv_simulation.wetted_domain as wetted_domain
    import identification_7d.prior as seven_d_parameters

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
    module = ModuleType("cccv_simulation.porosity")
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
    import cccv_simulation.positive_current as positive_current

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


def test_equation_submodel_hook_runs_after_candidates_before_model_build(monkeypatch):
    wetted_domain, events = _install_fake_wetted_builder_for_porosity(monkeypatch)
    import cccv_simulation.positive_current as positive_current

    def replace_positive(model):
        model.submodels["positive primary interface"] = SimpleNamespace(kind="positive")
        events.append("positive-current candidate")

    monkeypatch.setattr(positive_current, "replace_positive_current_submodel", replace_positive)

    def replace_porosity(model):
        model.submodels["porosity"] = SimpleNamespace(kind="material-volume candidate")
        events.append("material-volume candidate")

    _fake_material_porosity_module(monkeypatch, replace_porosity)

    def hook(model):
        assert model.submodels["positive primary interface"].kind == "positive"
        assert model.submodels["porosity"].kind == "material-volume candidate"
        events.append("submodel hook")

    wetted_domain.build_joule_mj1_wetted_domain_dfn(
        positive_current_candidate=True,
        material_volume_porosity_candidate=True,
        submodel_hook=hook,
    )
    assert events.index("positive-current candidate") < events.index("material-volume candidate")
    assert events.index("material-volume candidate") < events.index("submodel hook")
    assert events.index("submodel hook") < events.index("build_model")


def test_domain_handoff_preserves_solid_states_and_maps_liquid_amount():
    from cccv_simulation.state_transfer import cache_physical_state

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
    target.options["probe"] = "different model"
    with pytest.raises(ValueError, match="mechanisms differ"):
        initialise_wetted_domain_from_state(
            target,
            source,
            fraction_before=1,
            fraction_after=0.8,
            liquid_lithium_before_mol=0.005,
            liquid_lithium_after_mol=0.0055,
        )


def _equation_migration_fixture(*, rename_target_last=False, electrolyte_scale=1.0):
    from cccv_simulation.equation_diagnostic import ELECTROLYTE_AMOUNT_STATE_NAME

    sizes = [11] * 13 + [9]
    source_variables = []
    target_variables = []
    source_rhs = {}
    target_rhs = {}
    source_slices = {}
    target_slices = {}
    target_ics = {}
    offsets = []
    start = 0
    for index, size in enumerate(sizes):
        name = (
            ELECTROLYTE_AMOUNT_STATE_NAME
            if index == 9
            else f"diagnostic physical state {index}"
        )
        source_var = pybamm.Variable(name, domain="negative electrode", scale=2.0, reference=3.0)
        target_name = f"renamed diagnostic state {index}" if rename_target_last and index == 13 else name
        target_var = pybamm.Variable(target_name, domain="negative electrode", scale=4.0, reference=-1.0)
        state_slice = slice(start, start + size)
        offsets.append(state_slice)
        source_variables.append(source_var)
        target_variables.append(target_var)
        source_rhs[source_var] = pybamm.Scalar(0)
        target_rhs[target_var] = pybamm.Scalar(0)
        source_slices[source_var] = [state_slice]
        target_slices[target_var] = [state_slice]
        target_ics[target_var] = pybamm.Scalar(0)
        start += size
    algebraic_initial = pybamm.Variable("Electrolyte potential [V]")
    target_ics[algebraic_initial] = pybamm.Scalar(123.0)
    raw = np.linspace(0.01, 0.20, 152, dtype=np.float64)
    mesh = {"negative electrode": SimpleNamespace(nodes=np.arange(11, dtype=np.float64))}
    source_model = SimpleNamespace(
        rhs=source_rhs,
        y_slices=source_slices,
        len_rhs=152,
        mesh=mesh,
        options={"SEI": "source"},
    )
    target_model = SimpleNamespace(
        rhs=target_rhs,
        y_slices=target_slices,
        len_rhs=152,
        mesh={"negative electrode": SimpleNamespace(nodes=np.arange(11, dtype=np.float64))},
        initial_conditions=target_ics,
        options={"SEI": "ec reaction limited"},
    )
    source_solution = SimpleNamespace(
        all_models=[source_model],
        all_ys=[raw.reshape(-1, 1)],
        all_inputs=[{}],
    )
    source_physical = 3.0 + 2.0 * raw
    source_physical[offsets[9]] *= float(electrolyte_scale)
    target_raw = (source_physical + 1.0) / 4.0
    target_solution = SimpleNamespace(
        all_models=[target_model],
        all_ys=[target_raw.reshape(-1, 1)],
        all_inputs=[{}],
    )
    return source_solution, target_model, target_solution


def test_equation_diagnostic_spec_is_immutable_and_tracks_are_fixed():
    spec = EquationDiagnosticSpec(
        track="e1_intermediate_lam",
        candidate_id="e1-probe",
        model_option_overrides={"SEI": "ec reaction limited"},
        allow_outside_registered_7d_prior=True,
    )
    assert spec.development_only is True
    assert spec.requires_cross_option_state_migration is True
    with pytest.raises(TypeError):
        spec.model_option_overrides["SEI"] = "none"
    descriptive = EquationDiagnosticSpec(
        "historical_gr_siox_composite_diagnostic",
        "candidate_gr_siox_composite",
        graphite_volume_stress_mode=None,
    )
    assert descriptive.track.endswith("composite_diagnostic")
    assert descriptive.candidate_id.endswith("composite")
    assert EquationDiagnosticSpec("e2", "no-volume-stress").graphite_volume_stress_mode is None
    assert EquationDiagnosticSpec(
        "e2", "ai2020-volume-stress", graphite_volume_stress_mode="ai2020"
    ).graphite_volume_stress_mode == "ai2020"
    with pytest.raises(ValueError, match="no assembled executable mechanics submodel"):
        EquationDiagnosticSpec(
            "e2_gr_siox_composite",
            "siox-composite-probe",
            graphite_volume_stress_mode="siox_composite",
        )
    for invalid_flag in (1, np.bool_(True)):
        with pytest.raises(TypeError, match="enable_stress_lam_telemetry"):
            EquationDiagnosticSpec(
                "e2", "bad-telemetry-flag", enable_stress_lam_telemetry=invalid_flag
            )

    e1 = build_equation_diagnostic_roster("e1_intermediate_lam")
    e3 = build_equation_diagnostic_roster("e3_mixed_sei_reservoir")
    assert len(e1) == len(e3) == 24
    first = e1[0]
    assert first["seven_d_log10"][4] == -8.0
    assert first["seven_d_log10"][5] == -7.0
    assert first["allow_outside_registered_7d_prior"] is True


def test_extra_external_reservoir_injection_preserves_wetted_and_solid_state():
    from cccv_simulation.dryout_bridge import DryoutBoundary
    from cccv_simulation.wetted_domain_boundary import AccessibleDomainBoundary

    solid = SolidLithiumInventory(0.08, 0.07, 1e-4, 2e-4, 1e-6, 2e-6)
    local = DryoutBoundary(
        pore_volume_m3=4e-6,
        jelly_roll_liquid_volume_m3=4e-6,
        reservoir_volume_m3=3e-7,
        jelly_roll_lithium_mol=0.005,
        jelly_roll_ec_mol=0.002,
        reservoir_lithium_mol=3e-4,
        reservoir_ec_mol=1e-3,
        effective_wetted_fraction=1.0,
    )
    boundary = AccessibleDomainBoundary(0.8, 1e-6, local, solid)
    spec = EquationDiagnosticSpec(
        track="e3_mixed_sei_reservoir",
        candidate_id="reservoir-150ul",
        extra_external_reservoir_ul=150.0,
    )
    updated, audit = add_external_reservoir_increment(boundary, spec)
    assert updated.accessible_fraction == boundary.accessible_fraction
    assert updated.dry_pore_volume_m3 == boundary.dry_pore_volume_m3
    assert updated.dry_solid_increment == boundary.dry_solid_increment
    assert updated.local.jelly_roll_liquid_volume_m3 == boundary.local.jelly_roll_liquid_volume_m3
    assert updated.local.jelly_roll_ec_mol == boundary.local.jelly_roll_ec_mol
    assert updated.local.reservoir_volume_m3 == pytest.approx(4.5e-7)
    assert updated.local.reservoir_lithium_mol == pytest.approx(4.5e-4)
    assert updated.local.reservoir_ec_mol == pytest.approx(1.68115e-3)
    assert audit["added_volume_m3"] == pytest.approx(150e-9)
    assert audit["added_lithium_mol"] == pytest.approx(150e-9 * 1000.0)
    assert audit["added_ec_mol"] == pytest.approx(150e-9 * 4541.0)

    unchanged, zero_audit = add_external_reservoir_increment(
        boundary,
        EquationDiagnosticSpec(
            "e3_mixed_sei_reservoir",
            "reservoir-zero",
            extra_external_reservoir_ul=0.0,
        ),
    )
    assert unchanged is boundary
    assert zero_audit["changed"] is False


def test_equation_option_migration_maps_all_named_physical_differential_fields():
    source, target_model, target_solution = _equation_migration_fixture()
    transfer = transfer_differential_physical_state(source, target_model)
    assert transfer["differential_variable_group_count"] == 14
    assert transfer["differential_state_count"] == 152
    assert transfer["algebraic_initial_condition_names"] == ["Electrolyte potential [V]"]
    for variable in target_model.initial_conditions:
        actual = np.asarray(target_model.initial_conditions[variable].evaluate(), dtype=np.float64).reshape(-1)
        if variable.name not in transfer["expected_physical_values"]:
            assert actual.tolist() == [123.0]
            continue
        expected = transfer["expected_physical_values"][variable.name]
        np.testing.assert_allclose(actual, expected)
    audit = audit_differential_physical_state_transfer(
        source, target_solution, transfer["expected_physical_values"]
    )
    assert audit["status"] == "verified"
    assert audit["maximum_physical_field_error"] == pytest.approx(0.0)
    assert audit["differential_variable_group_count"] == 14
    assert audit["differential_state_count"] == 152
    assert all(item["exact_match"] for item in audit["mesh_checks"])


def test_equation_option_migration_rejects_renamed_differential_state():
    source, target_model, _ = _equation_migration_fixture(rename_target_last=True)
    with pytest.raises(ValueError, match="variable names"):
        transfer_differential_physical_state(source, target_model)


def test_equation_state_migration_resolves_mesh_from_discretisation():
    from cccv_simulation.equation_diagnostic import _mesh_coordinates, _state_model_mesh

    mesh = {"negative electrode": SimpleNamespace(nodes=np.arange(2, dtype=np.float64))}
    model = SimpleNamespace(
        mesh=None,
        symbol_processor=SimpleNamespace(
            discretisation=SimpleNamespace(mesh=mesh)
        ),
    )
    assert _state_model_mesh(model) is mesh

    class MembershipBlindMesh:
        def __contains__(self, _key):
            return False

        def __getitem__(self, key):
            if key != "negative electrode":
                raise KeyError(key)
            return SimpleNamespace(nodes=np.asarray([0.0, 0.5, 1.0]))

    coordinates = _mesh_coordinates(MembershipBlindMesh(), "negative electrode")
    np.testing.assert_array_equal(coordinates, np.asarray([0.0, 0.5, 1.0]))


def test_equation_candidate_rebind_checks_mass_volume_and_preserves_lam(monkeypatch):
    import cccv_simulation.endpoint_initial_state as endpoint
    from cccv_simulation.dryout_bridge import DryoutBoundary
    from cccv_simulation.wetted_domain_boundary import AccessibleDomainBoundary
    from cccv_simulation.wetted_domain_forward import WettedDomainHandoff

    source, target_model, target_solution = _equation_migration_fixture(
        electrolyte_scale=1.125,
    )
    source.all_inputs[-1][ACCESSIBLE_DOMAIN_INPUT] = 0.9
    solid = SolidLithiumInventory(0.08, 0.07, 1e-4, 2e-4, 1e-6, 2e-6)
    local = DryoutBoundary(
        pore_volume_m3=4e-6,
        jelly_roll_liquid_volume_m3=4e-6,
        reservoir_volume_m3=3e-7,
        jelly_roll_lithium_mol=0.005,
        jelly_roll_ec_mol=0.002,
        reservoir_lithium_mol=3e-4,
        reservoir_ec_mol=1e-3,
        effective_wetted_fraction=1.0,
    )
    boundary = AccessibleDomainBoundary(0.8, 1e-6, local, solid)
    handoff = WettedDomainHandoff(0.9, 0.8, 0.005, 0.005, 4e-6, solid)
    source_option_model = SimpleNamespace(
        rhs=source.all_models[0].rhs,
        y_slices=source.all_models[0].y_slices,
        len_rhs=152,
        mesh=source.all_models[0].mesh,
        options={"SEI": "source"},
        initial_conditions={
            variable: pybamm.Scalar(0)
            for variable in source.all_models[0].rhs
        },
    )
    source_option_pore = 4e-6 + 1.8054158310871072e-9
    option_delta = 5e-12
    target_pore = [source_option_pore + option_delta]
    candidate_forward = SimpleNamespace(
        model=target_model,
        parameter_values={},
        solver=object(),
        var_pts={"x_n": 1},
        amount_tolerance_mol=2e-9,
        volume_tolerance_m3=1e-11,
        positive_current_candidate=True,
        material_volume_porosity_candidate=True,
        equation_diagnostic=EquationDiagnosticSpec(
            "e3_mixed_sei_reservoir",
            "split-pore-audit",
            model_option_overrides={"SEI": "ec reaction limited"},
        ),
        metal_porosity_lambda=1.0,
        metal_porosity_reference_profile=None,
    )
    import cccv_simulation.wetted_domain as wetted_domain
    monkeypatch.setattr(wetted_domain, "build_joule_mj1_wetted_domain_dfn", lambda **kwargs: source_option_model)
    monkeypatch.setattr(
        endpoint,
        "build_consistent_endpoint_solution",
        lambda model, **kwargs: target_solution,
    )

    def evaluate(model, *args, **kwargs):
        pore = source_option_pore if model is source_option_model else target_pore[0]
        return {
            "accessible_pore_volume_m3": pore,
            "electrolyte_lithium_mol": 0.005,
            "solid_lithium_mol": {
                field: getattr(solid, field)
                for field in solid.__dataclass_fields__
            },
        }

    monkeypatch.setattr(
        endpoint,
        "evaluate_wetted_initial_state",
        evaluate,
    )
    new_boundary, new_handoff, report, new_state = (
        endpoint._rebind_engine_handoff_to_equation_diagnostic_candidate(
            boundary,
            handoff,
            candidate_forward=candidate_forward,
            source_solution=source,
            mechanical_lam_increment_mol=0.125,
        )
    )
    assert new_boundary.local.pore_volume_m3 == pytest.approx(target_pore[0])
    assert new_boundary.local.jelly_roll_ec_mol == local.jelly_roll_ec_mol
    assert new_boundary.local.reservoir_lithium_mol == local.reservoir_lithium_mol
    assert new_handoff.target_solid_lithium == solid
    assert new_handoff.source_fraction == new_handoff.target_fraction == 0.8
    assert new_handoff.source_liquid_lithium_mol == new_handoff.target_liquid_lithium_mol == pytest.approx(0.005)
    assert new_state is target_solution
    audit = report["candidate_initial_state_audit"]
    assert audit["parameter_switch_pore_delta_m3"] == pytest.approx(source_option_pore - 4e-6)
    assert audit["option_migration_pore_delta_m3"] == pytest.approx(option_delta)
    assert audit["option_migration_pore_delta_within_tolerance"] is True
    assert audit["parameter_switch_jelly_roll_liquid_volume_delta_m3"] == pytest.approx(
        source_option_pore - 4e-6
    )
    assert audit["dry_pore_volume_preserved"] is True
    assert audit["electrolyte_lithium_delta_mol"] == pytest.approx(0.0)
    assert audit["mechanical_lam_increment_mol_before"] == audit["mechanical_lam_increment_mol_after"] == 0.125
    assert report["differential_field_transfer"]["post_consistency_audit"]["differential_state_count"] == 152
    target_pore[0] = source_option_pore + 2e-11
    with pytest.raises(ValueError, match="option-migration pore-volume residual exceeds"):
        endpoint._rebind_engine_handoff_to_equation_diagnostic_candidate(
            boundary,
            handoff,
            candidate_forward=candidate_forward,
            source_solution=source,
            mechanical_lam_increment_mol=0.125,
        )


@pytest.mark.parametrize("sei_option", ["ec reaction limited", "VonKolzenberg2020"])
def test_equation_model_factory_preserves_11d_state_layout_and_crack_sei(sei_option):
    model = build_joule_mj1_wetted_domain_dfn(
        positive_current_candidate=True,
        material_volume_porosity_candidate=True,
        model_option_overrides={"SEI": sei_option},
    )
    assert model.options["SEI"][0] == sei_option
    assert model.options["SEI on cracks"][0] == "true"
    assert len(model.rhs) == 14
    assert len(model.algebraic) == 4
