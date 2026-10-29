"""Toy-symbol checks; never construct or evaluate a real DFN."""

from types import SimpleNamespace

import numpy as np
import pybamm
import pytest

from degradation.joule_mj1_porosity import (
    MaterialVolumePorosity,
    replace_material_volume_porosity_submodel,
)
from degradation.li2025_7d_parameters import li2025_7d_model_options


@pytest.fixture(autouse=True)
def forbid_dfn(monkeypatch):
    monkeypatch.setattr(pybamm.lithium_ion, "DFN", lambda *a, **k: pytest.fail("real DFN forbidden"))


def fixture_fields(*, area_ratio=(0.99, 0.98), after=False, no_reactions=False):
    opts = li2025_7d_model_options()
    if no_reactions:
        opts.update({"SEI": "none", "SEI on cracks": "false", "lithium plating": "none"})
    options = pybamm.BatteryModelOptions(opts)
    fields = {}
    domains = {}
    for domain, eps, a_typ in [("negative", .27, 2e5), ("separator", .393, 1), ("positive", .36, 3e5)]:
        def vec(values):
            return pybamm.Vector(np.asarray(values, dtype=float).reshape(-1, 1), domain=f"{domain} electrode" if domain != "separator" else domain)
        domains[domain] = SimpleNamespace(epsilon_init=vec([eps, eps]),
            prim=SimpleNamespace(a_typ=pybamm.Scalar(a_typ), L_sei_0=pybamm.Scalar(5e-9)))
        if domain == "separator":
            continue
        enabled = domain == "negative" and not no_reactions
        a = np.asarray(area_ratio) * a_typ if enabled else np.ones(2) * a_typ
        if after and enabled:
            a = a * np.array([.999, .998])
        sei = np.array([1.2e-8, 1.5e-8]) if enabled else np.zeros(2)
        crack = np.array([2e-9, 3e-9]) if enabled else np.zeros(2)
        roughness = np.array([1.2, 1.5]) if enabled else np.ones(2)
        plated = np.array([50., 20.]) if enabled else np.zeros(2)
        dead = np.array([1., 2.]) if enabled else np.zeros(2)
        if after and enabled:
            sei *= 1.1
            crack *= 1.2
            plated *= .2
            dead += .1
        prefix = domain.capitalize()
        for name, values in {
            "electrode surface area to volume ratio [m-1]": a,
            "SEI thickness [m]": sei,
            "SEI on cracks thickness [m]": crack,
            "electrode roughness ratio": roughness,
            "lithium plating concentration [mol.m-3]": plated,
            "dead lithium concentration [mol.m-3]": dead,
            "lithium plating thickness [m]": plated * 1.3e-5 / a_typ,
            "dead lithium thickness [m]": dead * 1.3e-5 / a_typ,
        }.items():
            fields[f"{prefix} {name}"] = vec(values)
    param = SimpleNamespace(domain_params=domains, V_bar_Li=pybamm.Scalar(1.3e-5))
    return param, options, fields


def values(symbol):
    # Substitute the native submodel's one reference Parameter in a toy symbol;
    # this is not processing a DFN or loading a scientific parameter bundle.
    toy = pybamm.ParameterValues({"Initial SEI thickness [m]": 5e-9})
    return np.asarray(toy.process_symbol(symbol).evaluate()).reshape(-1)


def candidate_and_native(*, area_ratio=(.99, .98), after=False, no_reactions=False):
    param, options, fields = fixture_fields(area_ratio=area_ratio, after=after, no_reactions=no_reactions)
    candidate = MaterialVolumePorosity(param, options, x_average=False)
    native = pybamm.porosity.ReactionDriven(param, options, x_average=False)
    return candidate, candidate.get_coupled_variables(fields), native.get_coupled_variables(fields), fields


def test_constant_reference_area_reduces_to_native_relation():
    _, new, old, _ = candidate_and_native(area_ratio=(1., 1.))
    for domain in ["Negative electrode", "Positive electrode", "Separator"]:
        np.testing.assert_allclose(values(new[f"{domain} porosity"]), values(old[f"{domain} porosity"]), atol=1e-16, rtol=0)


def test_no_reactions_preserves_reference_porosity():
    _, new, _, _ = candidate_and_native(no_reactions=True)
    for domain, expected in [("Negative electrode", .27), ("Positive electrode", .36), ("Separator", .393)]:
        np.testing.assert_array_equal(values(new[f"{domain} porosity"]), [expected, expected])


def test_nonuniform_material_volume_matches_independent_inventory_increment():
    _, before, _, fields0 = candidate_and_native()
    _, after, _, fields1 = candidate_and_native(after=True)
    weights = np.array([.3, .7])
    volume = .076 * 85e-6 * .985
    sei_molar_volume, lithium_molar_volume, z_sei = 5e-5, 1.3e-5, 2
    def inventories(fields):
        a = values(fields["Negative electrode surface area to volume ratio [m-1]"])
        sei = values(fields["Negative SEI thickness [m]"])
        crack = values(fields["Negative SEI on cracks thickness [m]"])
        rough = values(fields["Negative electrode roughness ratio"])
        metal = values(fields["Negative lithium plating concentration [mol.m-3]"]) + values(fields["Negative dead lithium concentration [mol.m-3]"])
        return np.array([volume * weights @ (a * sei) * z_sei / sei_molar_volume,
            volume * weights @ (a * crack * (rough - 1)) * z_sei / sei_molar_volume,
            volume * weights @ metal])
    dn = inventories(fields1) - inventories(fields0)
    stock_delta_m3 = dn @ np.array([sei_molar_volume / z_sei, sei_molar_volume / z_sei, lithium_molar_volume])
    pore_loss_m3 = volume * weights @ (values(before["Negative electrode porosity"]) - values(after["Negative electrode porosity"]))
    assert pore_loss_m3 == pytest.approx(stock_delta_m3, abs=1e-20, rel=0)
    a = values(fields1["Negative electrode surface area to volume ratio [m-1]"])
    thickness = values(fields1["Negative SEI thickness [m]"])
    assert weights @ (a * thickness) != pytest.approx((weights @ a) * (weights @ thickness), rel=1e-6)


def test_material_candidate_shift_has_explicit_initial_reference_and_metal_terms():
    _, new, old, fields = candidate_and_native()
    a = values(fields["Negative electrode surface area to volume ratio [m-1]"])
    metal = values(fields["Negative lithium plating concentration [mol.m-3]"]) + values(fields["Negative dead lithium concentration [mol.m-3]"])
    expected = (2e5 - a) * 5e-9 + (a / 2e5 - 1) * 1.3e-5 * metal
    np.testing.assert_allclose(values(new["Negative electrode porosity"]) - values(old["Negative electrode porosity"]), expected, atol=1e-16, rtol=0)


def test_submodel_adds_no_state_equations_and_retains_native_porosity_events():
    candidate, new, _, _ = candidate_and_native()
    assert candidate.rhs == candidate.algebraic == candidate.initial_conditions == {}
    candidate.add_events_from(new)
    assert {event.name for event in candidate.events} == {
        "Zero positive electrode porosity cut-off", "Max positive electrode porosity cut-off",
        "Zero negative electrode porosity cut-off", "Max negative electrode porosity cut-off",
    }


def test_replace_changes_only_porosity_on_an_unbuilt_toy_model():
    param, options, _ = fixture_fields()
    model = pybamm.BaseModel()
    model._built = False
    model.options, model.param = options, param
    old = pybamm.porosity.ReactionDriven(param, options, x_average=False)
    other = object()
    model.submodels = {"porosity": old, "unrelated": other}
    equations = (model.rhs, model.algebraic, model.initial_conditions)
    replacement = replace_material_volume_porosity_submodel(model)
    assert isinstance(replacement, MaterialVolumePorosity)
    assert model.submodels["porosity"] is replacement
    assert model.submodels["unrelated"] is other
    assert all(before is after for before, after in zip(
        equations, (model.rhs, model.algebraic, model.initial_conditions)))
    model._built = True
    with pytest.raises(ValueError):
        replace_material_volume_porosity_submodel(model)


def test_saved_endpoint_algebra_shows_old_handoff_is_not_automatically_compatible():
    from pathlib import Path
    import json
    root = Path(__file__).resolve().parents[1]
    report = root / "results/degradation_priors/cell_1_wetted_domain/nominal_rpt_nonlinear_probe/dfn_expression_audit/ocp_candidate/rpt_probe/positive_current_tail/39872/summary.json"
    endpoints = json.loads(report.read_text())["volume_diagnostic"]["endpoint_values"]
    reference = endpoints["negative_planar_sei_initial_reference_m3"][0]
    fixed_reference = reference / endpoints["negative_a_k_over_a_typ_mean"][0]
    shift = fixed_reference - reference - (endpoints["negative_plated_dead_inventory_volume_m3"][0] - endpoints["negative_plated_dead_displacement_m3"][0])
    assert shift == pytest.approx(1.3520514267066785e-11, rel=1e-12)
    assert abs(shift) > 1e-11


def test_candidate_scope_rejects_multiphase():
    param, _, _ = fixture_fields()
    options = li2025_7d_model_options()
    options["particle phases"] = ("2", "1")
    options = pybamm.BatteryModelOptions(options)
    with pytest.raises(ValueError, match="single"):
        MaterialVolumePorosity(param, options, x_average=False)


def toy_graph(material=False, drift=None):
    model = pybamm.BaseModel()
    x = pybamm.Variable('x', scale=2, reference=1)
    if drift == 'state':
        x = pybamm.Variable('other x', scale=2, reference=1)
    p = pybamm.Parameter('p' if drift != 'parameter' else 'other p')
    model.rhs = {x: -p * x}
    model.initial_conditions = {x: pybamm.Scalar(1)}
    model.variables = {'Negative electrode porosity': p - (2 if material else 1) * x}
    model.submodels = {'porosity': SimpleNamespace() if material else object(),
        'other': object() if drift != 'submodel' else SimpleNamespace()}
    return model


def test_graph_audit_builds_each_variant_once_without_evaluation(monkeypatch):
    from degradation import joule_mj1_wetted_domain as factory
    from degradation.joule_mj1_porosity import audit_material_volume_porosity_graphs
    calls, progress = [], []
    def builder(**kwargs):
        calls.append(kwargs)
        return toy_graph(kwargs['material_volume_porosity_candidate'])
    monkeypatch.setattr(factory, 'build_joule_mj1_wetted_domain_dfn', builder)
    report = audit_material_volume_porosity_graphs(publish_progress=progress.append)
    assert calls == [dict(positive_current_candidate=True, material_volume_porosity_candidate=False),
        dict(positive_current_candidate=True, material_volume_porosity_candidate=True)]
    assert report['actual_factory_calls'] == 2
    assert all(count == 0 for count in report['operations'].values())
    for field in ['state_symbols_match', 'parameter_keys_match', 'other_submodel_classes_match', 'porosity_expression_changed']:
        assert report[field] is True
    assert [row['event'] for row in progress] == ['model_build_started', 'model_build_completed'] * 2
    import json
    json.dumps(report, allow_nan=False)


@pytest.mark.parametrize('drift', ['state', 'parameter', 'submodel'])
def test_graph_audit_rejects_unexpected_drift(monkeypatch, drift):
    from degradation import joule_mj1_wetted_domain as factory
    from degradation.joule_mj1_porosity import audit_material_volume_porosity_graphs
    monkeypatch.setattr(factory, 'build_joule_mj1_wetted_domain_dfn',
        lambda **kw: toy_graph(kw['material_volume_porosity_candidate'],
            drift if kw['material_volume_porosity_candidate'] else None))
    with pytest.raises(ValueError, match='differ'):
        audit_material_volume_porosity_graphs()


def test_graph_audit_stops_on_first_factory_exception(monkeypatch):
    from degradation import joule_mj1_wetted_domain as factory
    from degradation.joule_mj1_porosity import audit_material_volume_porosity_graphs
    calls = []
    def fail(**kwargs):
        calls.append(kwargs)
        raise RuntimeError('first build failed')
    monkeypatch.setattr(factory, 'build_joule_mj1_wetted_domain_dfn', fail)
    with pytest.raises(RuntimeError, match='first build failed'):
        audit_material_volume_porosity_graphs()
    assert len(calls) == 1


def test_symbolic_area_derivative_excludes_metal_and_fixed_initial_reference():
    param, options, fields = fixture_fields()
    area = pybamm.InputParameter('toy area')
    fields['Negative electrode surface area to volume ratio [m-1]'] = area
    expression = MaterialVolumePorosity(param, options).get_coupled_variables(fields)['Negative electrode porosity']
    derivative = np.asarray(expression.diff(area).evaluate(inputs={'toy area': 2e5})).reshape(-1)
    expected = -values(fields['Negative SEI thickness [m]']) - values(fields['Negative SEI on cracks thickness [m]']) * (values(fields['Negative electrode roughness ratio']) - 1)
    np.testing.assert_allclose(derivative, expected, atol=1e-23, rtol=0)
