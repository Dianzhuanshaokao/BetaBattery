"""Toy-symbol checks; never construct or evaluate a real DFN."""

from types import SimpleNamespace

import numpy as np
import pybamm
import pytest

from cccv_simulation.porosity import (
    MaterialVolumePorosity,
    extract_metal_porosity_reference_profile,
    replace_material_volume_porosity_submodel,
)
from identification_7d.prior import li2025_7d_model_options


@pytest.fixture(autouse=True)
def forbid_dfn(monkeypatch):
    monkeypatch.setattr(pybamm.lithium_ion, "DFN", lambda *a, **k: pytest.fail("real DFN forbidden"))
    monkeypatch.setattr(pybamm, "Simulation", lambda *a, **k: pytest.fail("real Simulation forbidden"))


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
    report = root / "results/7d-degradation-priors/cell_1_wetted_domain/nominal_rpt_nonlinear_probe/dfn_expression_audit/ocp_candidate/rpt_probe/positive_current_tail/39872/summary.json"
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
    from cccv_simulation import wetted_domain as factory
    from cccv_simulation.porosity import audit_material_volume_porosity_graphs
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
    from cccv_simulation import wetted_domain as factory
    from cccv_simulation.porosity import audit_material_volume_porosity_graphs
    monkeypatch.setattr(factory, 'build_joule_mj1_wetted_domain_dfn',
        lambda **kw: toy_graph(kw['material_volume_porosity_candidate'],
            drift if kw['material_volume_porosity_candidate'] else None))
    with pytest.raises(ValueError, match='differ'):
        audit_material_volume_porosity_graphs()


def test_graph_audit_stops_on_first_factory_exception(monkeypatch):
    from cccv_simulation import wetted_domain as factory
    from cccv_simulation.porosity import audit_material_volume_porosity_graphs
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


def _initial_audit_fixture_values(offset=0.0):
    return {
        "solid_lithium_mol": {
            "negative_particles_mol": 2.0 + offset,
            "positive_particles_mol": 3.0 + offset,
            "planar_sei_mol": 0.2 + offset,
            "crack_sei_mol": 0.1 + offset,
            "plated_mol": 0.03 + offset,
            "dead_mol": 0.04 + offset,
        },
        "electrolyte_lithium_mol": 10.1 + offset,
        "accessible_pore_volume_m3": 2.0e-5 + offset * 1.0e-6,
        "fraction": 1.0,
        "ode_or_algebraic_solver_executed": False,
    }


def _call_initial_state_audit(monkeypatch, *, material_values=None, native_values=None):
    from cccv_simulation import (
        ageing_forward as joule_mj1_7d_forward,
        wetted_domain as joule_mj1_wetted_domain,
        wetted_domain_forward as joule_mj1_wetted_domain_forward,
    )
    from cccv_simulation.porosity import audit_material_volume_porosity_initial_state

    # The fake-model tests exercise the scoped backport without asserting the
    # installed PyBaMM version's scientific behavior.
    monkeypatch.setattr(pybamm, "__version__", "26.4.3")

    parameter_values = {"sentinel": object()}
    parameter_snapshot = dict(parameter_values)
    solver = object()
    var_pts = {"x_n": 2}
    var_pts_snapshot = dict(var_pts)
    boundary = SimpleNamespace(
        accessible_fraction=1.0,
        local=SimpleNamespace(jelly_roll_lithium_mol=10.0, pore_volume_m3=2.1e-5),
    )
    boundary_snapshot = (boundary.accessible_fraction,
        boundary.local.jelly_roll_lithium_mol, boundary.local.pore_volume_m3)
    factory_calls, wire_calls, evaluations, progress = [], [], [], []

    def factory(**kwargs):
        factory_calls.append(kwargs)
        return SimpleNamespace(initial_conditions={}, variant=kwargs["material_volume_porosity_candidate"])

    monkeypatch.setattr(joule_mj1_wetted_domain, "build_joule_mj1_wetted_domain_dfn", factory)

    def fake_wire(adapter):
        wire_calls.append(adapter)
        adapter.model.dead_lithium_wired = True
        return 0.0

    monkeypatch.setattr(joule_mj1_7d_forward.JouleMj1SevenDForward,
        "_wire_explicit_dead_lithium_state", fake_wire)

    chosen = {
        "native": native_values or _initial_audit_fixture_values(),
        "material": material_values or _initial_audit_fixture_values(0.2),
    }

    def evaluator(model, supplied_parameters, supplied_solver, supplied_var_pts, *, fraction, **runtime_kwargs):
        assert isinstance(runtime_kwargs.get("runtime_cache"), object) and runtime_kwargs.get("runtime_context_key")
        evaluations.append((model, supplied_parameters, supplied_solver, supplied_var_pts, fraction))
        assert model.dead_lithium_wired is True
        return chosen["material" if model.variant else "native"]

    monkeypatch.setattr(joule_mj1_wetted_domain_forward, "evaluate_wetted_initial_state", evaluator)
    report = audit_material_volume_porosity_initial_state(
        parameter_values=parameter_values, solver=solver, var_pts=var_pts,
        boundary=boundary, amount_tolerance_mol=0.4, volume_tolerance_m3=2e-6,
        publish_progress=progress.append,
    )
    assert parameter_values == parameter_snapshot
    assert var_pts == var_pts_snapshot
    assert boundary_snapshot == (boundary.accessible_fraction,
        boundary.local.jelly_roll_lithium_mol, boundary.local.pore_volume_m3)
    assert all(call[1] is parameter_values and call[2] is solver and call[3] is var_pts
        and call[4] == 1.0 for call in evaluations)
    assert len(wire_calls) == len(factory_calls) == len(evaluations) == 2
    assert all(adapter.parameter_values is parameter_values for adapter in wire_calls)
    assert all(adapter.pybamm is pybamm for adapter in wire_calls)
    assert factory_calls == [
        {"positive_current_candidate": True, "material_volume_porosity_candidate": False},
        {"positive_current_candidate": True, "material_volume_porosity_candidate": True},
    ]
    return report, factory_calls, wire_calls, evaluations, progress


def test_initial_state_audit_uses_two_fake_variants_and_reports_without_mutation(monkeypatch):
    report, _, _, _, progress = _call_initial_state_audit(monkeypatch)

    assert report["factory_calls"] == report["initial_evaluations"] == report["simulation_builds"] == 2
    assert report["operations"] == {
        "ic_solves": 0, "integrations": 0, "pickle_reads": 0, "training": 0,
    }
    assert report["models"]["native"]["initial_state"]["electrolyte_lithium_mol"] == pytest.approx(10.1)
    assert report["models"]["material"]["initial_state"]["accessible_pore_volume_m3"] == pytest.approx(2.02e-5)
    assert report["differences"]["material_minus_native"]["electrolyte_lithium_mol"] == pytest.approx(0.2)
    assert report["models"]["native"]["boundary_comparison"]["original_boundary_gate_passed"] is True
    assert report["models"]["material"]["boundary_comparison"]["original_boundary_gate_passed"] is True
    assert report["standard_parameter_audit_dfns_included"] is False
    assert report["differences"]["material_minus_native"]["solid_lithium_mol"] == {
        name: pytest.approx(0.2)
        for name in _initial_audit_fixture_values()["solid_lithium_mol"]
    }
    assert not {
        "accepted_for_continuation", "continuation_solution", "final_boundary", "final_handoff",
    }.intersection(report)
    assert [event["event"] for event in progress] == [
        "model_build_started", "model_build_completed",
        "initial_evaluation_started", "initial_evaluation_completed",
        "model_build_started", "model_build_completed",
        "initial_evaluation_started", "initial_evaluation_completed",
    ]
    import json
    json.dumps(report, allow_nan=False)


def test_initial_state_audit_reports_failed_original_gate_without_rejecting(monkeypatch):
    report, *_ = _call_initial_state_audit(
        monkeypatch,
        material_values={**_initial_audit_fixture_values(0.7), "accessible_pore_volume_m3": 2.5e-5},
    )

    comparison = report["models"]["material"]["boundary_comparison"]
    assert comparison["original_boundary_gate_passed"] is False
    assert comparison["electrolyte_lithium_delta_mol"] == pytest.approx(0.8)
    assert comparison["pore_volume_delta_m3"] == pytest.approx(4.0e-6)
    assert report["models"]["native"]["boundary_comparison"]["original_boundary_gate_passed"] is True


@pytest.mark.parametrize("failure", ["factory", "evaluation"])
def test_initial_state_audit_stops_at_first_failure(monkeypatch, failure):
    from cccv_simulation import (
        ageing_forward as joule_mj1_7d_forward,
        wetted_domain as joule_mj1_wetted_domain,
        wetted_domain_forward as joule_mj1_wetted_domain_forward,
    )
    from cccv_simulation.porosity import audit_material_volume_porosity_initial_state

    monkeypatch.setattr(pybamm, "__version__", "26.4.3")

    factory_calls, evaluation_calls = [], []
    if failure == "factory":
        def fail_factory(**kwargs):
            factory_calls.append(kwargs)
            raise RuntimeError("factory stopped")
        monkeypatch.setattr(joule_mj1_wetted_domain, "build_joule_mj1_wetted_domain_dfn", fail_factory)
    else:
        def factory(**kwargs):
            factory_calls.append(kwargs)
            return SimpleNamespace(initial_conditions={}, variant=kwargs["material_volume_porosity_candidate"])
        monkeypatch.setattr(joule_mj1_wetted_domain, "build_joule_mj1_wetted_domain_dfn",
            factory)
        monkeypatch.setattr(joule_mj1_7d_forward.JouleMj1SevenDForward,
            "_wire_explicit_dead_lithium_state", lambda adapter: None)
        def fail_evaluation(*args, **kwargs):
            evaluation_calls.append(kwargs)
            raise RuntimeError("evaluation stopped")
        monkeypatch.setattr(joule_mj1_wetted_domain_forward, "evaluate_wetted_initial_state", fail_evaluation)

    with pytest.raises(RuntimeError, match=failure + " stopped"):
        audit_material_volume_porosity_initial_state(
            parameter_values={}, solver=object(), var_pts={},
            boundary=SimpleNamespace(accessible_fraction=1.0,
                local=SimpleNamespace(jelly_roll_lithium_mol=1.0, pore_volume_m3=1.0)),
            amount_tolerance_mol=1.0, volume_tolerance_m3=1.0,
        )
    assert len(factory_calls) == 1
    assert len(evaluation_calls) == (1 if failure == "evaluation" else 0)


def test_default_lambda_one_matches_production_symbolic_expression():
    param, options, fields = fixture_fields()
    baseline = MaterialVolumePorosity(param, options, x_average=False)
    explicit = MaterialVolumePorosity(
        param,
        options,
        x_average=False,
        metal_porosity_lambda=1.0,
        metal_porosity_reference_profile=None,
    )
    vars_base = baseline.get_coupled_variables(fields)
    vars_exp = explicit.get_coupled_variables(fields)
    for key in (
        "Negative electrode porosity",
        "Positive electrode porosity",
        "Separator porosity",
    ):
        assert str(vars_base[key]) == str(vars_exp[key])


@pytest.mark.parametrize(
    "bad_lambda",
    [True, False, np.bool_(True), float("nan"), float("inf"), -0.1, 1.1, "0.5"],
)
def test_invalid_metal_porosity_lambda_is_rejected(bad_lambda):
    param, options, _ = fixture_fields()
    with pytest.raises((TypeError, ValueError)):
        MaterialVolumePorosity(
            param,
            options,
            x_average=False,
            metal_porosity_lambda=bad_lambda,
            metal_porosity_reference_profile=np.zeros(2),
        )


def test_lambda_below_one_requires_reference_profile():
    param, options, _ = fixture_fields()
    with pytest.raises(ValueError, match="metal_porosity_reference_profile is required"):
        MaterialVolumePorosity(
            param, options, x_average=False, metal_porosity_lambda=0.0
        )


@pytest.mark.parametrize(
    "bad_profile",
    [
        "bad",
        {"a": 1.0},
        [True, False],
        [],
        [[0.0, 0.0]],
        [0.0, float("nan")],
        [0.0, float("inf")],
        [0.0, -1e-12],
    ],
)
def test_invalid_reference_profile_is_rejected(bad_profile):
    param, options, _ = fixture_fields()
    with pytest.raises((TypeError, ValueError)):
        MaterialVolumePorosity(
            param,
            options,
            x_average=False,
            metal_porosity_lambda=0.0,
            metal_porosity_reference_profile=bad_profile,
        )


def test_reference_profile_length_mismatch_is_rejected_on_toy_fields():
    param, options, fields = fixture_fields()
    submodel = MaterialVolumePorosity(
        param,
        options,
        x_average=False,
        metal_porosity_lambda=0.0,
        metal_porosity_reference_profile=[0.0, 0.0, 0.0],
    )
    with pytest.raises(ValueError, match="length 3 does not match"):
        submodel.get_coupled_variables(fields)


def test_metal_porosity_decoupling_preserves_handoff_continuity_and_scales_increment():
    param0, options0, fields0 = fixture_fields(after=False)
    param1, options1, fields1 = fixture_fields(after=True)
    # Keep planar and crack SEI fixed across the step so only metal changes.
    for key in (
        "Negative electrode surface area to volume ratio [m-1]",
        "Negative SEI thickness [m]",
        "Negative SEI on cracks thickness [m]",
        "Negative electrode roughness ratio",
    ):
        fields1[key] = fields0[key]

    c_pl0 = values(fields0["Negative lithium plating concentration [mol.m-3]"])
    c_dead0 = values(fields0["Negative dead lithium concentration [mol.m-3]"])
    v_m_ref = 1.3e-5 * (c_pl0 + c_dead0)

    c_pl1 = values(fields1["Negative lithium plating concentration [mol.m-3]"])
    c_dead1 = values(fields1["Negative dead lithium concentration [mol.m-3]"])
    delta_v_m = 1.3e-5 * ((c_pl1 + c_dead1) - (c_pl0 + c_dead0))

    eps0_lam1 = values(
        MaterialVolumePorosity(param0, options0, metal_porosity_lambda=1.0)
        .get_coupled_variables(fields0)["Negative electrode porosity"]
    )
    eps0_lam0 = values(
        MaterialVolumePorosity(
            param0,
            options0,
            metal_porosity_lambda=0.0,
            metal_porosity_reference_profile=v_m_ref,
        ).get_coupled_variables(fields0)["Negative electrode porosity"]
    )
    np.testing.assert_allclose(eps0_lam0, eps0_lam1, atol=1e-16, rtol=0)

    eps1_lam0 = values(
        MaterialVolumePorosity(
            param1,
            options1,
            metal_porosity_lambda=0.0,
            metal_porosity_reference_profile=v_m_ref,
        ).get_coupled_variables(fields1)["Negative electrode porosity"]
    )
    eps1_lam05 = values(
        MaterialVolumePorosity(
            param1,
            options1,
            metal_porosity_lambda=0.5,
            metal_porosity_reference_profile=v_m_ref,
        ).get_coupled_variables(fields1)["Negative electrode porosity"]
    )
    np.testing.assert_allclose(eps1_lam0, eps0_lam0, atol=1e-16, rtol=0)
    np.testing.assert_allclose(eps1_lam05, eps0_lam0 - 0.5 * delta_v_m, atol=1e-16, rtol=0)


def test_replace_passes_metal_porosity_decoupling_options_on_unbuilt_model():
    param, options, _ = fixture_fields()
    model = pybamm.BaseModel()
    model._built = False
    model.options, model.param = options, param
    model.submodels = {
        "porosity": pybamm.porosity.ReactionDriven(param, options, x_average=False)
    }
    ref = np.array([1e-4, 2e-4])
    replacement = replace_material_volume_porosity_submodel(
        model,
        metal_porosity_lambda=0.25,
        metal_porosity_reference_profile=ref,
    )
    assert replacement.metal_porosity_lambda == 0.25
    np.testing.assert_array_equal(replacement.metal_porosity_reference_profile, ref)
    assert replacement.metal_porosity_reference_profile.flags.writeable is False


def test_extract_metal_porosity_reference_profile_rejects_non_solution():
    with pytest.raises(TypeError, match="nonempty PyBaMM Solution"):
        extract_metal_porosity_reference_profile(object())
    with pytest.raises(TypeError, match="nonempty PyBaMM Solution"):
        extract_metal_porosity_reference_profile(pybamm.EmptySolution())
