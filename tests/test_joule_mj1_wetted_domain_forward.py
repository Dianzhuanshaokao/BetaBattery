"""Verify pore scope conversion without scaling Li amounts twice."""

from copy import deepcopy
from dataclasses import replace
import sys
from types import ModuleType
from types import SimpleNamespace

import numpy as np
import pytest

from cccv_simulation.wetted_domain import SolidLithiumInventory
from cccv_simulation.wetted_domain_forward import (
    JouleMj1WettedDomainForward, WettedDomainHandoff, scope_wetted_domain_observables,
)
from cccv_simulation.dryout_bridge import DryoutBoundary
from cccv_simulation.wetted_domain_boundary import AccessibleDomainBoundary


@pytest.mark.parametrize("capture_context", [False, True])
def test_wetted_runner_forwards_optional_solver_progress_without_solving(monkeypatch, capture_context):
    import cccv_simulation.wetted_domain_forward as module
    from cccv_simulation.ageing_forward import JouleMj1SevenDForward
    solid = SolidLithiumInventory(.08, .07, 1e-4, 2e-4, 1e-6, 2e-6)
    handoff = WettedDomainHandoff(1, 1, .005, .005, 4e-6, solid)
    calls = []
    monkeypatch.setattr(JouleMj1SevenDForward, "__init__", lambda self, **kwargs: calls.append(kwargs))
    monkeypatch.setattr(module, "build_joule_mj1_wetted_domain_dfn", lambda: object())
    monkeypatch.setattr(JouleMj1SevenDForward, "_wire_explicit_dead_lithium_state", lambda self: None)
    events = []
    callback = events.append
    runner = module.JouleMj1WettedDomainForward(
        full_parameter_values={}, log10_7d_parameters=[], solver=object(),
        handoff=handoff, amount_tolerance_mol=2e-9, volume_tolerance_m3=1e-11,
        max_step_duration="48 hours", var_pts={}, progress_callback=callback,
        capture_idaklu_failure_context=capture_context,
    )
    assert calls[0]["progress_callback"] is callback
    assert calls[0]["capture_idaklu_failure_context"] is capture_context
    assert calls[0].get("negative_jtot_atol_a_m2") is None
    assert runner.volume_diagnostic is False


def test_wetted_runner_passes_explicit_step_stderr_observer_without_solving(monkeypatch):
    import cccv_simulation.wetted_domain_forward as module
    from cccv_simulation.ageing_forward import JouleMj1SevenDForward

    solid = SolidLithiumInventory(.08, .07, 1e-4, 2e-4, 1e-6, 2e-6)
    handoff = WettedDomainHandoff(1, 1, .005, .005, 4e-6, solid)
    calls = []
    monkeypatch.setattr(JouleMj1SevenDForward, "__init__", lambda self, **kwargs: calls.append(kwargs))
    monkeypatch.setattr(module, "build_joule_mj1_wetted_domain_dfn", lambda: object())
    monkeypatch.setattr(JouleMj1SevenDForward, "_wire_explicit_dead_lithium_state", lambda self: None)
    context = {"candidate_id": 5, "rpt_cycle": 500, "batch_index": 18}
    callback = lambda event: None

    module.JouleMj1WettedDomainForward(
        full_parameter_values={}, log10_7d_parameters=[], solver=object(),
        handoff=handoff, amount_tolerance_mol=2e-9, volume_tolerance_m3=1e-11,
        max_step_duration="48 hours", var_pts={}, step_stderr_context=context,
        step_stderr_callback=callback,
    )

    assert calls[0]["step_stderr_context"] == context
    assert calls[0]["step_stderr_callback"] is callback


def test_volume_diagnostic_adds_only_named_variables_after_factory_before_wiring(monkeypatch):
    import cccv_simulation.wetted_domain_forward as module
    from cccv_simulation.ageing_forward import JouleMj1SevenDForward

    solid = SolidLithiumInventory(.08, .07, 1e-4, 2e-4, 1e-6, 2e-6)
    handoff = WettedDomainHandoff(1, .8, .005, .005, 4e-6, solid)
    model = object()
    calls = []
    monkeypatch.setattr(JouleMj1SevenDForward, "__init__", lambda self, **kwargs: calls.append(kwargs))
    monkeypatch.setattr(
        module, "build_joule_mj1_wetted_domain_dfn",
        lambda **kwargs: calls.append(("factory", kwargs)) or model,
    )
    monkeypatch.setattr(
        JouleMj1SevenDForward, "_wire_explicit_dead_lithium_state",
        lambda self: calls.append(("wire", self.model)),
    )
    volume_module = ModuleType("cccv_simulation.volume_observation")
    volume_module.add_volume_diagnostic_variables = lambda built_model, fraction: calls.append(
        ("add_volume_diagnostic", built_model, fraction)
    ) or built_model
    monkeypatch.setitem(sys.modules, volume_module.__name__, volume_module)

    runner = module.JouleMj1WettedDomainForward(
        full_parameter_values={}, log10_7d_parameters=[], solver=object(),
        handoff=handoff, amount_tolerance_mol=2e-9, volume_tolerance_m3=1e-11,
        max_step_duration="48 hours", var_pts={}, volume_diagnostic=True,
    )

    assert runner.volume_diagnostic is True
    assert runner.model is model
    assert calls[-3:] == [
        ("factory", {}),
        ("add_volume_diagnostic", model, .8),
        ("wire", model),
    ]


@pytest.mark.parametrize("value", [None, 1, "true"])
def test_volume_diagnostic_flag_requires_bool(monkeypatch, value):
    import cccv_simulation.wetted_domain_forward as module
    from cccv_simulation.ageing_forward import JouleMj1SevenDForward

    solid = SolidLithiumInventory(.08, .07, 1e-4, 2e-4, 1e-6, 2e-6)
    handoff = WettedDomainHandoff(1, 1, .005, .005, 4e-6, solid)
    monkeypatch.setattr(JouleMj1SevenDForward, "__init__", lambda self, **kwargs: None)
    monkeypatch.setattr(module, "build_joule_mj1_wetted_domain_dfn", lambda **kwargs: object())
    monkeypatch.setattr(JouleMj1SevenDForward, "_wire_explicit_dead_lithium_state", lambda self: None)

    with pytest.raises(TypeError, match="volume_diagnostic must be a bool"):
        module.JouleMj1WettedDomainForward(
            full_parameter_values={}, log10_7d_parameters=[], solver=object(),
            handoff=handoff, amount_tolerance_mol=2e-9, volume_tolerance_m3=1e-11,
            max_step_duration="48 hours", var_pts={}, volume_diagnostic=value,
        )


def test_wetted_runner_accepts_explicit_negative_jtot_atol_candidate(monkeypatch):
    import cccv_simulation.wetted_domain_forward as module
    from cccv_simulation.ageing_forward import JouleMj1SevenDForward

    solid = SolidLithiumInventory(.08, .07, 1e-4, 2e-4, 1e-6, 2e-6)
    handoff = WettedDomainHandoff(1, 1, .005, .005, 4e-6, solid)
    monkeypatch.setattr(JouleMj1SevenDForward, "__init__", lambda self, **kwargs: None)
    monkeypatch.setattr(module, "build_joule_mj1_wetted_domain_dfn", lambda: object())
    monkeypatch.setattr(JouleMj1SevenDForward, "_wire_explicit_dead_lithium_state", lambda self: None)

    runner = module.JouleMj1WettedDomainForward(
        full_parameter_values={}, log10_7d_parameters=[], solver=SimpleNamespace(atol=1e-12),
        handoff=handoff, amount_tolerance_mol=2e-9, volume_tolerance_m3=1e-11,
        max_step_duration="48 hours", var_pts={},
        negative_jtot_atol_a_m2=1e-10,
    )

    assert runner.negative_jtot_atol_a_m2 == 1e-10
    assert runner.negative_jtot_atol_allow_cv is False
    assert runner.negative_jtot_atol_audit == []


@pytest.mark.parametrize("positive_current_candidate", [False, True])
def test_material_porosity_candidate_preserves_positive_current_candidate(
    monkeypatch, positive_current_candidate,
):
    import cccv_simulation.wetted_domain_forward as module
    from cccv_simulation.ageing_forward import JouleMj1SevenDForward

    solid = SolidLithiumInventory(.08, .07, 1e-4, 2e-4, 1e-6, 2e-6)
    handoff = WettedDomainHandoff(1, .8, .005, .005, 4e-6, solid)
    builder_calls = []
    monkeypatch.setattr(JouleMj1SevenDForward, "__init__", lambda self, **kwargs: None)
    monkeypatch.setattr(
        module, "build_joule_mj1_wetted_domain_dfn",
        lambda **kwargs: builder_calls.append(kwargs) or object(),
    )
    monkeypatch.setattr(JouleMj1SevenDForward, "_wire_explicit_dead_lithium_state", lambda self: None)

    runner = module.JouleMj1WettedDomainForward(
        full_parameter_values={}, log10_7d_parameters=[], solver=object(),
        handoff=handoff, amount_tolerance_mol=2e-9, volume_tolerance_m3=1e-11,
        max_step_duration="48 hours", var_pts={},
        positive_current_candidate=positive_current_candidate,
        material_volume_porosity_candidate=True,
    )

    assert builder_calls == [{
        "positive_current_candidate": positive_current_candidate,
        "material_volume_porosity_candidate": True,
    }]
    assert runner.material_volume_porosity_candidate is True


def test_material_porosity_candidate_flag_requires_bool(monkeypatch):
    import cccv_simulation.wetted_domain_forward as module
    from cccv_simulation.ageing_forward import JouleMj1SevenDForward

    solid = SolidLithiumInventory(.08, .07, 1e-4, 2e-4, 1e-6, 2e-6)
    handoff = WettedDomainHandoff(1, 1, .005, .005, 4e-6, solid)
    monkeypatch.setattr(JouleMj1SevenDForward, "__init__", lambda self, **kwargs: None)
    monkeypatch.setattr(module, "build_joule_mj1_wetted_domain_dfn", lambda: object())
    monkeypatch.setattr(JouleMj1SevenDForward, "_wire_explicit_dead_lithium_state", lambda self: None)

    with pytest.raises(TypeError, match="material_volume_porosity_candidate must be a bool"):
        module.JouleMj1WettedDomainForward(
            full_parameter_values={}, log10_7d_parameters=[], solver=object(),
            handoff=handoff, amount_tolerance_mol=2e-9, volume_tolerance_m3=1e-11,
            max_step_duration="48 hours", var_pts={},
            material_volume_porosity_candidate="true",
        )


def _material_identity_run_case(monkeypatch, *, material_candidate, starting_provenance):
    import cccv_simulation.wetted_domain_forward as module
    from cccv_simulation.ageing_forward import JouleMj1SevenDForward

    solid = SolidLithiumInventory(.08, .07, 1e-4, 2e-4, 1e-6, 2e-6)
    handoff = WettedDomainHandoff(1, .9, .005, .005, 4e-6, solid)
    audit = {
        "solid_lithium_mol": {
            name: getattr(solid, name)
            for name in (
                "negative_particles_mol", "positive_particles_mol", "planar_sei_mol",
                "crack_sei_mol", "plated_mol", "dead_mol",
            )
        },
        "electrolyte_lithium_mol": handoff.target_liquid_lithium_mol,
        "accessible_pore_volume_m3": handoff.target_pore_volume_m3,
    }
    helper_calls = []
    monkeypatch.setattr(
        module, "initialise_wetted_domain_from_state",
        lambda *args, **kwargs: helper_calls.append("mapping") or {"mapped": True},
    )
    monkeypatch.setattr(
        module, "evaluate_wetted_initial_state",
        lambda *args, **kwargs: helper_calls.append("audit") or audit,
    )
    monkeypatch.setattr(
        JouleMj1SevenDForward, "_run",
        lambda self, **kwargs: {
            "status": "completed",
            "continuation_state_provenance": dict(kwargs["completion_provenance"]),
        },
    )
    runner = object.__new__(JouleMj1WettedDomainForward)
    runner.handoff = handoff
    runner.amount_tolerance_mol = 2e-9
    runner.volume_tolerance_m3 = 1e-11
    runner.parameter_values = {}
    runner.solver = object()
    runner.var_pts = {}
    runner.model = object()
    runner._simulations = {}
    runner._steps = {}
    runner.material_volume_porosity_candidate = material_candidate
    source = SimpleNamespace(t=[3.0])
    kwargs = {
        "key": "M102", "phase": "ageing_cycle", "cycle_number": 102,
        "protocol_code": "M", "specs": [], "starting_solution": source,
        "starting_state_provenance": starting_provenance,
        "completion_provenance": {
            "cell_id": 1, "completed_cycle": 102,
            "completed_event": "m_cycle_complete", "protocol_code": "M",
            "state_kind": "pybamm_solution", "source": "fake M102",
        },
    }
    return module, runner, kwargs, helper_calls


@pytest.mark.parametrize("material_candidate", [False, True])
def test_accessible_forward_marks_only_actual_material_candidate_provenance(
    monkeypatch, material_candidate,
):
    starting_provenance = {"source": "accepted M101"}
    if material_candidate:
        starting_provenance["material_volume_porosity_candidate"] = True
    module, runner, kwargs, _ = _material_identity_run_case(
        monkeypatch,
        material_candidate=material_candidate,
        starting_provenance=starting_provenance,
    )

    result = runner._run(**kwargs)

    assert result["model_form"] == "fully_wetted_accessible_domain_with_external_dry_pools"
    if material_candidate:
        assert result["material_volume_porosity_candidate"] is True
        assert result["continuation_state_provenance"][
            "material_volume_porosity_candidate"
        ] is True
    else:
        assert "material_volume_porosity_candidate" not in result
        assert "material_volume_porosity_candidate" not in result["continuation_state_provenance"]


@pytest.mark.parametrize(
    "material_candidate,starting_provenance",
    [
        (True, {"source": "accepted state"}),
        (False, {"source": "material accepted state", "material_volume_porosity_candidate": True}),
    ],
)
def test_accessible_forward_rejects_material_model_identity_mismatch_before_mapping(
    monkeypatch, material_candidate, starting_provenance,
):
    _, runner, kwargs, helper_calls = _material_identity_run_case(
        monkeypatch,
        material_candidate=material_candidate,
        starting_provenance=starting_provenance,
    )

    with pytest.raises(ValueError, match="material_volume_porosity_candidate identities must match"):
        runner._run(**kwargs)
    assert helper_calls == []


class _ScaleOrReference:
    def __init__(self, value):
        self.value = value

    def evaluate(self):
        return self.value


class _AtolStateVariable:
    def __init__(self, name, *, scale=1.0, reference=0.0):
        self.name = name
        self.scale = _ScaleOrReference(scale)
        self.reference = _ScaleOrReference(reference)


def _negative_jtot_atol_model(
    *, atol=None, jtot_slice=slice(152, 157), scale=1.0, reference=0.0,
    state_count=180, alg_count=28, cv_current_slice=None, cv_current_name="Current variable [A]",
    cv_current_scale=1.0,
):
    jtot = _AtolStateVariable(
        "Total negative electrode interfacial current density variable [A.m-2]",
        scale=scale, reference=reference,
    )
    alias = _AtolStateVariable(jtot.name, scale=scale, reference=reference)
    y_slices = {jtot: [jtot_slice], alias: [jtot_slice]}
    if cv_current_slice is not None:
        current = _AtolStateVariable(cv_current_name, scale=cv_current_scale)
        y_slices[current] = [cv_current_slice]
    return SimpleNamespace(
        name="fake wetted DFN step",
        len_rhs=152,
        len_alg=alg_count,
        len_rhs_and_alg=state_count,
        y_slices=y_slices,
        atol=np.full(state_count, 1e-12) if atol is None else atol,
    )


class _FakeBuiltModelSimulation:
    def __init__(self, models):
        self.models = models
        self.steps = [SimpleNamespace(description=f"phase_{index}", index=index) for index in range(len(models))]

    def _get_built_experiment_model(self, step):
        return self.models[step.index]


class _FakeAtolSolver:
    def __init__(self):
        self.atols_seen_at_setup = []

    def set_up(self, model):
        self.atols_seen_at_setup.append(model.atol.copy())


def _explicit_atol_runner(simulation, *, candidate=1e-10, solver_atol=1e-12, allow_cv=False):
    runner = object.__new__(JouleMj1WettedDomainForward)
    runner.negative_jtot_atol_a_m2 = candidate
    runner.negative_jtot_atol_allow_cv = allow_cv
    runner.negative_jtot_atol_audit = []
    runner.solver = SimpleNamespace(atol=solver_atol)
    return runner


def test_negative_jtot_atol_is_applied_per_step_before_solver_setup(monkeypatch):
    from cccv_simulation.ageing_forward import JouleMj1SevenDForward

    shared_model = _negative_jtot_atol_model()
    second_model = _negative_jtot_atol_model()
    simulation = _FakeBuiltModelSimulation([shared_model, shared_model, second_model])
    monkeypatch.setattr(JouleMj1SevenDForward, "_simulation", lambda self, key, specs: simulation)
    runner = _explicit_atol_runner(simulation)
    specs = [{"phase": f"phase_{index}"} for index in range(3)]
    hooked = runner._simulation("fake_run", specs)

    fake_solver = _FakeAtolSolver()
    for step in hooked.steps:
        model = hooked._get_built_experiment_model(step)
        fake_solver.set_up(model)

    setup_atols = fake_solver.atols_seen_at_setup
    assert len(runner.negative_jtot_atol_audit) == 3
    assert [record["step_index"] for record in runner.negative_jtot_atol_audit] == [0, 1, 2]
    assert [record["phase"] for record in runner.negative_jtot_atol_audit] == [
        "phase_0", "phase_1", "phase_2",
    ]
    assert all(record["applied_before_solver_setup"] for record in runner.negative_jtot_atol_audit)
    assert all(record["state_count"] == 180 for record in runner.negative_jtot_atol_audit)
    assert all(record["rhs_count"] == 152 and record["alg_count"] == 28
               for record in runner.negative_jtot_atol_audit)
    assert all(record["state_indices"] == [152, 153, 154, 155, 156]
               for record in runner.negative_jtot_atol_audit)
    assert all(record["scale"] == 1.0 and record["reference"] == 0.0
               for record in runner.negative_jtot_atol_audit)
    assert all(record["unchanged_count"] == 175 for record in runner.negative_jtot_atol_audit)
    for result in setup_atols:
        np.testing.assert_array_equal(result[:152], np.full(152, 1e-12))
        np.testing.assert_array_equal(result[152:157], np.full(5, 1e-10))
        np.testing.assert_array_equal(result[157:], np.full(23, 1e-12))
    assert runner.negative_jtot_atol_audit[0]["variable_aliases"] == [
        {"class": "_AtolStateVariable", "ranges": [[152, 157]], "scale": 1.0, "reference": 0.0},
        {"class": "_AtolStateVariable", "ranges": [[152, 157]], "scale": 1.0, "reference": 0.0},
    ]
    assert runner.negative_jtot_atol_audit[0]["initial_source"] == "model.atol"
    assert runner.negative_jtot_atol_audit[2]["initial_source"] == "model.atol"


def test_negative_jtot_atol_expands_registered_scalar_when_model_has_no_array(monkeypatch):
    from cccv_simulation.ageing_forward import JouleMj1SevenDForward

    model = _negative_jtot_atol_model()
    del model.atol
    simulation = _FakeBuiltModelSimulation([model])
    monkeypatch.setattr(JouleMj1SevenDForward, "_simulation", lambda self, key, specs: simulation)
    runner = _explicit_atol_runner(simulation)
    hooked = runner._simulation("scalar_base", [{"phase": "cc"}])

    hooked._get_built_experiment_model(hooked.steps[0])

    assert runner.negative_jtot_atol_audit[0]["initial_source"] == "solver.atol"
    assert runner.negative_jtot_atol_audit[0]["base_atol"] == 1e-12
    np.testing.assert_array_equal(model.atol[:152], np.full(152, 1e-12))
    np.testing.assert_array_equal(model.atol[152:157], np.full(5, 1e-10))
    np.testing.assert_array_equal(model.atol[157:], np.full(23, 1e-12))


def test_cv_aware_negative_jtot_atol_maps_181_state_current_and_jtot_identity(monkeypatch):
    from cccv_simulation.ageing_forward import JouleMj1SevenDForward

    model = _negative_jtot_atol_model(
        atol=None, state_count=181, alg_count=29,
        cv_current_slice=slice(152, 153), jtot_slice=slice(153, 158), cv_current_scale=3.5,
    )
    del model.atol
    simulation = _FakeBuiltModelSimulation([model])
    monkeypatch.setattr(JouleMj1SevenDForward, "_simulation", lambda self, key, specs: simulation)
    runner = _explicit_atol_runner(simulation, allow_cv=True)
    hooked = runner._simulation("cv_tail", [{"phase": "cv"}])

    fake_solver = _FakeAtolSolver()
    stepped_model = hooked._get_built_experiment_model(hooked.steps[0])
    fake_solver.set_up(stepped_model)
    audit = runner.negative_jtot_atol_audit[0]

    assert audit["state_count"] == 181
    assert audit["rhs_count"] == 152 and audit["alg_count"] == 29
    assert audit["state_indices"] == [153, 154, 155, 156, 157]
    assert audit["cv_current_state_indices"] == [152]
    assert audit["cv_current_atol_values"] == [1e-12]
    assert audit["unchanged_count"] == 176
    assert audit["negative_jtot_atol_allow_cv"] is True
    np.testing.assert_array_equal(fake_solver.atols_seen_at_setup[0][:152], np.full(152, 1e-12))
    assert fake_solver.atols_seen_at_setup[0][152] == 1e-12
    np.testing.assert_array_equal(fake_solver.atols_seen_at_setup[0][153:158], np.full(5, 1e-10))
    np.testing.assert_array_equal(fake_solver.atols_seen_at_setup[0][158:], np.full(23, 1e-12))


def test_cv_aware_mode_keeps_original_180_state_layout(monkeypatch):
    from cccv_simulation.ageing_forward import JouleMj1SevenDForward

    model = _negative_jtot_atol_model()
    simulation = _FakeBuiltModelSimulation([model])
    monkeypatch.setattr(JouleMj1SevenDForward, "_simulation", lambda self, key, specs: simulation)
    runner = _explicit_atol_runner(simulation, allow_cv=True)
    hooked = runner._simulation("cv_mode_cc_step", [{"phase": "cc"}])

    hooked._get_built_experiment_model(hooked.steps[0])

    assert runner.negative_jtot_atol_audit[0]["state_indices"] == [152, 153, 154, 155, 156]
    assert runner.negative_jtot_atol_audit[0]["cv_current_state_indices"] == []
    assert runner.negative_jtot_atol_audit[0]["cv_current_atol_values"] == []
    assert runner.negative_jtot_atol_audit[0]["unchanged_count"] == 175


def test_default_mode_rejects_181_state_cv_layout(monkeypatch):
    from cccv_simulation.ageing_forward import JouleMj1SevenDForward

    model = _negative_jtot_atol_model(
        state_count=181, alg_count=29,
        cv_current_slice=slice(152, 153), jtot_slice=slice(153, 158),
    )
    simulation = _FakeBuiltModelSimulation([model])
    monkeypatch.setattr(JouleMj1SevenDForward, "_simulation", lambda self, key, specs: simulation)
    runner = _explicit_atol_runner(simulation)
    hooked = runner._simulation("strict_mode", [{"phase": "cv"}])

    with pytest.raises(ValueError, match=r"180 states split as 152 differential \+ 28 algebraic"):
        hooked._get_built_experiment_model(hooked.steps[0])

    assert runner.negative_jtot_atol_audit == []


@pytest.mark.parametrize(
    "model_changes,message",
    [
        ({"cv_current_slice": None}, "one algebraic Current variable"),
        ({"cv_current_slice": slice(152, 154)}, "one algebraic Current variable"),
        ({"cv_current_slice": slice(151, 152)}, "one algebraic Current variable"),
        ({"cv_current_name": "Other auxiliary state"}, "one algebraic Current variable"),
        ({"state_count": 182, "alg_count": 30}, "180 or 181 states"),
        ({"scale": 2.0}, "scale 1 and reference 0"),
    ],
)
def test_cv_aware_mode_rejects_unregistered_181_state_mappings(
    monkeypatch, model_changes, message,
):
    from cccv_simulation.ageing_forward import JouleMj1SevenDForward

    defaults = {
        "state_count": 181,
        "alg_count": 29,
        "cv_current_slice": slice(152, 153),
        "jtot_slice": slice(153, 158),
    }
    defaults.update(model_changes)
    model = _negative_jtot_atol_model(**defaults)
    simulation = _FakeBuiltModelSimulation([model])
    monkeypatch.setattr(JouleMj1SevenDForward, "_simulation", lambda self, key, specs: simulation)
    runner = _explicit_atol_runner(simulation, allow_cv=True)
    hooked = runner._simulation("invalid_cv_layout", [{"phase": "cv"}])

    with pytest.raises(ValueError, match=message):
        hooked._get_built_experiment_model(hooked.steps[0])

    assert runner.negative_jtot_atol_audit == []


def test_default_negative_jtot_atol_path_does_not_wrap_or_change_models(monkeypatch):
    from cccv_simulation.ageing_forward import JouleMj1SevenDForward

    model = _negative_jtot_atol_model()
    original_atol = model.atol.copy()
    simulation = _FakeBuiltModelSimulation([model])
    original_accessor = simulation._get_built_experiment_model
    monkeypatch.setattr(JouleMj1SevenDForward, "_simulation", lambda self, key, specs: simulation)
    runner = _explicit_atol_runner(simulation, candidate=None)

    result = runner._simulation("default_run", [{"phase": "cc"}])

    assert result._get_built_experiment_model.__func__ is original_accessor.__func__
    result._get_built_experiment_model(result.steps[0])
    np.testing.assert_array_equal(model.atol, original_atol)
    assert runner.negative_jtot_atol_audit == []


@pytest.mark.parametrize(
    "model_changes,solver_atol,message",
    [
        ({"atol": np.full(179, 1e-12)}, 1e-12, "shape"),
        ({"jtot_slice": slice(151, 156)}, 1e-12, "five contiguous algebraic indices"),
        ({"scale": 2.0}, 1e-12, "scale 1 and reference 0"),
        ({"reference": 1.0}, 1e-12, "scale 1 and reference 0"),
        ({"atol": np.r_[np.full(179, 1e-12), 2e-12]}, 1e-12, "every base model atol"),
        ({"state_count": 181, "alg_count": 29}, 1e-12, "180 states split"),
        ({}, 1e-11, "solver atol=1e-12"),
    ],
)
def test_negative_jtot_atol_rejects_incompatible_mapping_or_base(
    monkeypatch, model_changes, solver_atol, message,
):
    from cccv_simulation.ageing_forward import JouleMj1SevenDForward

    model = _negative_jtot_atol_model(**model_changes)
    simulation = _FakeBuiltModelSimulation([model])
    monkeypatch.setattr(JouleMj1SevenDForward, "_simulation", lambda self, key, specs: simulation)
    runner = _explicit_atol_runner(simulation, solver_atol=solver_atol)
    hooked = runner._simulation("bad_model", [{"phase": "cc"}])

    with pytest.raises(ValueError, match=message):
        hooked._get_built_experiment_model(hooked.steps[0])

    assert runner.negative_jtot_atol_audit == []


@pytest.mark.parametrize("candidate", [0.0, -1e-10, float("nan"), float("inf"), True])
def test_negative_jtot_atol_candidate_requires_positive_finite_scalar(monkeypatch, candidate):
    import cccv_simulation.wetted_domain_forward as module
    from cccv_simulation.ageing_forward import JouleMj1SevenDForward

    solid = SolidLithiumInventory(.08, .07, 1e-4, 2e-4, 1e-6, 2e-6)
    handoff = WettedDomainHandoff(1, 1, .005, .005, 4e-6, solid)
    monkeypatch.setattr(JouleMj1SevenDForward, "__init__", lambda self, **kwargs: None)
    monkeypatch.setattr(module, "build_joule_mj1_wetted_domain_dfn", lambda: object())
    monkeypatch.setattr(JouleMj1SevenDForward, "_wire_explicit_dead_lithium_state", lambda self: None)

    with pytest.raises((TypeError, ValueError), match="positive finite scalar"):
        module.JouleMj1WettedDomainForward(
            full_parameter_values={}, log10_7d_parameters=[], solver=SimpleNamespace(atol=1e-12),
            handoff=handoff, amount_tolerance_mol=2e-9, volume_tolerance_m3=1e-11,
            max_step_duration="48 hours", var_pts={},
            negative_jtot_atol_a_m2=candidate,
        )


@pytest.mark.parametrize("liquid_error,volume_error", [(0., 0.), (3e-9, 0.), (0., 2e-11)])
def test_registered_parameter_anchor_keeps_initial_inventory_gates(monkeypatch, liquid_error, volume_error):
    import cccv_simulation.wetted_domain_forward as module
    from cccv_simulation.ageing_forward import JouleMj1SevenDForward
    solid = SolidLithiumInventory(.08, .07, 1e-4, 2e-4, 1e-6, 2e-6)
    runner = object.__new__(JouleMj1WettedDomainForward)
    runner.handoff = WettedDomainHandoff(1, 1, .005, .005, 4e-6, solid)
    runner.amount_tolerance_mol, runner.volume_tolerance_m3 = 2e-9, 1e-11
    runner.model, runner.parameter_values, runner.solver, runner.var_pts = object(), {}, object(), {}
    runner._simulations, runner._steps = {}, {}
    from dataclasses import asdict
    monkeypatch.setattr(module, "evaluate_wetted_initial_state", lambda *args, **kwargs: {
        "solid_lithium_mol": asdict(solid), "electrolyte_lithium_mol": .005 + liquid_error,
        "accessible_pore_volume_m3": 4e-6 + volume_error,
    })
    calls = []
    monkeypatch.setattr(JouleMj1SevenDForward, "_run", lambda self, **kwargs: calls.append(kwargs) or {})
    monkeypatch.setattr(module, "initialise_wetted_domain_from_state",
        lambda *args, **kwargs: pytest.fail("parameter anchor must not fabricate or remap a native source"))
    with pytest.raises(ValueError, match="explicit source Solution"):
        runner._run(starting_solution=None)
    runner._parameter_anchor_active = True
    if liquid_error or volume_error:
        with pytest.raises(ValueError, match="differs"):
            runner._run(starting_solution=None)
        assert not calls
    else:
        result = runner._run(starting_solution=None)
        assert len(calls) == 1 and calls[0]["starting_solution"] is None
        assert result["source_model_time_s"] is None
        assert result["domain_initialisation"]["native_state_remapped"] is False


def test_accessible_and_full_physical_pores_are_distinct_and_li_is_not_rescaled():
    observed = {
        "pore_volume_m3": [4e-6, 3.9e-6],
        "liquid_filled_pore_volume_m3": None,
        "porosity_semantics": "structural_fully_wetted_model",
        "endpoint_values": {"electrolyte_lithium_mol": [0.005, 0.0049]},
        "loss_increments_mol": {"planar_sei_lithium_loss_mol": 1e-6},
        "physical_state_valid": True,
    }
    original = deepcopy(observed)
    result = scope_wetted_domain_observables(observed, accessible_fraction=0.5, dry_pore_volume_m3=1e-6)
    assert result["pore_volume_m3"] == pytest.approx([2e-6, 1.95e-6])
    assert result["liquid_filled_pore_volume_m3"] == pytest.approx([2e-6, 1.95e-6])
    assert result["physical_total_pore_volume_m3"] == pytest.approx([3e-6, 2.95e-6])
    assert result["endpoint_values"] == observed["endpoint_values"]
    assert result["loss_increments_mol"] == observed["loss_increments_mol"]
    assert observed == original
    with pytest.raises(ValueError, match="scope"):
        scope_wetted_domain_observables(result, accessible_fraction=0.5, dry_pore_volume_m3=1e-6)


@pytest.mark.parametrize("fraction,dry", [(0, 0), (1.1, 0), (0.5, -1e-9)])
def test_invalid_domain_geometry_is_rejected(fraction, dry):
    with pytest.raises(ValueError):
        scope_wetted_domain_observables(
            {"pore_volume_m3": [1, 1], "liquid_filled_pore_volume_m3": None},
            accessible_fraction=fraction, dry_pore_volume_m3=dry,
        )


@pytest.mark.parametrize("changes", [
    {"target_pore_volume_m3": float("nan")},
    {"target_liquid_lithium_mol": 0},
    {"target_fraction": 1.1},
    {"source_fraction": 0.5, "target_fraction": 0.8},
])
def test_handoff_rejects_nonfinite_amounts_and_unresolved_rewetting(changes):
    values = dict(
        source_fraction=1, target_fraction=0.8,
        source_liquid_lithium_mol=0.005, target_liquid_lithium_mol=0.005,
        target_pore_volume_m3=4e-6,
        target_solid_lithium=SolidLithiumInventory(0.08, 0.07, 1e-4, 1e-4, 1e-6, 1e-6),
    )
    values.update(changes)
    with pytest.raises(ValueError):
        WettedDomainHandoff(**values)


@pytest.fixture
def coupled_case(monkeypatch):
    import cccv_simulation.wetted_domain_forward as module

    solid = SolidLithiumInventory(.08, .07, 1e-4, 2e-4, 1e-6, 2e-6)
    boundary = AccessibleDomainBoundary(
        .8, .25, DryoutBoundary(1, 1, 0, 10, .2, 0, 0, 1),
        SolidLithiumInventory(0, 0, 0, 0, 0, 0),
    )
    handoff = WettedDomainHandoff(1, .8, 10, 10, 1, solid)
    observed = {
        "physical_state_valid": True, "pore_volume_m3": (1, .9),
        "endpoint_values": {"electrolyte_lithium_mol": (10, 9.8), "particle_lithium_mol": (5, 5)},
        "loss_increments_mol": {
            "planar_sei_lithium_loss_mol": .2, "crack_sei_lithium_loss_mol": 0,
            "negative_lam_lithium_loss_mol": 0, "positive_lam_lithium_loss_mol": 0,
            "plating_lithium_loss_mol": 0,
        },
    }
    result = {"status": "completed", "continuation_solution": SimpleNamespace(cycles=[object()])}
    calls = []

    def run(**kwargs):
        calls.append(kwargs)
        return result

    def run_rpt_discharge_conditioning(**kwargs):
        calls.append({"rpt": kwargs})
        return result

    runner = SimpleNamespace(
        handoff=handoff, amount_tolerance_mol=1e-9, volume_tolerance_m3=1e-12,
        parameter_values={
            "Ratio of lithium moles to SEI moles": 2,
            "SEI partial molar volume [m3.mol-1]": 1,
            "Lithium metal partial molar volume [m3.mol-1]": 7.5e-6,
        },
        run_m_cycle=run,
        run_rpt_discharge_conditioning=run_rpt_discharge_conditioning,
    )
    end_solid = replace(solid, planar_sei_mol=solid.planar_sei_mol + .2)
    monkeypatch.setattr(module, "extract_wetted_domain_observables", lambda *args, **kwargs: deepcopy(observed))
    monkeypatch.setattr(module, "extract_wetted_solid_lithium", lambda *args, **kwargs: end_solid)
    return runner, boundary, observed, result, calls


def _run_coupled(case, **changes):
    runner, boundary, *_ = case
    kwargs = dict(
        cycle_number=101, starting_solution=object(), starting_state_provenance={"anchor": "explicit"},
        boundary=boundary, mechanical_lam_increment_mol=0, ec_partial_molar_volume_m3_mol=1,
    )
    kwargs.update(changes)
    return JouleMj1WettedDomainForward.run_coupled_m_cycle(runner, **kwargs)


def _run_coupled_rpt(case, *, rpt_cycle=200, **changes):
    runner, boundary, *_ = case
    kwargs = dict(
        rpt_cycle=rpt_cycle,
        starting_solution=object(),
        starting_state_provenance={"rpt_cycle": rpt_cycle, "source": "qualified full-charge state"},
        boundary=boundary,
        mechanical_lam_increment_mol=0,
        ec_partial_molar_volume_m3_mol=1,
    )
    kwargs.update(changes)
    return JouleMj1WettedDomainForward.run_coupled_rpt_discharge(runner, **kwargs)


class _QualifiedSolution:
    def __init__(self):
        self.t = [0.0, 1.0]
        self.all_models = [SimpleNamespace(options={})]


def _native_rpt_runner(case):
    source_solution = _QualifiedSolution()
    discharged_solution = _QualifiedSolution()
    calls = []
    runner = object.__new__(JouleMj1WettedDomainForward)
    runner.handoff = case[0].handoff
    runner.amount_tolerance_mol = case[0].amount_tolerance_mol
    runner.volume_tolerance_m3 = case[0].volume_tolerance_m3
    runner.parameter_values = case[0].parameter_values
    runner.pybamm = SimpleNamespace(Solution=_QualifiedSolution, EmptySolution=type("_Empty", (), {}))
    runner.model = SimpleNamespace(options={})
    completed = {
        "status": "completed",
        "continuation_solution": SimpleNamespace(cycles=[discharged_solution]),
    }
    runner._run = lambda **kwargs: calls.append(kwargs) or completed
    return runner, source_solution, calls


def test_coupled_cycle_returns_only_accepted_mass_handoff(coupled_case):
    result = _run_coupled(coupled_case)
    assert result["status"] == "completed"
    assert result["accepted_for_continuation"] is True
    assert result["boundary_update"].accepted
    assert result["whole_cell_lithium_balance_residual_mol"] == pytest.approx(0, abs=1e-12)
    assert result["mechanical_lam_increment_mol"] == 0
    assert len(coupled_case[-1]) == 1


@pytest.mark.parametrize("rpt_cycle", [200, 500])
def test_coupled_later_rpt_discharge_reuses_complete_boundary_acceptance(coupled_case, rpt_cycle):
    result = _run_coupled_rpt(coupled_case, rpt_cycle=rpt_cycle)

    assert result["status"] == "completed"
    assert result["accepted_for_continuation"] is True
    assert result["rpt_cycle"] == rpt_cycle
    assert result["boundary_update"].accepted
    assert result["whole_cell_lithium_balance_residual_mol"] == pytest.approx(0, abs=1e-12)
    assert result["mechanical_lam_increment_mol"] == 0
    assert len(coupled_case[-1]) == 1
    rpt_call = coupled_case[-1][0]["rpt"]
    assert rpt_call["rpt_cycle"] == rpt_cycle
    assert rpt_call["starting_state_provenance"] == {
        "rpt_cycle": rpt_cycle, "source": "qualified full-charge state"
    }


@pytest.mark.parametrize("rpt_cycle", [200, 500])
def test_coupled_rpt_calls_inherited_native_solution_and_provenance_guard(
    coupled_case, rpt_cycle
):
    runner, source_solution, calls = _native_rpt_runner(coupled_case)
    provenance = {
        "cell_id": 1,
        "rpt_cycle": rpt_cycle,
        "completed_event": f"rpt{rpt_cycle}_full_charge_after_soc_pulses",
        "protocol_code": "DMMMM",
        "state_kind": "pybamm_solution",
        "source": "qualified full-charge after SOC pulses",
    }

    result = runner.run_coupled_rpt_discharge(
        rpt_cycle=rpt_cycle,
        starting_solution=source_solution,
        starting_state_provenance=provenance,
        boundary=coupled_case[1],
        mechanical_lam_increment_mol=0,
        ec_partial_molar_volume_m3_mol=1,
    )

    assert result["status"] == "completed"
    assert result["accepted_for_continuation"] is True
    assert len(calls) == 1
    assert calls[0]["key"] == f"rpt{rpt_cycle}_discharge"
    assert calls[0]["starting_solution"] is source_solution
    assert calls[0]["starting_state_provenance"] == provenance
    assert calls[0]["completion_provenance"]["next_m_cycle"] is None


def test_coupled_rpt_provenance_failure_never_starts_the_batch(coupled_case):
    runner, source_solution, calls = _native_rpt_runner(coupled_case)
    provenance = {
        "cell_id": 1,
        "rpt_cycle": 200,
        "completed_event": "rpt200_full_charge_before_soc_pulses",
        "protocol_code": "DMMMM",
        "state_kind": "pybamm_solution",
        "source": "unqualified source",
    }

    with pytest.raises(ValueError, match="full-charge event"):
        runner.run_coupled_rpt_discharge(
            rpt_cycle=200,
            starting_solution=source_solution,
            starting_state_provenance=provenance,
            boundary=coupled_case[1],
            mechanical_lam_increment_mol=0,
            ec_partial_molar_volume_m3_mol=1,
        )
    assert not calls


def test_coupled_rpt100_rejects_parameter_state_without_native_solution(coupled_case):
    from cccv_simulation.ageing_forward import (
        PARAMETER_VALUES_STATE_KIND,
        RPT100_EFFECTIVE_FULL_CHARGE_EVENT,
        RPT100_EFFECTIVE_STATE_SEMANTICS,
    )

    runner, _, calls = _native_rpt_runner(coupled_case)
    provenance = {
        "cell_id": 1,
        "rpt_cycle": 100,
        "completed_event": RPT100_EFFECTIVE_FULL_CHARGE_EVENT,
        "state_kind": PARAMETER_VALUES_STATE_KIND,
        "state_semantics": RPT100_EFFECTIVE_STATE_SEMANTICS,
        "complete_7d_initial_conditions": True,
        "source": "qualified RPT100 effective-state source",
    }

    with pytest.raises(TypeError, match="explicit native full-charge PyBaMM Solution"):
        runner.run_coupled_rpt_discharge(
            rpt_cycle=100,
            starting_solution=None,
            starting_state_provenance=provenance,
            boundary=coupled_case[1],
            mechanical_lam_increment_mol=0,
            ec_partial_molar_volume_m3_mol=1,
        )
    assert not calls


@pytest.mark.parametrize("gate,status", [
    ("solver", "cycle_solver_failed"),
    ("physical", "cycle_physical_state_rejected"),
    ("boundary", "cycle_boundary_rejected"),
    ("inventory", "whole_cell_lithium_balance_rejected"),
])
def test_coupled_rpt_rejects_each_acceptance_gate_without_native_continuation(
    coupled_case, monkeypatch, gate, status
):
    runner, _, observed, forward, _ = coupled_case
    if gate == "solver":
        forward["status"] = "failed"
    elif gate == "physical":
        observed["physical_state_valid"] = False
    elif gate == "boundary":
        observed["loss_increments_mol"]["planar_sei_lithium_loss_mol"] = -.2
    else:
        import cccv_simulation.wetted_domain_forward as module
        bad_solid = replace(runner.handoff.target_solid_lithium, planar_sei_mol=.3)
        monkeypatch.setattr(module, "extract_wetted_solid_lithium", lambda *args, **kwargs: bad_solid)

    result = _run_coupled_rpt(coupled_case, rpt_cycle=500)

    assert result["status"] == status
    assert result["accepted_for_continuation"] is False
    assert "continuation_solution" not in result["forward"]
    assert "final_state" not in result["forward"]
    assert len(coupled_case[-1]) == 1


def test_volume_diagnostic_is_retained_when_original_physical_volume_gate_rejects(
    coupled_case, monkeypatch,
):
    import cccv_simulation.wetted_domain_forward as module

    runner, _, observed, forward, _ = coupled_case
    runner.volume_diagnostic = True
    observed["physical_state_valid"] = False
    solution = forward["continuation_solution"].cycles[-1]
    extraction_order = []
    monkeypatch.setattr(
        module, "extract_wetted_domain_observables",
        lambda *args, **kwargs: extraction_order.append("base_observables") or deepcopy(observed),
    )
    volume_module = ModuleType("cccv_simulation.volume_observation")
    volume_module.extract_volume_diagnostic = lambda candidate: (
        extraction_order.append(("volume_diagnostic", candidate))
        or {"toy_model_volume": 3.0, "solution_identity": id(candidate)}
    )
    monkeypatch.setitem(sys.modules, volume_module.__name__, volume_module)

    result = _run_coupled(coupled_case)

    assert result["status"] == "cycle_physical_state_rejected"
    assert result["accepted_for_continuation"] is False
    assert result["dryout_observables"]["volume_diagnostic"] == {
        "toy_model_volume": 3.0,
        "solution_identity": id(solution),
    }
    assert extraction_order == ["base_observables", ("volume_diagnostic", solution)]


@pytest.mark.parametrize("gate,status", [
    ("solver", "cycle_solver_failed"),
    ("physical", "cycle_physical_state_rejected"),
    ("boundary", "cycle_boundary_rejected"),
    ("inventory", "whole_cell_lithium_balance_rejected"),
])
def test_coupled_cycle_rejects_each_gate_without_continuation(coupled_case, monkeypatch, gate, status):
    runner, _, observed, forward, _ = coupled_case
    if gate == "solver":
        forward["status"] = "failed"
    elif gate == "physical":
        observed["physical_state_valid"] = False
    elif gate == "boundary":
        observed["loss_increments_mol"]["planar_sei_lithium_loss_mol"] = -.2
    else:
        import cccv_simulation.wetted_domain_forward as module
        bad_solid = replace(runner.handoff.target_solid_lithium, planar_sei_mol=.3)
        monkeypatch.setattr(module, "extract_wetted_solid_lithium", lambda *args, **kwargs: bad_solid)
    result = _run_coupled(coupled_case)
    assert result["status"] == status
    assert result["accepted_for_continuation"] is False
    assert "continuation_solution" not in result["forward"]
    assert "final_state" not in result["forward"]


@pytest.mark.parametrize("changes", [
    {"mechanical_lam_increment_mol": -1},
    {"mechanical_lam_increment_mol": float("nan")},
    {"ec_partial_molar_volume_m3_mol": 0},
])
def test_coupled_cycle_invalid_ledger_stops_before_solver(coupled_case, changes):
    with pytest.raises(ValueError):
        _run_coupled(coupled_case, **changes)
    assert not coupled_case[-1]


def test_coupled_cycle_boundary_must_match_mapped_handoff(coupled_case):
    boundary = replace(coupled_case[1], accessible_fraction=.7)
    with pytest.raises(ValueError, match="handoff"):
        _run_coupled(coupled_case, boundary=boundary)
    assert not coupled_case[-1]


def test_coupled_forward_reads_registered_metal_volume_and_passes_it_to_boundary(
    coupled_case, monkeypatch
):
    import cccv_simulation.wetted_domain_forward as module

    captured = {}

    def stop_at_boundary(*args, **kwargs):
        captured.update(kwargs)
        raise RuntimeError("boundary reached")

    monkeypatch.setattr(module, "advance_accessible_domain_boundary", stop_at_boundary)
    with pytest.raises(RuntimeError, match="boundary reached"):
        _run_coupled(coupled_case)

    assert captured["lithium_metal_partial_molar_volume_m3_mol"] == pytest.approx(7.5e-6)


def test_wetted_runner_records_positive_current_candidate_identity(monkeypatch):
    import cccv_simulation.wetted_domain_forward as module
    from cccv_simulation.ageing_forward import JouleMj1SevenDForward

    solid = SolidLithiumInventory(.08, .07, 1e-4, 2e-4, 1e-6, 2e-6)
    handoff = WettedDomainHandoff(1, 1, .005, .005, 4e-6, solid)
    monkeypatch.setattr(JouleMj1SevenDForward, "__init__", lambda self, **kwargs: None)
    monkeypatch.setattr(module, "build_joule_mj1_wetted_domain_dfn", lambda **kwargs: object())
    monkeypatch.setattr(JouleMj1SevenDForward, "_wire_explicit_dead_lithium_state", lambda self: None)

    runner = module.JouleMj1WettedDomainForward(
        full_parameter_values={}, log10_7d_parameters=[], solver=object(),
        handoff=handoff, amount_tolerance_mol=2e-9, volume_tolerance_m3=1e-11,
        max_step_duration="48 hours", var_pts={},
        positive_current_candidate=True,
        material_volume_porosity_candidate=False,
    )

    assert runner.positive_current_candidate is True


def test_build_registered_idaklu_solver_uses_tight_casadi_algebraic_root_tolerances():
    import pybamm
    import cccv_simulation.wetted_domain_forward as module

    solver = module.build_registered_idaklu_solver(rtol=1e-7, atol=1e-12)
    baseline = pybamm.IDAKLUSolver(rtol=1e-7, atol=1e-12)

    assert isinstance(solver, pybamm.IDAKLUSolver)
    assert solver.rtol == pytest.approx(1e-7)
    assert solver.atol == pytest.approx(1e-12)
    assert solver.options == baseline.options
    assert isinstance(solver.root_method, pybamm.CasadiAlgebraicSolver)
    assert solver.root_method.tol == pytest.approx(1e-10)
    assert solver.root_method.step_tol == pytest.approx(1e-12)


def _fake_vonkolzenberg_solution(*, j_sei= -1e-5):
    values = {
        "Negative electrode surface potential difference [V]": np.full((1, 2), 0.1),
        "Negative electrode interfacial current density [A.m-2]": np.full((1, 2), 10.0),
        "Negative SEI thickness [m]": np.full((1, 2), 5e-9),
        "Negative SEI on cracks thickness [m]": np.full((1, 2), 4e-9),
        "Negative electrode SEI interfacial current density [A.m-2]": np.full((1, 2), j_sei),
        "Negative electrode SEI on cracks interfacial current density [A.m-2]": np.full((1, 2), -1e-5),
    }

    class FakeVariable:
        def __init__(self, entries):
            self.entries = entries

    class FakeSolution:
        cycles = None

        def __getitem__(self, name):
            return FakeVariable(values[name])

    params = {
        "Ambient temperature [K]": 298.15,
        "SEI lithium interstitial diffusivity [m2.s-1]": 1e-20,
        "Lithium interstitial reference concentration [mol.m-3]": 1e10,
        "SEI reaction exchange current density [A.m-2]": 8.61e-4,
        "SEI lithium ion conductivity [S.m-1]": 1.95e-6,
        "Tunneling distance for electrons [m]": 2.4e-9,
    }
    return FakeSolution(), params


def test_vonkolzenberg_audit_records_local_growth_and_positive_denominator():
    from cccv_simulation.equation_diagnostic import summarize_vonkolzenberg_cycle

    solution, parameters = _fake_vonkolzenberg_solution()
    result = summarize_vonkolzenberg_cycle(solution, parameters)
    assert result["status"] == "completed"
    assert result["model_option"] == "VonKolzenberg2020"
    assert len(result["domains"]) == 2
    assert all(item["migration_numerator_min"] > 0 for item in result["domains"])
    assert all(item["migration_denominator_min"] > 0 for item in result["domains"])
    assert all(item["j_sei_local_max_a_m2"] < 0 for item in result["domains"])


def test_vonkolzenberg_audit_marks_nonpositive_denominator_and_reverse_growth():
    from cccv_simulation.equation_diagnostic import summarize_vonkolzenberg_cycle

    solution, parameters = _fake_vonkolzenberg_solution(j_sei=1e-5)
    parameters["SEI lithium ion conductivity [S.m-1]"] = 1e-10
    result = summarize_vonkolzenberg_cycle(solution, parameters)
    assert result["status"] == "candidate_failure"
    assert result["domains"][0]["nonpositive_migration_denominator"] is True
    assert result["domains"][0]["reverse_sei_growth"] is True
    assert "migration_denominator_min" in result["domains"][0]
    assert "j_sei_local_min_a_m2" in result["domains"][0]


def test_e2_equation_diagnostic_spec_lambda_zero_and_reference_profile():
    from cccv_simulation.equation_diagnostic import EquationDiagnosticSpec

    spec = EquationDiagnosticSpec(
        track="e2_plating_porosity_graphite_lam",
        candidate_id="e2-lam0-probe",
        metal_porosity_lambda=0.0,
        metal_porosity_reference_profile=np.array([0.001, 0.002]),
    )
    assert spec.metal_porosity_lambda == 0.0
    assert spec.metal_porosity_reference_profile == (0.001, 0.002)
    assert spec.requires_cross_option_state_migration is True
    assert spec.as_record()["metal_porosity_reference_profile"] == [0.001, 0.002]

    hook_spec = EquationDiagnosticSpec(
        track="e2_plating_porosity_graphite_lam",
        candidate_id="e2-hook-probe",
        model_option_overrides={"loss of active material": ["asymmetric stress-driven", "stress-driven"]},
        graphite_volume_stress_mode="ai2020",
        submodel_hook=lambda model: None,
    )
    assert hook_spec.model_option_overrides["loss of active material"] == (
        "asymmetric stress-driven",
        "stress-driven",
    )
    assert hook_spec.requires_cross_option_state_migration is True

    for bad_lam in (-0.1, 1.1, float("nan")):
        with pytest.raises(ValueError, match=r"\[0, 1\]"):
            EquationDiagnosticSpec(
                track="e2_plating_porosity_graphite_lam",
                candidate_id="bad-lam",
                metal_porosity_lambda=bad_lam,
            )
    with pytest.raises(ValueError, match="nonnegative"):
        EquationDiagnosticSpec(
            track="e2_plating_porosity_graphite_lam",
            candidate_id="bad-ref",
            metal_porosity_reference_profile=[-1e-4, 0.0],
        )


def test_wetted_runner_reads_frozen_profile_and_bridge_passes_only_lambda(
    coupled_case, monkeypatch
):
    import cccv_simulation.wetted_domain_forward as module
    import cccv_simulation.wetted_domain_boundary as boundary_mod
    from cccv_simulation.ageing_forward import JouleMj1SevenDForward
    from cccv_simulation.equation_diagnostic import EquationDiagnosticSpec

    solid = SolidLithiumInventory(.08, .07, 1e-4, 2e-4, 1e-6, 2e-6)
    handoff = WettedDomainHandoff(1, 1, .005, .005, 4e-6, solid)
    builder_calls = []
    monkeypatch.setattr(JouleMj1SevenDForward, "__init__", lambda self, **kwargs: None)
    monkeypatch.setattr(
        module,
        "build_joule_mj1_wetted_domain_dfn",
        lambda **kwargs: builder_calls.append(kwargs) or object(),
    )
    monkeypatch.setattr(JouleMj1SevenDForward, "_wire_explicit_dead_lithium_state", lambda self: None)

    spec = EquationDiagnosticSpec(
        track="e2_plating_porosity_graphite_lam",
        candidate_id="e2-lam0-ref",
        metal_porosity_lambda=0.0,
        metal_porosity_reference_profile=(0.002, 0.003),
    )
    forward = module.JouleMj1WettedDomainForward(
        full_parameter_values={},
        log10_7d_parameters=[],
        solver=object(),
        handoff=handoff,
        amount_tolerance_mol=2e-9,
        volume_tolerance_m3=1e-11,
        max_step_duration="48 hours",
        var_pts={},
        positive_current_candidate=True,
        material_volume_porosity_candidate=True,
        equation_diagnostic=spec,
    )
    assert forward.metal_porosity_lambda == 0.0
    assert forward.metal_porosity_reference_profile == (0.002, 0.003)
    assert builder_calls[0]["metal_porosity_lambda"] == 0.0
    assert builder_calls[0]["metal_porosity_reference_profile"] == (0.002, 0.003)

    runner, boundary, observed, *_ = coupled_case
    runner.metal_porosity_lambda = 0.0
    runner.metal_porosity_reference_profile = (0.002, 0.003)
    dryout_calls = []
    monkeypatch.setattr(
        boundary_mod,
        "advance_dryout_boundary",
        lambda *args, **kwargs: dryout_calls.append(kwargs) or (
            SimpleNamespace(jelly_roll_lithium_after_reaction_before_mixing_mol=9.8),
            SimpleNamespace(accepted=False, state=None, diagnostics={}, rejection_reasons=("probe",)),
        ),
    )
    result = JouleMj1WettedDomainForward.run_coupled_m_cycle(
        runner,
        cycle_number=101,
        starting_solution=object(),
        starting_state_provenance={"anchor": "explicit"},
        boundary=boundary,
        mechanical_lam_increment_mol=0,
        ec_partial_molar_volume_m3_mol=1,
    )
    assert result["status"] == "cycle_boundary_rejected"
    assert dryout_calls[0]["metal_porosity_lambda"] == 0.0
    assert "metal_porosity_reference_profile" not in dryout_calls[0]


def test_endpoint_rpt_handoff_freezes_reference_profile_and_audits_default_baseline(monkeypatch):
    import cccv_simulation.endpoint_initial_state as endpoint
    import cccv_simulation.porosity as porosity_mod
    import cccv_simulation.wetted_domain as wetted_domain
    from cccv_simulation.equation_diagnostic import EquationDiagnosticSpec
    from cccv_simulation.dryout_bridge import DryoutBoundary
    from cccv_simulation.wetted_domain_boundary import AccessibleDomainBoundary
    from cccv_simulation.wetted_domain_forward import WettedDomainHandoff

    solid = SolidLithiumInventory(.08, .07, 1e-4, 2e-4, 1e-6, 2e-6)
    local = DryoutBoundary(4e-6, 4e-6, 0.0, 0.005, 0.002, 0.0, 0.0, 1.0)
    boundary = AccessibleDomainBoundary(1.0, 0.0, local, SolidLithiumInventory(0, 0, 0, 0, 0, 0))
    handoff = WettedDomainHandoff(1.0, 1.0, 0.005, 0.005, 4e-6, solid)

    rpt_solution = SimpleNamespace(all_models=[SimpleNamespace(options={"SEI": "interstitial-diffusion limited"})])
    rpt_result = {
        "status": "completed",
        "batches": [{"forward": {"step_results": [{"discharge_capacity_ah": [0.0, 3.0]}]}}],
        "completed_model_time_s": 100.0,
        "final_boundary": boundary,
        "final_handoff": handoff,
        "continuation_solution": rpt_solution,
        "continuation_state_provenance": {
            "cell_id": 17,
            "rpt_cycle": 400,
            "state_kind": "pybamm_solution",
            "completed_event": "rpt400_two_mode_protocol_complete",
        },
        "mechanical_lam_increment_mol": 0.0,
    }
    monkeypatch.setattr(
        endpoint,
        "build_endpoint_corrected_state",
        lambda *args, **kwargs: SimpleNamespace(
            solution=rpt_solution,
            provenance={"source_model_time_s": 10.0, "initialization_semantics": "accepted_handoff_then_particle_projection"},
        ),
    )
    monkeypatch.setattr(endpoint, "evaluate_wetted_initial_state", lambda *args, **kwargs: {
        "solid_lithium_mol": {k: getattr(solid, k) for k in solid.__dataclass_fields__},
        "electrolyte_lithium_mol": 0.005,
        "accessible_pore_volume_m3": 4e-6,
    })
    monkeypatch.setattr(endpoint, "rebuild_endpoint_candidate_target_state", lambda b, h, **kw: (h, b, {}, {}))
    monkeypatch.setattr(endpoint, "run_nominal_rpt", lambda **kwargs: rpt_result)
    monkeypatch.setattr(
        porosity_mod,
        "extract_metal_porosity_reference_profile",
        lambda sol, *, lithium_metal_partial_molar_volume_m3_mol=None: np.array([0.001, 0.002]),
    )

    rebind_calls = []
    monkeypatch.setattr(
        endpoint,
        "_rebind_engine_handoff_to_equation_diagnostic_candidate",
        lambda b, h, *, candidate_forward, source_solution, mechanical_lam_increment_mol: (
            rebind_calls.append(candidate_forward.equation_diagnostic)
            or (b, h, {"status": "completed", "candidate_initial_state_audit": {"option_migration_pore_delta_m3": 0.0}}, rpt_solution)
        ),
    )

    spec = EquationDiagnosticSpec(
        track="e2_plating_porosity_graphite_lam",
        candidate_id="e2-lam0-test",
        metal_porosity_lambda=0.0,
    )
    factory_seen = []

    def target_factory(*, equation_diagnostic=None):
        factory_seen.append(equation_diagnostic)
        return SimpleNamespace(equation_diagnostic=equation_diagnostic)

    workflow = endpoint.prepare_post_rpt_state(
        request=SimpleNamespace(native_context=SimpleNamespace(rpt_cycle=400), observation_qv=None),
        forward=SimpleNamespace(model=object(), parameter_values={}, solver=object(), var_pts={}),
        accessible_fraction=1.0,
        reference={"cell_id": 17},
        rpt_run_kwargs={"handoff": handoff, "boundary": boundary},
        engine_kwargs={
            "candidate": SimpleNamespace(
                seven_d_role="explicit_prior_draw",
                parameter_values={"Lithium metal partial molar volume [m3.mol-1]": 1.3e-5},
            ),
            "_target_candidate_forward_factory": target_factory,
            "equation_diagnostic": spec,
        },
    )
    assert factory_seen[0].metal_porosity_reference_profile == (0.001, 0.002)
    assert rebind_calls[0].metal_porosity_reference_profile == (0.001, 0.002)
    assert workflow.engine_diagnostic_kwargs["equation_diagnostic"].metal_porosity_reference_profile == (0.001, 0.002)
    assert workflow.equation_diagnostic.as_record()["metal_porosity_reference_profile"] == [0.001, 0.002]

    # Production invariance: equation_diagnostic=None passes no equation_diagnostic to engine
    prod_workflow = endpoint.prepare_post_rpt_state(
        request=SimpleNamespace(native_context=SimpleNamespace(rpt_cycle=400), observation_qv=None),
        forward=SimpleNamespace(model=object(), parameter_values={}, solver=object(), var_pts={}),
        accessible_fraction=1.0,
        reference={"cell_id": 17},
        rpt_run_kwargs={"handoff": handoff, "boundary": boundary},
        engine_kwargs={
            "candidate": SimpleNamespace(
                seven_d_role="explicit_prior_draw",
                parameter_values={"Lithium metal partial molar volume [m3.mol-1]": 1.3e-5},
            ),
        },
    )
    assert not prod_workflow.engine_diagnostic_kwargs
    assert prod_workflow.equation_diagnostic is None

    # Rebind with matching options + metal_porosity_lambda=0 must build unmodified baseline model
    monkeypatch.undo()
    from tests.test_joule_mj1_wetted_domain import _equation_migration_fixture
    import pybamm

    source, target_model, target_solution = _equation_migration_fixture(electrolyte_scale=1.0)
    source_options = dict(source.all_models[0].options)
    target_model.options = dict(source_options)
    baseline_model = SimpleNamespace(
        rhs=source.all_models[0].rhs,
        y_slices=source.all_models[0].y_slices,
        len_rhs=152,
        mesh=source.all_models[0].mesh,
        options=dict(source_options),
        initial_conditions={v: pybamm.Scalar(0) for v in source.all_models[0].rhs},
    )
    builder_kwargs = []
    monkeypatch.setattr(
        wetted_domain,
        "build_joule_mj1_wetted_domain_dfn",
        lambda **kwargs: builder_kwargs.append(kwargs) or baseline_model,
    )
    monkeypatch.setattr(endpoint, "build_consistent_endpoint_solution", lambda model, **kw: target_solution)
    monkeypatch.setattr(
        endpoint,
        "evaluate_wetted_initial_state",
        lambda *args, **kwargs: {
            "accessible_pore_volume_m3": 4e-6,
            "electrolyte_lithium_mol": 0.005,
            "solid_lithium_mol": {k: getattr(solid, k) for k in solid.__dataclass_fields__},
        },
    )
    import cccv_simulation.porosity as porosity_mod

    expected_profile = np.array([0.001, 0.002, 0.003, 0.004, 0.005], dtype=np.float64)
    monkeypatch.setattr(
        porosity_mod,
        "extract_metal_porosity_reference_profile",
        lambda sol, *, lithium_metal_partial_molar_volume_m3_mol=None: expected_profile.copy(),
    )
    frozen_spec = EquationDiagnosticSpec(
        track="e2_plating_porosity_graphite_lam",
        candidate_id="e2-lam0-rebind",
        metal_porosity_lambda=0.0,
        metal_porosity_reference_profile=tuple(float(v) for v in expected_profile),
    )
    cand_fwd = SimpleNamespace(
        model=target_model,
        parameter_values={"Lithium metal partial molar volume [m3.mol-1]": 1.3e-5},
        solver=object(),
        var_pts={"x_n": 5},
        amount_tolerance_mol=2e-9,
        volume_tolerance_m3=1e-11,
        positive_current_candidate=True,
        material_volume_porosity_candidate=True,
        equation_diagnostic=frozen_spec,
        metal_porosity_lambda=0.0,
        metal_porosity_reference_profile=tuple(float(v) for v in expected_profile),
    )
    _, _, report, _ = endpoint._rebind_engine_handoff_to_equation_diagnostic_candidate(
        boundary,
        handoff,
        candidate_forward=cand_fwd,
        source_solution=source,
        mechanical_lam_increment_mol=0.0,
    )
    assert len(builder_kwargs) == 1
    assert builder_kwargs[0]["submodel_hook"] is None
    assert builder_kwargs[0]["metal_porosity_lambda"] == 1.0
    assert builder_kwargs[0]["metal_porosity_reference_profile"] is None
    assert report["candidate_initial_state_audit"]["option_migration_pore_delta_m3"] == 0.0
    assert report["candidate_initial_state_audit"]["metal_porosity_reference_profile_max_abs_error"] == 0.0

    # Adversarial counterexample: reversed 5-point profile has identical total volume
    # but nonzero pointwise error and MUST be rejected fail-closed.
    reversed_profile = tuple(float(v) for v in expected_profile[::-1])
    bad_spec = EquationDiagnosticSpec(
        track="e2_plating_porosity_graphite_lam",
        candidate_id="e2-lam0-reversed",
        metal_porosity_lambda=0.0,
        metal_porosity_reference_profile=reversed_profile,
    )
    bad_cand_fwd = SimpleNamespace(
        **{
            **cand_fwd.__dict__,
            "equation_diagnostic": bad_spec,
            "metal_porosity_reference_profile": reversed_profile,
        }
    )
    with pytest.raises(ValueError, match="pointwise"):
        endpoint._rebind_engine_handoff_to_equation_diagnostic_candidate(
            boundary,
            handoff,
            candidate_forward=bad_cand_fwd,
            source_solution=source,
            mechanical_lam_increment_mol=0.0,
        )
    with pytest.raises(ValueError, match="pointwise"):
        endpoint._verify_metal_porosity_reference_profile(
            source,
            provided_profile=reversed_profile,
            parameter_values={"Lithium metal partial molar volume [m3.mol-1]": 1.3e-5},
        )


def test_build_registered_idaklu_solver_passes_max_error_test_failures():
    from cccv_simulation.wetted_domain_forward import build_registered_idaklu_solver

    solver = build_registered_idaklu_solver(
        rtol=1e-8,
        atol=1e-12,
        root_tol=1e-11,
        root_step_tol=1e-13,
        max_error_test_failures=20,
    )
    assert solver.rtol == 1e-8
    assert solver.atol == 1e-12
    assert solver._options["max_error_test_failures"] == 20
    assert solver.root_method.tol == 1e-11
    assert solver.root_method.step_tol == 1e-13

    for bad in (0, -5, True, "20"):
        with pytest.raises(ValueError, match="positive integer"):
            build_registered_idaklu_solver(rtol=1e-8, atol=1e-12, max_error_test_failures=bad)


def test_mesh_aware_negative_jtot_atol_maps_fine_cc_and_cv_models():
    from cccv_simulation.wetted_domain_forward import _install_negative_jtot_atol

    fine_cc = SimpleNamespace(
        name="fine_cc",
        atol=None,
        len_rhs=500,
        len_alg=56,
        len_rhs_and_alg=556,
        y_slices={
            _AtolStateVariable("Total negative electrode interfacial current density variable [A.m-2]"): [
                slice(500, 510)
            ],
        },
    )
    solver = SimpleNamespace(atol=1e-13)
    cc_audit = _install_negative_jtot_atol(
        fine_cc,
        solver=solver,
        candidate=1e-10,
        allow_cv=True,
        allow_arbitrary_mesh=True,
    )
    assert cc_audit["state_indices"] == list(range(500, 510))
    assert cc_audit["base_atol"] == 1e-13
    assert cc_audit["unchanged_count"] == 546
    assert cc_audit["cv_current_state_indices"] == []
    assert np.all(fine_cc.atol[:500] == 1e-13)
    assert np.all(fine_cc.atol[500:510] == 1e-10)
    assert np.all(fine_cc.atol[510:] == 1e-13)

    fine_cv = SimpleNamespace(
        name="fine_cv",
        atol=None,
        len_rhs=500,
        len_alg=57,
        len_rhs_and_alg=557,
        y_slices={
            _AtolStateVariable("Current variable [A]", scale=3.5): [slice(500, 501)],
            _AtolStateVariable("Total negative electrode interfacial current density variable [A.m-2]"): [
                slice(501, 511)
            ],
        },
    )
    cv_audit = _install_negative_jtot_atol(
        fine_cv,
        solver=solver,
        candidate=1e-10,
        allow_cv=True,
        allow_arbitrary_mesh=True,
    )
    assert cv_audit["state_indices"] == list(range(501, 511))
    assert cv_audit["cv_current_state_indices"] == [500]
    assert cv_audit["cv_current_atol_values"] == [1e-13]
    assert fine_cv.atol[500] == 1e-13
    assert np.all(fine_cv.atol[501:511] == 1e-10)

    bad_scale = SimpleNamespace(
        name="fine_bad_scale",
        atol=None,
        len_rhs=500,
        len_alg=56,
        len_rhs_and_alg=556,
        y_slices={
            _AtolStateVariable(
                "Total negative electrode interfacial current density variable [A.m-2]",
                scale=2.0,
            ): [slice(500, 510)],
        },
    )
    with pytest.raises(ValueError, match="scale 1 and reference 0"):
        _install_negative_jtot_atol(
            bad_scale,
            solver=solver,
            candidate=1e-10,
            allow_cv=True,
            allow_arbitrary_mesh=True,
        )


def test_cccv_engine_run_cycle_surfaces_forward_solver_error_diagnostics():
    from cccv_simulation.cccv_engine import JouleMj1CCCVEngine

    engine = object.__new__(JouleMj1CCCVEngine)
    engine._terminal = False
    engine._starting_rpt_cycle = 200
    engine._state = SimpleNamespace()
    engine._state_provenance = {"completed_cycle": 200}
    engine._model_time_s = 0.0
    engine.boundary = SimpleNamespace()
    engine._pending_handoff = SimpleNamespace()
    engine.mechanical_lam_increment_mol = 0.0
    engine.ec_partial_molar_volume_m3_mol = 1.0
    engine.protocol_history = "DDMMD"
    engine.counterfactual_protocol_code = None
    engine.cell_id = 29
    engine.equation_diagnostic = None
    engine._trajectory = []
    engine.seven_d_source = {}

    class _FailForward:
        def run_coupled_m_cycle(self, **_kwargs):
            return {
                "status": "cycle_solver_failed",
                "accepted_for_continuation": False,
                "forward": {
                    "status": "cycle_solver_failed",
                    "failure_message": "SolverError: IDA_ERR_FAIL",
                    "failure_traceback": "tb-line",
                    "solver_error_event": {"step_number": [3, 6], "failed_active_phase": "CC2"},
                    "failure_step_diagnostic": {"failed_step_index": 2, "failed_active_phase": "CC2"},
                },
            }

    engine._make_forward = lambda: _FailForward()
    record = engine.run_cycle(201)
    assert record["status"] == "cycle_solver_failed"
    assert record["failure_message"] == "SolverError: IDA_ERR_FAIL"
    assert record["failure_traceback"] == "tb-line"
    assert record["solver_error_event"]["failed_active_phase"] == "CC2"
    assert record["failure_step_diagnostic"]["failed_step_index"] == 2
