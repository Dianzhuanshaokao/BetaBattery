"""Focused regression checks for the opt-in single-variable runtime cache."""

from __future__ import annotations

import inspect
from types import SimpleNamespace

import numpy as np
import pybamm

from cccv_simulation.cccv_engine import JouleMj1CCCVEngine
from cccv_simulation.ageing_forward import JouleMj1SevenDForward
from cccv_simulation.perf_profiler import COUNT_NAMES, PHASE_NAMES
from cccv_simulation.rpt_protocol import run_nominal_rpt
from cccv_simulation.step_runtime_cache import (
    StepRuntimeCache,
    install_step_runtime_cache,
    remap_solution_to_discretised_y0,
)
from cccv_simulation.wetted_domain_forward import JouleMj1WettedDomainForward
from scripts.joule_mj1_perf_ablation import _compare_rpt_signals, _paired_order, _render_report


def _simple_solver(*, print_stats: bool = True):
    return SimpleNamespace(
        options={"print_stats": print_stats, "max_num_steps": 1000},
        rtol=1e-7,
        atol=1e-12,
        root_method=SimpleNamespace(tol=1e-10, step_tol=1e-12),
    )


def _discretised_two_field_model():
    electrolyte = pybamm.Variable(
        "Porosity times concentration [mol.m-3]", scale=2.0, reference=5.0
    )
    solid = pybamm.Variable("Other native state", scale=3.0, reference=7.0)
    model = pybamm.BaseModel()
    model.rhs = {electrolyte: pybamm.Scalar(0), solid: pybamm.Scalar(0)}
    model.initial_conditions = {
        electrolyte: pybamm.Scalar(9.0),
        solid: pybamm.Scalar(13.0),
    }
    model.variables = {electrolyte.name: electrolyte, solid.name: solid}
    return pybamm.Discretisation().process_model(model)


def test_runtime_cache_keys_ignore_labels_but_include_physical_step_and_solver_options():
    function_override = lambda x: x + 1
    context = StepRuntimeCache.context_key(
        parameter_values={"numeric": 1.25, "function": function_override},
        log10_7d_parameters=(1, 2, 3, 4, 5, 6, 7),
        solver=_simple_solver(),
        var_pts={"x_n": 8},
        physics_options={"positive_current_candidate": True, "negative_jtot_atol_a_m2": 1e-10},
    )
    step = {
        "phase": "batch_1_phase_a",
        "control": "CC",
        "direction": "charge",
        "c_rate": 1.0,
        "voltage_v": None,
        "until_voltage_v": 4.2,
        "until_current_c_rate": None,
        "termination_kind": "event",
        "duration_s": None,
    }
    same_physics_other_label = {**step, "phase": "batch_99_phase_z", "tags": ["diagnostic"]}
    assert StepRuntimeCache.physical_step_key(context, step, "48 hours") == (
        StepRuntimeCache.physical_step_key(context, same_physics_other_label, "48 hours")
    )
    assert StepRuntimeCache.physical_step_key(context, step, "48 hours") != (
        StepRuntimeCache.physical_step_key(context, {**step, "c_rate": 0.5}, "48 hours")
    )
    changed_options = StepRuntimeCache.context_key(
        parameter_values={"numeric": 1.25, "function": function_override},
        log10_7d_parameters=(1, 2, 3, 4, 5, 6, 7),
        solver=_simple_solver(print_stats=False),
        var_pts={"x_n": 8},
        physics_options={"positive_current_candidate": True, "negative_jtot_atol_a_m2": 1e-10},
    )
    assert context != changed_options

    def offset_function(offset):
        return lambda x: x + offset

    closure_context_one = StepRuntimeCache.context_key(
        parameter_values={"numeric": 1.25, "function": offset_function(1)},
        log10_7d_parameters=(1, 2, 3, 4, 5, 6, 7),
        solver=_simple_solver(),
        var_pts={"x_n": 8},
        physics_options={"positive_current_candidate": True, "negative_jtot_atol_a_m2": 1e-10},
    )
    closure_context_two = StepRuntimeCache.context_key(
        parameter_values={"numeric": 1.25, "function": offset_function(2)},
        log10_7d_parameters=(1, 2, 3, 4, 5, 6, 7),
        solver=_simple_solver(),
        var_pts={"x_n": 8},
        physics_options={"positive_current_candidate": True, "negative_jtot_atol_a_m2": 1e-10},
    )
    assert closure_context_one != closure_context_two


def test_fresh_y0_matches_legacy_discretised_mapping_elementwise():
    source_model = _discretised_two_field_model()
    target_model = _discretised_two_field_model()
    source_y = np.array([[2.0], [2.0]], dtype=np.float64)
    source = pybamm.Solution(
        [np.array([0.0])],
        [source_y],
        [source_model],
        [{}],
        check_solution=False,
    )
    multiplier = 1.25

    fresh = remap_solution_to_discretised_y0(
        source,
        target_model,
        electrolyte_multiplier=multiplier,
        inputs={},
    )

    _initial_conditions, legacy_expression = target_model.set_initial_conditions_from(
        source, inputs={}, return_type="ics"
    )
    legacy = np.asarray(legacy_expression.evaluate(), dtype=np.float64).reshape(-1)
    electrolyte = next(
        variable
        for variable in target_model.initial_conditions
        if variable.name == "Porosity times concentration [mol.m-3]"
    )
    electrolyte_slice = target_model.y_slices[electrolyte][0]
    scale = float(electrolyte.scale.evaluate())
    reference = float(electrolyte.reference.evaluate())
    physical = reference + scale * legacy[electrolyte_slice]
    legacy[electrolyte_slice] = (multiplier * physical - reference) / scale

    np.testing.assert_array_equal(fresh, legacy)


def test_legacy_experiment_models_and_ordered_mappers_are_reused_across_batches(monkeypatch):
    parameters = pybamm.ParameterValues("OKane2022")
    var_pts = {"x_n": 3, "x_s": 3, "x_p": 3, "r_n": 3, "r_p": 3}
    solver = pybamm.IDAKLUSolver(options={"compile": False})
    cache = StepRuntimeCache()
    context = cache.context_key(
        parameter_values=parameters,
        log10_7d_parameters=(),
        solver=solver,
        var_pts=var_pts,
        physics_options={"positive_current_candidate": False},
    )
    model_ids = []
    mapper_ids = []
    setup_ics_only = []
    original_setup = pybamm.IDAKLUSolver.set_up

    def record_setup(self, *args, **kwargs):
        positional_ics_only = args[3] if len(args) > 3 else False
        setup_ics_only.append(bool(kwargs.get("ics_only", positional_ics_only)))
        return original_setup(self, *args, **kwargs)

    monkeypatch.setattr(pybamm.IDAKLUSolver, "set_up", record_setup)

    def make_simulation(prefix):
        specs = [
            {
                "phase": f"{prefix}_rest1",
                "control": "REST",
                "direction": None,
                "duration_s": 2.0,
                "termination_kind": "duration",
            },
            {
                "phase": f"{prefix}_discharge",
                "control": "CC",
                "direction": "discharge",
                "c_rate": 1.0,
                "until_voltage_v": 2.5,
                "duration_s": 2.0,
                "termination_kind": "event",
            },
            {
                "phase": f"{prefix}_rest2",
                "control": "REST",
                "direction": None,
                "duration_s": 3.0,
                "termination_kind": "duration",
            },
        ]
        steps = [
            pybamm.step.rest(
                duration="2 seconds",
                description=specs[0]["phase"],
                tags=[specs[0]["phase"]],
                skip_ok=False,
            ),
            pybamm.step.c_rate(
                1.0,
                duration="2 seconds",
                termination="2.5 V",
                description=specs[1]["phase"],
                tags=[specs[1]["phase"]],
                direction="discharge",
                skip_ok=False,
            ),
            pybamm.step.rest(
                duration="3 seconds",
                description=specs[2]["phase"],
                tags=[specs[2]["phase"]],
                skip_ok=False,
            ),
        ]
        simulation = pybamm.Simulation(
            pybamm.lithium_ion.SPM(),
            experiment=pybamm.Experiment([tuple(steps)]),
            parameter_values=parameters,
            solver=solver,
            var_pts=var_pts,
        )
        install_step_runtime_cache(
            simulation,
            cache=cache,
            context_key=context,
            specs=specs,
            steps=steps,
            max_step_duration="48 hours",
        )
        simulation.build_for_experiment(inputs={})
        return simulation

    for prefix in ("first", "second"):
        simulation = make_simulation(prefix)
        model_ids.append({key: id(value) for key, value in simulation.steps_to_built_models.items()})
        mapper_ids.append({key: id(value) for key, value in simulation._compiled_model_state_mappers.items()})
        if prefix == "first":
            first_model = simulation.steps_to_built_models[
                simulation.experiment.steps[0].basic_repr()
            ]
            first_model.concatenated_initial_conditions = pybamm.Vector(
                np.asarray(first_model.concatenated_initial_conditions.evaluate()).reshape(-1, 1)
            )
            first_solution = simulation.solve(
                starting_solution=None, inputs={}, calc_esoh=False
            )
            lazy_names = (
                "Terminal voltage [V]",
                "Total lithium in electrolyte [mol]",
                "X-averaged negative particle concentration [mol.m-3]",
                "X-averaged positive particle concentration [mol.m-3]",
            )
            original_lazy_values = {
                name: np.asarray(first_solution[name].entries).copy()
                for name in lazy_names
            }
            continue

        first_model = simulation.steps_to_built_models[simulation.experiment.steps[0].basic_repr()]
        fresh_y0 = remap_solution_to_discretised_y0(
            first_solution,
            first_model,
            electrolyte_multiplier=1.0,
            inputs={},
        )
        first_model.concatenated_initial_conditions = pybamm.Vector(fresh_y0.reshape(-1, 1))
        second_solution = simulation.solve(
            starting_solution=None, inputs={}, calc_esoh=False
        )
        for name, expected in original_lazy_values.items():
            np.testing.assert_array_equal(
                np.asarray(first_solution[name].entries), expected
            )
        assert second_solution.termination == "final time"

    assert model_ids[0] == model_ids[1]
    assert mapper_ids[0] == mapper_ids[1]
    assert len(cache._step_entries) == 3
    assert len(set(model_ids[0].values())) == 2
    assert setup_ics_only.count(False) == 2
    # Only the first step of the restarted experiment receives EmptySolution;
    # later steps use the ordered inter-step mapper and already set-up solver.
    assert setup_ics_only.count(True) == 1


def test_cached_model_initial_condition_replacement_does_not_change_lazy_solution_values():
    model = _discretised_two_field_model()
    solution = pybamm.Solution(
        [np.array([0.0, 1.0])],
        [np.array([[2.0, 2.5], [3.0, 3.5]], dtype=np.float64)],
        [model],
        [{}],
        check_solution=False,
    )
    lazy_values_before = {
        name: np.asarray(solution[name].entries).copy()
        for name in ("Porosity times concentration [mol.m-3]", "Other native state")
    }

    model.concatenated_initial_conditions = pybamm.Vector(np.array([[99.0], [88.0]]))

    for name, before in lazy_values_before.items():
        np.testing.assert_array_equal(np.asarray(solution[name].entries), before)


def test_reuse_switches_are_opt_in_and_profiler_retains_legacy_setup_phase():
    assert inspect.signature(JouleMj1SevenDForward).parameters["reuse_step_runtime"].default is False
    assert inspect.signature(JouleMj1SevenDForward).parameters["reuse_audit_model"].default is False
    assert inspect.signature(JouleMj1WettedDomainForward).parameters["reuse_step_runtime"].default is False
    assert inspect.signature(JouleMj1WettedDomainForward).parameters["reuse_audit_model"].default is False
    assert inspect.signature(JouleMj1CCCVEngine).parameters["reuse_step_runtime"].default is False
    assert inspect.signature(run_nominal_rpt).parameters["reuse_step_runtime"].default is False
    assert "solver_setup_count" in COUNT_NAMES
    assert "solver_full_setup_count" in COUNT_NAMES
    assert "solver_ic_only_setup_count" in COUNT_NAMES
    assert "solve_step_setup_s" in PHASE_NAMES


def test_engine_forks_get_fresh_empty_runtime_caches():
    engine = object.__new__(JouleMj1CCCVEngine)
    engine.reuse_step_runtime = True
    engine.reuse_audit_model = True
    engine._step_runtime_cache = StepRuntimeCache()
    engine._state_provenance = {"completed_cycle": 2}
    engine._trajectory = []
    engine.seven_d_source = {}
    engine._counterfactual_action_history = []
    engine._counterfactual_planned_actions = []
    engine._state = {"native": np.array([1.0])}
    engine._terminal = False

    nominal_child = engine.fork()
    counterfactual_child = engine.fork_counterfactual(protocol_code="H")

    assert nominal_child._step_runtime_cache is not engine._step_runtime_cache
    assert counterfactual_child._step_runtime_cache is not engine._step_runtime_cache
    assert nominal_child._step_runtime_cache is not counterfactual_child._step_runtime_cache
    assert not nominal_child._step_runtime_cache._step_entries
    assert not counterfactual_child._step_runtime_cache._step_entries


def test_action_ranking_ties_use_the_registered_ah_threshold():
    scores = {"M": 2.0, "D": 2.0 + 1e-6, "H": 1.0}
    orders = _paired_order(scores, 2e-6)
    assert orders["D:M"] == "tie"
    assert orders["D:H"] == "D>H"
    assert orders["H:M"] == "M>H"


def test_paired_rpt_gate_checks_all_38_batches_and_local_soc_pulse_waveforms():
    def step(phase, control, direction, *, duration=None, c_rate=None, current=None):
        duration = float(duration or 5.0)
        current = float(current or 0.0)
        q_change = abs(current) * duration / 3600.0 if direction == "discharge" else 0.0
        return {
            "phase": phase,
            "control": control,
            "direction": direction,
            "target": {"c_rate": c_rate, "duration_s": duration if control in ("REST",) or c_rate == 2.0 else None},
            "expected_termination": "final time" if duration else "event",
            "actual_termination": "final time" if duration else "event: cutoff",
            "event_completed": True,
            "start_time_s": 0.0,
            "end_time_s": duration,
            "time_s": [0.0, duration],
            "terminal_voltage_v": [3.6, 3.5],
            "current_a": [current, current],
            "discharge_capacity_ah": [0.0, q_change],
            "discharge_capacity_change_ah": q_change,
        }

    batches = []
    for index in range(38):
        pulse = index < 34
        kind = "pulse_point" if pulse else ("full_charge" if index < 36 else "full_discharge")
        rate = 0.1 if index % 2 == 0 else 0.5
        if pulse:
            steps = [
                step("reference_charge", "CC", "charge", c_rate=0.1, current=-0.35),
                step("rest1", "REST", "rest", duration=600, current=0.0),
                step("pulse_2c_discharge", "CC", "discharge", duration=10, c_rate=2.0, current=7.0),
                step("rest2", "REST", "rest", duration=1200, current=0.0),
            ]
            protocol_steps = [
                {"duration_s": None}, {"duration_s": 600}, {"duration_s": 10}, {"duration_s": 1200}
            ]
        elif kind == "full_discharge":
            current = rate * 3.5
            steps = [
                step("discharge_cc", "CC", "discharge", c_rate=rate, current=current),
                step("discharge_cv", "CV", "discharge", c_rate=rate, current=current),
            ]
            protocol_steps = [{"duration_s": None}, {"duration_s": None}]
        else:
            steps = [
                step("charge_cc", "CC", "charge", c_rate=rate, current=-rate * 3.5),
                step("charge_cv", "CV", "charge", c_rate=rate, current=-rate * 3.5),
            ]
            protocol_steps = [{"duration_s": None}, {"duration_s": None}]
        audit = [{"step_index": n} for n in range(len(steps))]
        batches.append({
            "batch": {"batch_index": index, "kind": kind, "mode_c_rate": rate, "steps": protocol_steps},
            "status": "completed",
            "accepted_for_continuation": True,
            "forward": {"step_results": steps},
            "dryout_observables": {},
            "boundary_update": {},
            "whole_cell_lithium_balance_residual_mol": 0.0,
            "negative_jtot_atol_audit": audit,
            "lli_lam_percentage_points": {"lli_pp": 0.0, "negative_lam_pp": 0.0, "positive_lam_pp": 0.0},
        })
    signal = {
        "status": "completed",
        "completed_model_time_s": 30000.0,
        "batches": batches,
    }
    passed = _compare_rpt_signals(signal, signal)
    assert passed["passed"] is True
    assert passed["batch_count"] == 38
    assert passed["step_count"] == 144
    assert passed["soc_pulse_batch_count"] == 34
    assert passed["negative_jtot_atol_audit_entry_count"] == 144


def test_failure_report_renders_when_arm_workers_do_not_return_summaries():
    report = _render_report({
        "status": "failed",
        "environment": {"git_commit_sha": "test-sha", "slurm": {}},
        "arms": {},
        "paired_comparison": None,
    })
    assert "Paired comparisons are unavailable" in report
