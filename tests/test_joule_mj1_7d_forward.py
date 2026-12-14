"""Forward-runner diagnostics tests using a fake experiment simulation."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from cccv_simulation.ageing_forward import JouleMj1SevenDForward

from identification_7d.action_conditioned_degradation import (
    ActionConditionedDegradationPredictor,
    ActionSupportDomain,
    MahalanobisOODDetector,
    TreeScaledConformalCalibration,
    evaluate_1c_cycle_trajectory,
    evaluate_conformal_coverage,
    evaluate_multi_interval_rollout_errors,
)


class _FakeEmptySolution:
    pass


class _FakeCallback:
    pass


class _FakeSolverError(Exception):
    pass


class _FakeSolution:
    def __init__(self, steps):
        self.steps = list(steps)
        self.t = [0.0, 1.0]
        self.all_models = [SimpleNamespace(options={})]


class _FakeSimulation:
    def __init__(self, solve):
        self._solve = solve
        self.solution = None

    def solve(self, **kwargs):
        self.solution = self._solve(**kwargs)
        return self.solution


PHASES = ("CC1", "CV1", "CC2", "CV2", "discharge_CC", "discharge_CV")
SPECS = tuple({"phase": phase} for phase in PHASES)


def _callback_from(kwargs):
    callbacks = kwargs["callbacks"]
    return callbacks[0] if isinstance(callbacks, list) else callbacks


def _runner(solve):
    runner = object.__new__(JouleMj1SevenDForward)
    runner.pybamm = SimpleNamespace(
        EmptySolution=_FakeEmptySolution,
        Solution=_FakeSolution,
        callbacks=SimpleNamespace(Callback=_FakeCallback),
    )
    runner.model = SimpleNamespace(options={})
    runner._wetting_inputs = None
    runner.electrolyte_wetting_fraction = None
    runner.electrolyte_reaction_area_feedback = False
    runner.initial_dead_lithium_concentration_mol_m3 = 0.0
    steps = [SimpleNamespace(description=phase) for phase in PHASES]
    simulation = _FakeSimulation(solve)
    runner._simulation = lambda key, specs: simulation
    runner._steps = {"m_cycle": steps}
    runner._new_cycle_steps = lambda solution, starting: list(solution.steps)
    runner._step_evidence = lambda spec, step, step_solution: {
        "phase": spec["phase"],
        "event_completed": bool(step_solution),
        "actual_termination": "event reached" if step_solution else "solver failed",
    }
    return runner, simulation


def _full_charge_provenance(rpt_cycle):
    return {
        "cell_id": 1,
        "rpt_cycle": rpt_cycle,
        "completed_event": f"rpt{rpt_cycle}_full_charge_after_soc_pulses",
        "protocol_code": "DMMMM",
        "state_kind": "pybamm_solution",
        "source": "explicit prepared-state source",
    }


def _two_mode_rpt_completion_provenance(rpt_cycle):
    conditioned = rpt_cycle == 100
    expected_steps = 74 if conditioned else 144
    expected_batches = 20 if conditioned else 38
    return {
        "cell_id": 1,
        "completed_cycle": rpt_cycle,
        "completed_event": f"rpt{rpt_cycle}_two_mode_protocol_complete",
        "protocol_code": "DMMMM",
        "state_kind": "pybamm_solution",
        "completed_mode_rates": [0.1, 0.5],
        "full_rpt_protocol_complete": True,
        "scope": "conditioned_rpt100_tail" if conditioned else "full_nominal_rpt",
        "conditioned_prefix_not_simulated": conditioned,
        "source_matched": False,
        "reference_id": "cell_1_fresh_first_logged_voltage",
        "expected_step_count": expected_steps,
        "completed_step_count": expected_steps,
        "expected_batch_count": expected_batches,
        "completed_batch_count": expected_batches,
        "next_m_cycle": {100: 101, 200: 201, 300: 301, 400: 401}.get(rpt_cycle),
        "source": "complete native two-mode RPT event record",
    }


def _fresh_reference():
    return {
        "cell_id": 1,
        "protocol_code": "DMMMM",
        "nominal_soc_targets_pct": np.arange(40.0, 80.1, 2.5),
        "charge_c_rates": np.asarray([0.1, 0.5]),
        "reference_voltage_v": np.vstack((
            np.linspace(3.60, 4.00, 17),
            np.linspace(3.70, 4.10, 17),
        )),
        "reference_id": "cell_1_fresh_first_logged_voltage",
        "source": {
            "relative_path": "raw/relaxation data/F/RAW CSV/F_1.csv",
            "sha256": "a" * 64,
            "row_zero_based": 0,
            "columns_zero_based_by_mode": {
                "0.1C": list(range(1, 18)),
                "0.5C": list(range(18, 35)),
            },
        },
        "source_matched": False,
        "controller_stop_event_verified": False,
    }


def test_rpt100_keeps_its_explicit_parameter_state_start_contract():
    from cccv_simulation.ageing_forward import (
        PARAMETER_VALUES_STATE_KIND,
        RPT100_EFFECTIVE_FULL_CHARGE_EVENT,
        RPT100_EFFECTIVE_STATE_SEMANTICS,
    )

    runner, _ = _runner(lambda **kwargs: None)
    runner._run = lambda **kwargs: kwargs
    provenance = {
        "cell_id": 1,
        "rpt_cycle": 100,
        "completed_event": RPT100_EFFECTIVE_FULL_CHARGE_EVENT,
        "state_kind": PARAMETER_VALUES_STATE_KIND,
        "state_semantics": RPT100_EFFECTIVE_STATE_SEMANTICS,
        "complete_7d_initial_conditions": True,
        "source": "explicit RPT100 effective-state source",
    }

    result = runner.run_rpt_discharge_conditioning(
        rpt_cycle=100,
        starting_state_provenance=provenance,
    )

    assert result["starting_solution"] is None
    assert result["starting_state_provenance"] == provenance
    assert result["completion_provenance"]["next_m_cycle"] is None
    assert result["scope"] == "single_0p1c_discharge"
    assert result["full_rpt_protocol_complete"] is False


@pytest.mark.parametrize("rpt_cycle", [200, 500])
def test_rpt_discharge_accepts_only_explicit_full_charge_after_pulses_and_sets_next_cycle(
    rpt_cycle
):
    runner, _ = _runner(lambda **kwargs: None)
    solution = _FakeSolution([object()])
    runner._run = lambda **kwargs: kwargs

    result = runner.run_rpt_discharge_conditioning(
        rpt_cycle=rpt_cycle,
        starting_state_provenance=_full_charge_provenance(rpt_cycle),
        starting_solution=solution,
    )

    assert result["starting_solution"] is solution
    assert result["cycle_number"] == rpt_cycle
    assert result["completion_provenance"]["completed_cycle"] == rpt_cycle
    assert result["completion_provenance"]["completed_event"] == (
        f"rpt{rpt_cycle}_full_discharge_complete"
    )
    assert result["completion_provenance"]["next_m_cycle"] is None
    assert result["scope"] == "single_0p1c_discharge"
    assert result["full_rpt_protocol_complete"] is False
    assert [spec["phase"] for spec in result["specs"]] == [
        "RPT_discharge_CC", "RPT_discharge_CV"
    ]


def test_run_rpt_batch_records_named_batch_without_releasing_m():
    from cccv_simulation.rpt_protocol import nominal_rpt_batch_plan

    runner, _ = _runner(lambda **kwargs: None)
    calls = []
    runner._run = lambda **kwargs: calls.append(kwargs) or {
        "status": "completed", "continuation_solution": _FakeSolution([object()])
    }
    batch = nominal_rpt_batch_plan(200, _fresh_reference())["batches"][0]
    provenance = {
        "cell_id": 1,
        "completed_cycle": 200,
        "completed_event": "m_cycle_complete",
        "protocol_code": "M",
        "state_kind": "pybamm_solution",
        "source": "explicit completed M200 state",
    }

    result = runner.run_rpt_batch(
        batch=batch,
        starting_solution=_FakeSolution([object()]),
        starting_state_provenance=provenance,
    )

    assert len(calls) == 1
    assert calls[0]["phase"] == "rpt_protocol_batch"
    assert calls[0]["cycle_number"] == 200
    assert calls[0]["specs"] == batch["steps"]
    completion = calls[0]["completion_provenance"]
    assert completion["completed_event"] == "rpt200_batch_complete"
    assert completion["rpt_cycle"] == 200
    assert completion["batch_index"] == 0
    assert completion["mode_c_rate"] == 0.1
    assert completion["kind"] == "pulse_point"
    assert completion["reference_id"] == "cell_1_fresh_first_logged_voltage"
    assert completion["source_matched"] is False
    assert completion["next_m_cycle"] is None
    assert completion["full_rpt_protocol_complete"] is False
    assert result["batch"] == batch
    assert result["scope"] == "single_rpt_batch"
    assert result["full_rpt_protocol_complete"] is False
    assert result["source_matched"] is False

    second_batch = nominal_rpt_batch_plan(200, _fresh_reference())["batches"][1]
    second = runner.run_rpt_batch(
        batch=second_batch,
        starting_solution=_FakeSolution([object()]),
        starting_state_provenance=completion,
    )
    assert second["status"] == "completed"
    assert calls[1]["completion_provenance"]["batch_index"] == 1
    assert calls[1]["completion_provenance"]["next_m_cycle"] is None


def test_nominal_rpt_plan_can_select_only_the_01c_measurement_mode():
    from cccv_simulation.rpt_protocol import nominal_rpt_batch_plan

    plan = nominal_rpt_batch_plan(200, _fresh_reference(), mode_c_rates=(0.1,))

    assert plan["selected_mode_rates"] == [0.1]
    assert {batch["mode_c_rate"] for batch in plan["batches"]} == {0.1}
    assert any(batch["kind"] == "pulse_point" for batch in plan["batches"])
    assert any(batch["kind"] == "full_charge" for batch in plan["batches"])
    assert any(batch["kind"] == "full_discharge" for batch in plan["batches"])

    with pytest.raises(ValueError, match="must not repeat"):
        nominal_rpt_batch_plan(200, _fresh_reference(), mode_c_rates=(0.1, 0.1))


def test_run_rpt_batch_requires_native_solution_and_sequential_provenance():
    from cccv_simulation.rpt_protocol import nominal_rpt_batch_plan

    runner, _ = _runner(lambda **kwargs: None)
    runner._run = lambda **kwargs: pytest.fail("invalid batch start must stop before execution")
    batch = nominal_rpt_batch_plan(200, _fresh_reference())["batches"][1]
    prior_batch = {
        "cell_id": 1,
        "completed_cycle": 200,
        "rpt_cycle": 200,
        "completed_event": "rpt200_batch_complete",
        "protocol_code": "DMMMM",
        "state_kind": "pybamm_solution",
        "batch_index": 0,
        "reference_id": "wrong_reference",
        "full_rpt_protocol_complete": False,
        "next_m_cycle": None,
        "source": "explicit previous batch",
    }

    with pytest.raises(ValueError, match="immediately preceding batch"):
        runner.run_rpt_batch(
            batch=batch,
            starting_solution=_FakeSolution([object()]),
            starting_state_provenance=prior_batch,
        )

    with pytest.raises(TypeError, match="explicit PyBaMM Solution"):
        runner.run_rpt_batch(
            batch=nominal_rpt_batch_plan(200, _fresh_reference())["batches"][0],
            starting_solution=object(),
            starting_state_provenance={
                "cell_id": 1,
                "completed_cycle": 200,
                "completed_event": "m_cycle_complete",
                "protocol_code": "M",
                "state_kind": "pybamm_solution",
                "source": "explicit completed M200 state",
            },
        )


def test_rpt100_anchor_batch_requires_native_full_charge_solution():
    from cccv_simulation.rpt_protocol import nominal_rpt_batch_plan

    runner, _ = _runner(lambda **kwargs: None)
    calls = []
    runner._run = lambda **kwargs: calls.append(kwargs) or {
        "status": "completed", "continuation_solution": _FakeSolution([object()])
    }
    batch = nominal_rpt_batch_plan(
        100, _fresh_reference(), anchor_at_0p1c_discharge=True,
    )["batches"][0]
    assert batch["kind"] == "full_discharge"
    provenance = _full_charge_provenance(100)

    result = runner.run_rpt_batch(
        batch=batch,
        starting_solution=_FakeSolution([object()]),
        starting_state_provenance=provenance,
    )

    assert result["status"] == "completed"
    assert calls[0]["starting_state_provenance"] == provenance
    assert calls[0]["completion_provenance"]["next_m_cycle"] is None
    assert calls[0]["completion_provenance"]["full_rpt_protocol_complete"] is False
    assert calls[0]["completion_provenance"]["mode_c_rate"] == 0.1
    second_batch = nominal_rpt_batch_plan(
        100, _fresh_reference(), anchor_at_0p1c_discharge=True,
    )["batches"][1]
    second = runner.run_rpt_batch(
        batch=second_batch,
        starting_solution=_FakeSolution([object()]),
        starting_state_provenance=calls[0]["completion_provenance"],
    )
    assert second["status"] == "completed"
    assert calls[1]["completion_provenance"]["mode_c_rate"] == 0.5
    assert calls[1]["completion_provenance"]["batch_index"] == 1
    with pytest.raises(TypeError, match="explicit PyBaMM Solution"):
        runner.run_rpt_batch(
            batch=batch,
            starting_solution=None,
            starting_state_provenance=provenance,
        )


class _FakePybammStep:
    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)


def _step_builder(**kwargs):
    return _FakePybammStep(**kwargs)


def test_make_steps_builds_named_duration_rest_and_discharge_pulse():
    runner, _ = _runner(lambda **kwargs: None)
    runner.max_step_duration = "48 hours"
    calls = []

    def rest(**kwargs):
        calls.append(("rest", kwargs))
        return _step_builder(**kwargs)

    def c_rate(value, **kwargs):
        calls.append(("c_rate", value, kwargs))
        return _step_builder(value=value, **kwargs)

    runner.pybamm.step = SimpleNamespace(rest=rest, c_rate=c_rate)
    specs = [
        {
            "phase": "rpt100_0p1c_soc_00_rest1",
            "control": "REST",
            "direction": "rest",
            "termination_kind": "duration",
            "duration_s": 600,
        },
        {
            "phase": "rpt100_0p1c_soc_00_pulse_2c_discharge",
            "control": "CC",
            "direction": "discharge",
            "c_rate": 2.0,
            "nominal_current_a": 7.0,
            "termination_kind": "duration",
            "duration_s": 10,
        },
        {
            "phase": "rpt100_0p1c_soc_00_rest2",
            "control": "REST",
            "direction": "rest",
            "termination_kind": "duration",
            "duration_s": 1200,
        },
    ]

    steps = runner._make_steps(specs)

    assert len(steps) == 3
    assert [step.description for step in steps] == [spec["phase"] for spec in specs]
    assert calls[0][0] == "rest"
    assert calls[0][1]["duration"] == "600 seconds"
    assert calls[0][1]["skip_ok"] is False
    assert calls[1][0] == "c_rate"
    assert calls[1][1] == 2.0
    assert calls[1][2]["duration"] == "10 seconds"
    assert "termination" not in calls[1][2]
    assert calls[2][1]["duration"] == "1200 seconds"


@pytest.mark.parametrize(
    "duration_s",
    [600.0, 160836.0345929644, 161081.856596848, 245.8220038836011],
)
@pytest.mark.parametrize("control", ["REST", "CC"])
def test_real_pybamm_duration_steps_preserve_float64_round_trip(duration_s, control):
    import pybamm

    runner = object.__new__(JouleMj1SevenDForward)
    runner.pybamm = pybamm
    runner.max_step_duration = "48 hours"
    spec = {
        "phase": f"duration_{control.lower()}",
        "control": control,
        "direction": "rest" if control == "REST" else "charge",
        "termination_kind": "duration",
        "duration_s": duration_s,
    }
    if control == "CC":
        spec.update(c_rate=0.02, nominal_current_a=0.07)

    step = runner._make_steps([spec])[0]

    difference_s = abs(float(step.duration) - duration_s)
    tolerance_s = 8 * np.finfo(np.float64).eps * max(1.0, duration_s)
    assert difference_s == 0.0
    assert difference_s <= tolerance_s


def test_make_steps_accepts_the_nominal_protocol_batch_shape():
    from cccv_simulation.rpt_protocol import nominal_rpt_batch_plan

    runner, _ = _runner(lambda **kwargs: None)
    runner.max_step_duration = "48 hours"
    runner.pybamm.step = SimpleNamespace(
        rest=_step_builder,
        c_rate=lambda value, **kwargs: _step_builder(value=value, **kwargs),
    )
    batch = nominal_rpt_batch_plan(200, _fresh_reference())["batches"][0]

    steps = runner._make_steps(batch["steps"])

    assert [step.description for step in steps] == [
        item["phase"] for item in batch["steps"]
    ]
    assert steps[1].duration == "600 seconds"
    assert steps[2].value == 2.0
    assert steps[2].duration == "10 seconds"
    assert steps[3].duration == "1200 seconds"


@pytest.mark.parametrize("source_voltage_v", [3.900004, 3.912345])
def test_make_steps_preserves_source_voltage_cutoff_precision(source_voltage_v):
    from cccv_simulation.rpt_protocol import cycle_step_list

    runner, _ = _runner(lambda **kwargs: None)
    runner.max_step_duration = "48 hours"
    runner.pybamm.step = SimpleNamespace(
        rest=_step_builder,
        c_rate=lambda value, **kwargs: _step_builder(value=value, **kwargs),
        voltage=lambda value, **kwargs: _step_builder(value=value, **kwargs),
    )
    specs = cycle_step_list("D")
    specs[0]["until_voltage_v"] = source_voltage_v

    steps = runner._make_steps(specs)

    assert [step.description for step in steps] == [spec["phase"] for spec in specs]
    assert [step.value for step in steps] == [-2.0, 3.9, -0.5, 4.2, 1.0, 2.5]
    assert [step.duration for step in steps] == ["48 hours"] * 6
    assert steps[0].termination == f"{source_voltage_v!r} V"
    assert float(steps[0].termination.removesuffix(" V")) == source_voltage_v
    assert steps[2].termination == "4.2 V"


@pytest.mark.parametrize("changes", [
    {"termination_kind": "event", "duration_s": 10},
    {"termination_kind": "duration", "duration_s": 0},
    {"termination_kind": "duration", "duration_s": float("nan")},
])
def test_make_steps_rejects_unqualified_or_invalid_duration(changes):
    runner, _ = _runner(lambda **kwargs: None)
    runner.pybamm.step = SimpleNamespace(rest=_step_builder)

    spec = {
        "phase": "RPT_rest",
        "control": "REST",
        "direction": "rest",
        "termination_kind": "duration",
        "duration_s": 10,
    }
    spec.update(changes)
    with pytest.raises(ValueError, match="duration"):
        runner._make_steps([spec])


class _FakeVariable:
    def __init__(self, entries):
        self.entries = np.asarray(entries, dtype=float)


class _FakeDurationSolution:
    def __init__(self, *, duration_s, current_a, termination="final time"):
        self.termination = termination
        self.t = np.array([0.0, duration_s])
        self._values = {
            "Terminal voltage [V]": [3.6, 3.6],
            "Current [A]": current_a,
            "Discharge capacity [A.h]": [0.0, 0.0],
            "Throughput capacity [A.h]": [0.0, 0.0],
        }

    def __getitem__(self, name):
        return _FakeVariable(self._values[name])


@pytest.mark.parametrize(("control", "direction", "c_rate", "current"), [
    ("REST", "rest", None, [0.0, 0.0]),
    ("CC", "discharge", 2.0, [7.0, 7.0]),
])
def test_duration_evidence_requires_final_time_exact_duration_and_expected_current(
    control, direction, c_rate, current
):
    runner, _ = _runner(lambda **kwargs: None)
    del runner._step_evidence
    spec = {
        "phase": "rpt_duration_step",
        "control": control,
        "direction": direction,
        "termination_kind": "duration",
        "duration_s": 10,
    }
    if c_rate is not None:
        spec["c_rate"] = c_rate
    step = SimpleNamespace(description=spec["phase"], tags=[spec["phase"]])

    accepted = runner._step_evidence(
        spec, step, _FakeDurationSolution(duration_s=10, current_a=current)
    )
    assert accepted["event_completed"] is True
    assert accepted["duration_matches"] is True
    assert accepted["current_matches_expected"] is True

    wrong_duration = runner._step_evidence(
        spec, step, _FakeDurationSolution(duration_s=9, current_a=current)
    )
    assert wrong_duration["event_completed"] is False
    wrong_current = runner._step_evidence(
        spec, step,
        _FakeDurationSolution(duration_s=10, current_a=[1.0, 1.0]),
    )
    assert wrong_current["event_completed"] is False
    wrong_termination = runner._step_evidence(
        spec, step,
        _FakeDurationSolution(duration_s=10, current_a=current, termination="voltage"),
    )
    assert wrong_termination["event_completed"] is False
    empty = _FakeEmptySolution()
    empty.termination = "final time"
    incomplete = runner._step_evidence(spec, step, empty)
    assert incomplete["event_completed"] is False
    assert incomplete["duration_matches"] is False


def test_duration_evidence_accounts_for_endpoint_roundoff_at_large_model_time():
    runner, _ = _runner(lambda **kwargs: None)
    del runner._step_evidence
    spec = {"phase": "pulse", "control": "CC", "direction": "discharge",
            "c_rate": 2, "termination_kind": "duration", "duration_s": 10}
    step = SimpleNamespace(description="pulse", tags=["pulse"])
    solution = _FakeDurationSolution(duration_s=10, current_a=[7, 7])
    solution.t = np.array([12345.1, np.nextafter(12355.1, np.inf)])
    evidence = runner._step_evidence(spec, step, solution)
    assert evidence["event_completed"] is True
    solution.t[-1] -= .001
    assert runner._step_evidence(spec, step, solution)["event_completed"] is False


@pytest.mark.parametrize("field,value", [
    ("rpt_cycle", 400),
    ("completed_event", "rpt200_full_charge_before_soc_pulses"),
    ("protocol_code", "M"),
    ("state_kind", "parameter_values_initial_conditions"),
    ("source", "  "),
])
def test_later_rpt_discharge_rejects_unqualified_full_charge_state(field, value):
    runner, _ = _runner(lambda **kwargs: None)
    runner._run = lambda **kwargs: pytest.fail("invalid provenance must stop before execution")
    provenance = _full_charge_provenance(200)
    provenance[field] = value

    with pytest.raises((TypeError, ValueError)):
        runner.run_rpt_discharge_conditioning(
            rpt_cycle=200,
            starting_state_provenance=provenance,
            starting_solution=_FakeSolution([object()]),
        )


def test_rpt500_is_a_discharge_checkpoint_but_not_an_m_continuation_checkpoint():
    from cccv_simulation.ageing_forward import (
        FIRST_M_CYCLE_BY_RPT,
        RPT_CONDITIONING_CYCLES,
        RPT_DISCHARGE_CYCLES,
        _m_cycle_start_provenance,
    )

    assert RPT_CONDITIONING_CYCLES == (100, 200, 300, 400)
    assert RPT_DISCHARGE_CYCLES == (100, 200, 300, 400, 500)
    assert FIRST_M_CYCLE_BY_RPT == {100: 101, 200: 201, 300: 301, 400: 401}
    with pytest.raises(ValueError, match="preceding completed"):
        _m_cycle_start_provenance({
            "cell_id": 1,
            "completed_cycle": 500,
            "completed_event": "rpt500_full_discharge_complete",
            "protocol_code": "DMMMM",
            "state_kind": "pybamm_solution",
            "source": "explicit RPT500 continuation",
        }, 501)

    runner, _ = _runner(lambda **kwargs: None)
    with pytest.raises(ValueError, match=r"cycle_number must be one of range\(101, 501\)"):
        runner.run_m_cycle(
            cycle_number=501,
            starting_solution=_FakeSolution([object()]),
            starting_state_provenance={"source": "RPT500 full-discharge state"},
        )


@pytest.mark.parametrize(("rpt_cycle", "next_cycle"), [
    (100, 101), (200, 201), (300, 301), (400, 401),
])
def test_m_cycle_requires_full_two_mode_rpt_completion(rpt_cycle, next_cycle):
    from cccv_simulation.ageing_forward import _m_cycle_start_provenance

    accepted = _two_mode_rpt_completion_provenance(rpt_cycle)
    assert _m_cycle_start_provenance(accepted, next_cycle) == accepted

    single_mode = dict(accepted)
    single_mode.update(
        completed_event=f"rpt{rpt_cycle}_full_discharge_complete",
        completed_mode_rates=[0.1],
        full_rpt_protocol_complete=False,
    )
    with pytest.raises(ValueError, match="two-mode RPT"):
        _m_cycle_start_provenance(single_mode, next_cycle)

    forged_two_event_claim = dict(accepted)
    forged_two_event_claim.update(expected_step_count=2, completed_step_count=2)
    with pytest.raises(ValueError, match="incomplete two-mode RPT counts"):
        _m_cycle_start_provenance(forged_two_event_claim, next_cycle)


def test_m_cycle_continuation_from_prior_m_cycle_keeps_its_existing_contract():
    from cccv_simulation.ageing_forward import (
        M_CYCLE_COMPLETE_EVENT,
        _m_cycle_start_provenance,
    )

    provenance = {
        "cell_id": 1,
        "completed_cycle": 152,
        "completed_event": M_CYCLE_COMPLETE_EVENT,
        "protocol_code": "M",
        "state_kind": "pybamm_solution",
        "source": "explicit completed M152 state",
    }
    assert _m_cycle_start_provenance(provenance, 153) == provenance


def _run(runner):
    return runner._run(
        key="m_cycle",
        phase="ageing_cycle",
        cycle_number=152,
        protocol_code="M",
        specs=SPECS,
        starting_solution=None,
        starting_state_provenance={"source": "fake anchor"},
        completion_provenance={"completed_cycle": 152},
    )


def test_experiment_solver_error_callback_preserves_error_logs_and_stops_continuation():
    partial = _FakeSolution([object(), object()])

    def solve(**kwargs):
        try:
            raise RuntimeError("IDA_LINESEARCH_FAIL at the third M-cycle phase")
        except RuntimeError as error:
            callback = _callback_from(kwargs)
            callback.on_experiment_error({
                "error": error,
                "cycle number": (1, 1),
                "step number": (3, 6),
                "step operating conditions": "Discharge at 1C until 2.5 V",
                "step duration": 172800.0,
            })
        return partial

    runner, _ = _runner(solve)
    result = _run(runner)

    event = result["solver_error_event"]
    assert event["exception_type"] == "RuntimeError"
    assert event["exception_message"] == "IDA_LINESEARCH_FAIL at the third M-cycle phase"
    assert "raise RuntimeError" in event["traceback"]
    assert result["failure_traceback"] == event["traceback"]
    assert event["cycle_number"] == [1, 1]
    assert event["step_number"] == [3, 6]
    assert event["step_operating_conditions"] == "Discharge at 1C until 2.5 V"
    assert event["step_duration"] == 172800.0
    assert event["failed_active_phase"] == "CC2"
    assert event["not_attempted_phases"] == ["CV2", "discharge_CC", "discharge_CV"]
    assert result["status"] == "failed"
    assert result["continuation_solution"] is None
    assert result["step_results"][2]["execution_status"] == "failed_active_phase"
    assert result["step_results"][3]["execution_status"] == "not_attempted"


def test_idaklu_failure_context_capture_is_opt_in_and_keeps_original_error(monkeypatch):
    import cccv_simulation.idaklu_diagnostic as diagnostic

    partial = _FakeSolution([object(), object()])
    calls = []

    def summarize(error, pybamm_module):
        calls.append((error, pybamm_module))
        return {"schema": "test", "status": "captured"}

    monkeypatch.setattr(diagnostic, "summarize_idaklu_failure", summarize)

    def solve(**kwargs):
        callback = _callback_from(kwargs)
        try:
            raise _FakeSolverError("original IDAKLU failure")
        except _FakeSolverError as error:
            callback.on_experiment_error({
                "error": error,
                "cycle number": (1, 1),
                "step number": (2, 6),
                "step operating conditions": "Rest for 30 minutes",
                "step duration": 1800.0,
            })
        return partial

    runner, _ = _runner(solve)
    runner.pybamm.SolverError = _FakeSolverError
    runner.capture_idaklu_failure_context = True
    result = _run(runner)

    assert len(calls) == 1
    assert calls[0][0].args == ("original IDAKLU failure",)
    assert calls[0][1] is runner.pybamm
    event = result["solver_error_event"]
    assert event["idaklu_failure_context"] == {"schema": "test", "status": "captured"}
    assert event["failed_active_phase"] == "CV1"
    assert event["exception_message"] == "original IDAKLU failure"
    assert result["failure_message"] == "_FakeSolverError: original IDAKLU failure"
    assert "original IDAKLU failure" in result["failure_traceback"]
    assert result["continuation_solution"] is None
    json.dumps(event, allow_nan=False)


def test_idaklu_failure_context_default_false_does_not_call_helper(monkeypatch):
    import cccv_simulation.idaklu_diagnostic as diagnostic

    def unexpected_call(*args, **kwargs):
        pytest.fail("default forward path must not call the IDAKLU snapshot helper")

    monkeypatch.setattr(diagnostic, "summarize_idaklu_failure", unexpected_call)

    def solve(**kwargs):
        callback = _callback_from(kwargs)
        try:
            raise _FakeSolverError("ordinary solver error")
        except _FakeSolverError as error:
            callback.on_experiment_error({
                "error": error,
                "cycle number": (1, 1),
                "step number": (2, 6),
                "step operating conditions": "Rest for 30 minutes",
            })
        return _FakeSolution([object()])

    runner, _ = _runner(solve)
    runner.pybamm.SolverError = _FakeSolverError
    result = _run(runner)

    assert "idaklu_failure_context" not in result["solver_error_event"]
    assert "idaklu_failure_context_error" not in result["solver_error_event"]
    assert result["failure_message"] == "_FakeSolverError: ordinary solver error"


def test_idaklu_failure_context_error_is_secondary_to_original_solver_error(monkeypatch):
    import cccv_simulation.idaklu_diagnostic as diagnostic

    def fail_snapshot(*args, **kwargs):
        raise LookupError("diagnostic lookup failed")

    monkeypatch.setattr(diagnostic, "summarize_idaklu_failure", fail_snapshot)

    def solve(**kwargs):
        callback = _callback_from(kwargs)
        try:
            raise _FakeSolverError("primary IDAKLU failure")
        except _FakeSolverError as error:
            callback.on_experiment_error({
                "error": error,
                "cycle number": (1, 1),
                "step number": (2, 6),
                "step operating conditions": "Rest for 30 minutes",
            })
        return _FakeSolution([object()])

    runner, _ = _runner(solve)
    runner.pybamm.SolverError = _FakeSolverError
    runner.capture_idaklu_failure_context = True
    result = _run(runner)

    event = result["solver_error_event"]
    assert event["idaklu_failure_context_error"] == {
        "exception_type": "LookupError",
        "exception_message": "diagnostic lookup failed",
    }
    assert event["exception_message"] == "primary IDAKLU failure"
    assert result["failure_message"] == "_FakeSolverError: primary IDAKLU failure"
    assert "primary IDAKLU failure" in result["failure_traceback"]
    assert result["continuation_solution"] is None


def test_callback_solver_error_forces_failure_even_if_returned_steps_look_complete():
    full = _FakeSolution([object() for _ in PHASES])

    def solve(**kwargs):
        error = RuntimeError("solver callback reported failure")
        callback = _callback_from(kwargs)
        callback.on_experiment_error({
            "error": error,
            "cycle number": (1, 1),
            "step number": (4, 6),
            "step operating conditions": "Hold at 4.2 V",
        })
        return full

    runner, _ = _runner(solve)
    result = _run(runner)

    assert result["status"] == "failed"
    assert result["all_named_events_completed"] is False
    assert result["continuation_solution"] is None
    assert result["solver_error_event"]["failed_active_phase"] == "CV2"
    assert result["step_results"][3]["event_completed"] is False
    assert result["step_results"][4]["actual_termination"] == "not_attempted"


def test_named_event_mismatch_without_solver_callback_keeps_existing_failure():
    partial = _FakeSolution([object(), object()])

    runner, _ = _runner(lambda **kwargs: partial)
    result = _run(runner)

    assert result["status"] == "failed"
    assert result["solver_error_event"] is None
    assert "NamedForwardEventError" in result["failure_message"]
    assert result["continuation_solution"] is None


def test_complete_named_events_without_solver_error_return_continuation():
    complete = _FakeSolution([object() for _ in PHASES])

    runner, _ = _runner(lambda **kwargs: complete)
    result = _run(runner)

    assert result["status"] == "completed"
    assert result["solver_error_event"] is None
    assert result["continuation_solution"] is complete


def test_exception_raised_by_solve_keeps_the_existing_exception_failure_path():
    def solve(**kwargs):
        raise ValueError("external solve failure")

    runner, _ = _runner(solve)
    result = _run(runner)

    assert result["status"] == "failed"
    assert result["solver_error_event"] is None
    assert result["failure_message"] == "ValueError: external solve failure"
    assert "raise ValueError" in result["failure_traceback"]
    assert result["continuation_solution"] is None


def test_progress_callback_emits_serializable_step_events_with_spec_mapping():
    complete = _FakeSolution([object() for _ in PHASES])
    start_logs = {
        "cycle number": (1, 1),
        "elapsed time": 1.25,
        "step number": (1, 6),
        "step operating conditions": "Charge at 0.5C until 3.8 V",
        "step duration": 172800.0,
        "experiment time": 2.0,  # Previous step's value can remain in the reused logs.
    }
    end_logs = {**start_logs, "experiment time": 2.75}
    unknown_logs = {**start_logs, "step number": (7, 6)}

    def solve(**kwargs):
        callback = _callback_from(kwargs)
        callback.on_step_start(unknown_logs)
        callback.on_step_start(start_logs)
        callback.on_step_end(end_logs)
        return complete

    runner, _ = _runner(solve)
    events = []
    runner.progress_callback = events.append
    result = _run(runner)

    assert result["status"] == "completed"
    assert [event["event"] for event in events] == [
        "solver_step_started",
        "solver_step_started", "solver_step_ended",
    ]
    assert all(event["forward_cycle_number"] == 152 for event in events)
    assert all(event["experiment_cycle_number"] == [1, 1] for event in events)
    assert events[0]["step_number"] == [7, 6]
    assert events[0]["step_index"] is None
    assert events[0]["phase"] is None
    assert events[0]["step_spec"] is None
    assert [event["step_index"] for event in events[1:]] == [0, 0]
    assert all(event["step_number"] == [1, 6] for event in events[1:])
    assert all(event["phase"] == "CC1" for event in events[1:])
    assert all(event["step_spec"] == dict(SPECS[0]) for event in events[1:])
    assert events[1]["elapsed_time"] == 1.25
    assert "experiment_time" not in events[1]
    assert events[2]["experiment_time"] == 2.75
    assert "termination" not in events[2]
    assert "event_completed" not in events[2]
    json.dumps(events)


def test_progress_callback_error_does_not_replace_original_solver_error():
    partial = _FakeSolution([object(), object()])

    def solve(**kwargs):
        callback = _callback_from(kwargs)
        callback.on_step_start({
            "cycle number": (1, 1),
            "elapsed time": 1.25,
            "step number": (3, 6),
            "step operating conditions": "Discharge at 1C until 2.5 V",
            "step duration": 172800.0,
        })
        try:
            raise RuntimeError("original IDAS failure")
        except RuntimeError as error:
            callback.on_experiment_error({
                "error": error,
                "cycle number": (1, 1),
                "step number": (3, 6),
                "step operating conditions": "Discharge at 1C until 2.5 V",
                "step duration": 172800.0,
                "experiment time": 2.0,
            })
        return partial

    events = []
    def progress_callback(event):
        events.append(event)
        if event["event"] == "pybamm_experiment_solver_error":
            raise OSError("progress write failed")

    runner, _ = _runner(solve)
    runner.progress_callback = progress_callback
    result = _run(runner)

    assert result["failure_message"] == "RuntimeError: original IDAS failure"
    assert result["solver_error_event"]["exception_message"] == "original IDAS failure"
    assert "original IDAS failure" in result["failure_traceback"]
    assert result["progress_callback_error"]["exception_type"] == "OSError"
    assert result["progress_callback_error"]["exception_message"] == "progress write failed"
    assert result["solver_error_event"]["experiment_time"] == 2.0
    assert "experiment_time" not in events[-1]


def test_progress_unknown_phase_and_nonfinite_metadata_remain_explicitly_unknown():
    complete = _FakeSolution([object() for _ in PHASES])
    def solve(**kwargs):
        _callback_from(kwargs).on_step_start({
            "cycle number": (np.int64(1), np.int64(1)),
            "step number": (0, 6), "elapsed time": float("nan"),
        })
        return complete
    runner, _ = _runner(solve)
    events = []
    runner.progress_callback = events.append
    assert _run(runner)["status"] == "completed"
    assert events[0]["phase"] is None and events[0]["step_spec"] is None
    assert events[0]["elapsed_time"] is None
    json.dumps(events, allow_nan=False)


@pytest.mark.parametrize(
    ("callback_method", "logs"),
    [
        (
            "on_step_start",
            {
                "step number": (2, 6),
                "step operating conditions": "Hold at 3.8 V",
                "step duration": 172800.0,
            },
        ),
        (
            "on_step_end",
            {
                "step number": (2, 6),
                "step operating conditions": "Hold at 3.8 V",
                "step duration": 172800.0,
                "experiment time": 2.75,
            },
        ),
    ],
)
def test_progress_callback_write_failure_stops_forward_without_continuation(
    callback_method, logs,
):
    def solve(**kwargs):
        callback = _callback_from(kwargs)
        getattr(callback, callback_method)(logs)
        pytest.fail("failed progress callback should stop the forward step")

    runner, _ = _runner(solve)
    runner.progress_callback = lambda event: (_ for _ in ()).throw(
        OSError("progress write failed")
    )
    result = _run(runner)

    assert result["status"] == "failed"
    assert result["failure_message"] == "OSError: progress write failed"
    assert result["progress_callback_error"]["exception_type"] == "OSError"
    assert result["progress_callback_error"]["exception_message"] == "progress write failed"
    assert result["continuation_solution"] is None


@pytest.mark.parametrize("active_step_number", [2, 3])
def test_non_solver_exception_uses_unended_step_start_without_observer(
    active_step_number,
):
    partial = _FakeSolution([])

    def step_logs(step_number):
        return {
            "cycle number": (1, 1),
            "step number": (step_number, len(PHASES)),
            "step operating conditions": f"fake {PHASES[step_number - 1]}",
            "step duration": 10.0,
        }

    def solve(**kwargs):
        callback = _callback_from(kwargs)
        for step_number in range(1, active_step_number):
            logs = step_logs(step_number)
            callback.on_step_start(logs)
            callback.on_step_end(logs)
        callback.on_step_start(step_logs(active_step_number))
        raise ValueError("failure during a started forward step")

    runner, _ = _runner(solve)
    runner.progress_callback = None
    result = _run(runner)

    diagnostic = result["failure_step_diagnostic"]
    failed_index = active_step_number - 1
    assert result["failure_message"] == "ValueError: failure during a started forward step"
    assert result["solver_error_event"] is None
    assert diagnostic == {
        "basis": "unended_step_start",
        "failed_step_index": failed_index,
        "failed_active_phase": PHASES[failed_index],
        "experiment_cycle_number": [1, 1],
        "step_number": [active_step_number, len(PHASES)],
    }
    assert all(row["actual_termination"] == "missing_step_solution"
               for row in result["step_results"][:failed_index])
    assert all(row["event_completed"] is False
               for row in result["step_results"][:failed_index])
    assert result["step_results"][failed_index]["actual_termination"] == "forward_exception"
    assert result["step_results"][failed_index]["execution_status"] == "failed_active_phase"
    assert result["step_results"][failed_index]["event_completed"] is False
    assert all(row.get("execution_status") == "not_attempted"
               for row in result["step_results"][failed_index + 1:])


def test_non_solver_exception_after_step_end_has_no_active_step_diagnosis():
    partial = _FakeSolution([])

    def solve(**kwargs):
        callback = _callback_from(kwargs)
        logs = {
            "cycle number": (1, 1),
            "step number": (2, len(PHASES)),
            "step operating conditions": "fake CV1",
            "step duration": 10.0,
        }
        callback.on_step_start(logs)
        callback.on_step_end({**logs, "experiment time": 10.0})
        raise ValueError("failure after step-end callback returned")

    runner, _ = _runner(solve)
    runner.progress_callback = None
    result = _run(runner)

    assert result["failure_step_diagnostic"] == {
        "basis": "last_step_ended_no_active_step",
        "failed_step_index": None,
        "failed_active_phase": None,
        "experiment_cycle_number": None,
        "step_number": None,
        "last_ended_step": {
            "experiment_cycle_number": [1, 1],
            "step_number": [2, len(PHASES)],
            "phase": "CV1",
        },
    }
    assert all(row["actual_termination"] == "missing_step_solution"
               for row in result["step_results"])
    assert all(row.get("execution_status") != "failed_active_phase"
               for row in result["step_results"])


@pytest.mark.parametrize("step_number", [0, len(PHASES) + 1])
def test_non_solver_exception_with_unmapped_started_step_stays_unknown(step_number):
    def solve(**kwargs):
        callback = _callback_from(kwargs)
        callback.on_step_start({
            "cycle number": (1, 1),
            "step number": (step_number, len(PHASES)),
            "step operating conditions": "unknown phase",
            "step duration": 10.0,
        })
        raise ValueError("failure with unmapped step number")

    runner, _ = _runner(solve)
    runner.progress_callback = None
    result = _run(runner)

    assert result["failure_step_diagnostic"]["basis"] == "unended_step_start_unmapped"
    assert result["failure_step_diagnostic"]["failed_step_index"] is None
    assert result["failure_step_diagnostic"]["failed_active_phase"] is None
    assert result["failure_step_diagnostic"]["step_number"] == [step_number, len(PHASES)]
    assert all(row["actual_termination"] == "missing_step_solution"
               for row in result["step_results"])
    assert all("execution_status" not in row for row in result["step_results"])


def test_solver_error_step_number_takes_priority_over_active_start_if_unmapped():
    def solve(**kwargs):
        callback = _callback_from(kwargs)
        callback.on_step_start({
            "cycle number": (1, 1),
            "step number": (3, len(PHASES)),
            "step operating conditions": "fake active CC2",
            "step duration": 10.0,
        })
        try:
            raise RuntimeError("original solver error")
        except RuntimeError as error:
            callback.on_experiment_error({
                "error": error,
                "cycle number": (1, 1),
                "step number": (0, len(PHASES)),
                "step operating conditions": "unmapped error step",
            })
        return _FakeSolution([])

    runner, _ = _runner(solve)
    runner.progress_callback = None
    result = _run(runner)

    assert result["failure_step_diagnostic"]["basis"] == (
        "solver_error_callback_step_number_unmapped"
    )
    assert result["failure_step_diagnostic"]["failed_step_index"] is None
    assert result["failure_step_diagnostic"]["failed_active_phase"] is None
    assert result["solver_error_event"]["step_number"] == [0, len(PHASES)]
    assert all("execution_status" not in row for row in result["step_results"])


def test_step_stderr_observer_uses_live_callback_identity_and_restores_scope(monkeypatch):
    from contextlib import contextmanager
    from cccv_simulation import idaklu_diagnostic as diagnostic

    calls = {}
    events = []
    context = {"candidate_id": 5, "rpt_cycle": 500, "batch_index": 18}

    @contextmanager
    def observe(module, **kwargs):
        calls.update(kwargs)
        calls["inside"] = True
        try:
            yield
        finally:
            calls["inside"] = False
            calls["exited"] = True

    def solve(**kwargs):
        callback = _callback_from(kwargs)
        assert calls.get("inside") is True
        callback.on_step_start({"cycle number": (1, 1), "step number": (1, 6)})
        metadata = calls["get_step_identity"](object(), (), {})
        assert metadata["step_index"] == 0
        assert metadata["phase"] == "CC1"
        calls["publish_record"]({"event": "synthetic_step_window"})
        callback.on_step_end({"cycle number": (1, 1), "step number": (1, 6)})
        assert calls["get_step_identity"](object(), (), {}) is None
        return _FakeSolution([True] * len(PHASES))

    monkeypatch.setattr(diagnostic, "observe_idaklu_step_stderr", observe)
    runner, _ = _runner(solve)
    runner.step_stderr_context = context
    runner.step_stderr_callback = events.append

    result = _run(runner)

    assert result["status"] == "completed"
    assert calls["context_identity"] == context
    assert calls["exited"] is True
    assert calls["inside"] is False
    assert events == [{"event": "synthetic_step_window"}]


def test_step_stderr_observer_is_not_entered_by_default(monkeypatch):
    from cccv_simulation import idaklu_diagnostic as diagnostic

    monkeypatch.setattr(diagnostic, "observe_idaklu_step_stderr", lambda *args, **kwargs: pytest.fail(
        "default forward must not enable stderr observation"
    ))
    runner, _ = _runner(lambda **kwargs: _FakeSolution([True] * len(PHASES)))
    assert _run(runner)["status"] == "completed"


@pytest.mark.parametrize("context,callback", [(None, lambda event: None), ({}, None), ({"candidate_id": 5}, None)])
def test_step_stderr_settings_are_validated_before_model_construction(context, callback):
    with pytest.raises((TypeError, ValueError), match="step_stderr"):
        JouleMj1SevenDForward(
            full_parameter_values={}, log10_7d_parameters=[], solver=None,
            step_stderr_context=context, step_stderr_callback=callback,
        )


def test_m_cycle_start_provenance_accepts_generic_cell_and_stage_code():
    from cccv_simulation.ageing_forward import _m_cycle_start_provenance

    provenance = {
        "cell_id": 7,
        "completed_cycle": 152,
        "completed_event": "m_cycle_complete",
        "protocol_code": "D",
        "state_kind": "pybamm_solution",
        "source": "explicit completed generic D cycle",
    }
    assert _m_cycle_start_provenance(
        provenance, 153, cell_id=7, protocol_code="D", history_code="DMDMH",
    ) == provenance
    with pytest.raises(ValueError, match="explicit cell PyBaMM Solution"):
        _m_cycle_start_provenance(
            provenance, 153, cell_id=8, protocol_code="D", history_code="DMDMH",
        )


# ---------------------------------------------------------------------------
# Issue #33 Track C — action-conditioned degradation predictor, OOD fallback,
# tree-scaled conformal uncertainty, and scientific trajectory metrics.
# ---------------------------------------------------------------------------

def _track_c_support_domain(ood_detector=None, reject_multiplier=2.0):
    transitions = {
        "RPT100_stage1_to_2": {
            "matrix": {
                "M": {"M": 0, "D": 0, "H": 0},
                "D": {"M": 19, "D": 19, "H": 19},
                "H": {"M": 0, "D": 0, "H": 0},
            }
        },
        "RPT200_stage2_to_3": {
            "matrix": {
                "M": {"M": 6, "D": 7, "H": 6},
                "D": {"M": 6, "D": 6, "H": 7},
                "H": {"M": 7, "D": 6, "H": 6},
            }
        },
    }
    return ActionSupportDomain(
        ("M", "D", "H"), transitions, ood_detector=ood_detector, reject_multiplier=reject_multiplier
    )


def _track_c_predictor(point_predictor, *, ood_detector=None, conformal=None, reject_multiplier=2.0):
    return ActionConditionedDegradationPredictor(
        None,
        _track_c_support_domain(ood_detector, reject_multiplier),
        conformal,
        point_predictor=point_predictor,
    )


def test_unobserved_action_codes_fail_closed_without_touching_nominal_model():
    calls = []

    def point_predictor(**kwargs):
        calls.append(kwargs)
        return -0.4

    predictor = _track_c_predictor(point_predictor)
    for bad_action in ("X", "MSCC"):
        result = predictor.predict(
            stage1_features={"fade_seed": 0.4},
            stage2_features={"q_start_norm": 0.9},
            start_rpt_cycle=200,
            proposed_action=bad_action,
            executed_history=("D", "M"),
            m1_e0_ah=0.0,
        )
        assert result["ood_report"]["policy"] == "reject_unobserved_action"
        assert result["fallback_applied"] is True
        assert result["point_prediction_ah"] is None
        assert result["assimilation_regime"] == "rejected_unobserved_action"
    assert calls == []  # the nominal model / point predictor was never invoked


def test_online_assimilation_rejects_simulated_or_cross_action_observations():
    calls = []

    def point_predictor(**kwargs):
        calls.append(kwargs)
        return -0.4

    predictor = _track_c_predictor(point_predictor)
    base = dict(
        stage1_features={"fade_seed": 0.4},
        stage2_features={"q_start_norm": 0.9},
        start_rpt_cycle=200,
        proposed_action="D",
        executed_history=("D", "M"),
        m1_e0_ah=0.0,
        horizon_k=20,
        d_sei_prev_log10=-17.5,
    )
    # Missing online observation.
    with pytest.raises(ValueError, match="online_observation"):
        predictor.predict(**base)
    # Cross-action real retention must not feed a counterfactual branch.
    with pytest.raises(ValueError, match="actually executed action"):
        predictor.predict(**base, online_observation={
            "require_real_observation": True,
            "observed_action": "M",
            "q_m1_ah": 3.1, "q_probe_0_ah": 3.05, "q_probe_k_ah": 3.02,
        })
    # A simulated observation or missing observation_source cannot be assimilated.
    with pytest.raises(ValueError, match="observation_source='real_observation'"):
        predictor.predict(**base, online_observation={
            "require_real_observation": True,
            "observed_action": "D",
            "observation_source": "simulated_observation",
            "q_m1_ah": 3.1, "q_probe_0_ah": 3.05, "q_probe_k_ah": 3.02,
        })
    with pytest.raises(ValueError, match="observation_source='real_observation'"):
        predictor.predict(**base, online_observation={
            "require_real_observation": True,
            "observed_action": "D",
            "q_m1_ah": 3.1, "q_probe_0_ah": 3.05, "q_probe_k_ah": 3.02,
        })
    assert calls == []


def test_online_stage1_features_come_from_the_accepted_real_window():
    from dataclasses import replace

    from cccv_simulation.twin_observation import QVObsRecord, TwinBeliefState, TwinObservationHistory

    qv = np.column_stack((np.linspace(0, 0.88, 100), np.linspace(1, 0, 100)))
    capacities = {cycle: 3.3 - 0.001 * cycle for cycle in range(1, 223)}
    identity = {"cell_id": 8, "trajectory_id": "test:8"}
    history = TwinObservationHistory(
        ("D", "M"), {100: QVObsRecord(qv, 3.14, 100), 200: QVObsRecord(qv, 3.09, 200)},
        capacities, {c: "real_observation" for c in capacities}, frozenset(), 222,
        executed_action_by_cycle={c: "D" for c in range(201, 223)}, **identity,
    )
    belief = TwinBeliefState(None, None, 220, None, **identity)
    predictor = _track_c_predictor(lambda **kw: kw["stage1_features"]["q1c_r_plus_K"])
    kwargs = dict(
        stage1_features={"untrusted_precomputed_feature": 999.0}, stage2_features={},
        start_rpt_cycle=200, proposed_action="D", executed_history=("D", "M"),
        m1_e0_ah=0.0, horizon_k=20, d_sei_prev_log10=-17.5, belief_state=belief,
        execution_history=history,
        online_observation={"observed_action": "D", "observation_source": "real_observation"},
    )
    baseline = predictor.predict(**kwargs, observation_history=history)
    changed_future = replace(history, retention_1c_ah={**capacities, 221: 1.5})
    changed_window = replace(history, retention_1c_ah={**capacities, 220: 2.9})
    assert baseline["point_prediction_ah"] == capacities[220]
    assert predictor.predict(**kwargs, observation_history=changed_future)["point_prediction_ah"] == capacities[220]
    assert predictor.predict(**kwargs, observation_history=changed_window)["point_prediction_ah"] == 2.9
    with pytest.raises(ValueError):
        predictor.predict(**kwargs, observation_history=replace(history, cell_id=9))
    live_ref = SimpleNamespace(last_accepted_cycle=220, cell_id=8, model_time_s=1000.0)
    stale = replace(belief, physical_state_ref=live_ref, model_time_s=1000.0)
    live_ref.last_accepted_cycle = 221
    with pytest.raises(ValueError, match="current_cycle differs from native reference"):
        predictor.predict(**{**kwargs, "belief_state": stale}, observation_history=history)


def test_full_prefix_ood_and_fallback_without_calibrator_fail_closed():
    from identification_7d.action_conditioned_degradation import (
        ActionConditionedDegradationPredictor,
        ActionSupportDomain,
        POLICY_CONSERVATIVE_FALLBACK,
    )

    # Register only two histories: DMMHM and DDDHH -> H->M @ RPT400 has count=1, but DDDH->M has prefix count=0.
    domain = ActionSupportDomain.from_histories([("D", "M", "M", "H", "M"), ("D", "D", "D", "H", "H")])
    ood = domain.assess_action_and_feature_support(("D", "D", "D", "H"), "M", 400)
    assert ood["transition_count"] == 1
    assert ood["prefix_count"] == 0
    assert ood["prefix_observed"] is False
    assert ood["is_ood"] is True
    assert ood["policy"] == POLICY_CONSERVATIVE_FALLBACK
    assert domain.assess_action_and_feature_support(("H",), "M", 400)["policy"] == "reject"

    # Without a conformal calibrator, conservative fallback must reject rather than return raw uncalibrated output.
    calls = []
    predictor = ActionConditionedDegradationPredictor(
        model=None,
        point_predictor=lambda **kw: calls.append(kw) or -0.05,
        support_domain=domain,
        conformal=None,
    )
    out = predictor.predict(
        stage1_features={"fade_seed": 0.5},
        stage2_features={"q_start_norm": 0.9},
        start_rpt_cycle=400,
        proposed_action="M",
        executed_history=("D", "D", "D", "H"),
        m1_e0_ah=0.0,
    )
    assert out["point_prediction_ah"] is None
    assert out["assimilation_regime"] == "rejected_no_fallback_calibrator"
    assert calls == []


def test_archived_audit_without_complete_prefix_counts_falls_back():
    from identification_7d.action_conditioned_degradation import (
        ActionSupportDomain,
        POLICY_CONSERVATIVE_FALLBACK,
        POLICY_OK,
    )

    # Historical archives contain transition marginals and truncated examples,
    # but no complete count for the queried DDDH -> M prefix.
    archived_part1 = {
        "transitions": {
            "RPT400_stage4_to_5": {"matrix": {"H": {"M": 6}}},
        },
        "prefix_coverage": {"len_5": {"n_prefixes": 14, "coverage": 0.25}},
        "counterfactual_branching_support": {
            "example_prefix_counts": {"DDDH->M": 0},
        },
    }
    archived_domain = ActionSupportDomain.from_audit_part1(archived_part1)
    archived_result = archived_domain.assess_action_and_feature_support(
        ("D", "D", "D", "H"), "M", 400
    )
    assert archived_result["transition_count"] == 6
    assert archived_result["prefix_count"] is None
    assert archived_result["prefix_observed"] is None
    assert archived_result["in_action_support"] is False
    assert archived_result["policy"] == POLICY_CONSERVATIVE_FALLBACK

    # A directly constructed domain with no prefix table explicitly retains the
    # historical transition-only behavior used by the per-interval predictor.
    transition_only = ActionSupportDomain(
        ("M", "D", "H"),
        {"RPT200_stage2_to_3": {"M": {"D": 1}}},
    )
    transition_result = transition_only.assess_action_and_feature_support(
        ("D", "M"), "D", 200
    )
    assert transition_result["in_action_support"] is True
    assert transition_result["policy"] == POLICY_OK


def test_k0_open_loop_counterfactual_switch_does_not_read_future_observation():
    calls = []

    def point_predictor(**kwargs):
        calls.append(kwargs)
        return -float(kwargs["stage1_features"]["fade_seed"])

    predictor = _track_c_predictor(point_predictor)
    result_d = predictor.predict(
        stage1_features={"fade_seed": 0.6},
        stage2_features={"q_start_norm": 0.9},
        start_rpt_cycle=200,
        proposed_action="D",
        executed_history=("D", "M"),
        m1_e0_ah=0.0,
    )
    result_h = predictor.predict(
        stage1_features={"fade_seed": 0.9},
        stage2_features={"q_start_norm": 0.9},
        start_rpt_cycle=200,
        proposed_action="H",
        executed_history=("D", "M"),
        m1_e0_ah=0.0,
    )
    assert result_d["point_prediction_ah"] == -0.6
    assert result_h["point_prediction_ah"] == -0.9
    assert result_d["assimilation_regime"] == "autonomous_open_loop"
    # No online observation was required or read for the open-loop branch.
    for call in calls:
        assert call["horizon_k"] == 0
        assert call["online_observation"] is None


def test_tree_scaled_conformal_calibration_and_coverage_parsing():
    rng = np.random.default_rng(0)
    features = [[float(i), float(i % 3)] for i in range(40)]
    # Heteroscedastic residuals: larger spread for larger first feature.
    residuals = [rng.normal(0.0, 0.2 + 0.05 * (i % 10)) for i in range(40)]
    named = [dict(zip(("cycle", "protocol"), row)) for row in features]
    conformal = TreeScaledConformalCalibration.fit(
        named[20:], residuals[20:],
        scale_features=named[:20], scale_residuals_ah=residuals[:20],
        scale_cell_ids=[i // 2 for i in range(20)], calibration_cell_ids=[10 + i // 2 for i in range(20)],
        feature_names=("cycle", "protocol"), nominal_coverages=(0.80, 0.90),
    )
    assert conformal.local_scale({"protocol": 2.0, "cycle": 20.0}) == conformal.local_scale([20.0, 2.0])
    scores = np.array([abs(r) / conformal.local_scale(f) for r, f in zip(residuals[20:], named[20:])])
    assert conformal.quantiles[0.90] == np.sort(scores)[18]  # ceil(21 * .90) = 19th order statistic
    with pytest.raises(ValueError, match="disjoint"):
        TreeScaledConformalCalibration.fit(
            named[20:], residuals[20:],
            scale_features=named[:20], scale_residuals_ah=residuals[:20],
            scale_cell_ids=[i // 2 for i in range(20)], calibration_cell_ids=[i // 2 for i in range(20)],
            feature_names=("cycle", "protocol"),
        )

    point = -0.5
    intervals = conformal.intervals(point, [20.0, 2.0], ood=False)
    assert intervals["uncertainty_scale_ah"] > 0.0
    assert intervals["lower_80_ah"] < point < intervals["upper_80_ah"]
    assert intervals["lower_90_ah"] < intervals["lower_80_ah"]
    assert intervals["upper_90_ah"] > intervals["upper_80_ah"]

    # Coverage parsing against synthetic truth.
    truth = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0])
    lo = truth - 1.0
    hi = truth + 1.0
    knee = np.array([True, True, False, False, False, False, False, False, True, True])
    report = evaluate_conformal_coverage(truth, lo, hi, nominal_coverage=0.8, subgroup_mask=knee)
    assert report["coverage"] == 1.0
    assert report["mean_width_ah"] == 2.0
    assert report["coverage_knee"] == 1.0
    assert report["coverage_ordinary"] == 1.0
    assert report["n_knee"] == 4 and report["n_ordinary"] == 6


def test_ood_triggered_fallback_amplifies_uncertainty():
    rng = np.random.default_rng(1)
    features = [[float(i), float(i % 3)] for i in range(40)]
    residuals = [rng.normal(0.0, 0.2) for _ in range(40)]
    conformal = TreeScaledConformalCalibration.fit(
        features[20:], residuals[20:],
        scale_features=features[:20], scale_residuals_ah=residuals[:20],
        scale_cell_ids=list(range(20)), calibration_cell_ids=list(range(20, 40)),
    )
    detector = MahalanobisOODDetector.fit(features, threshold_quantile=0.9)

    calls = []

    def point_predictor(**kwargs):
        calls.append(kwargs)
        return -0.4

    # Large reject_multiplier so a clearly OOD feature yields conservative fallback,
    # not hard reject; this isolates the uncertainty-amplification contract.
    predictor = _track_c_predictor(
        point_predictor, ood_detector=detector, conformal=conformal, reject_multiplier=1e9
    )
    result = predictor.predict(
        stage1_features={"fade_seed": 0.4},
        stage2_features={"q_start_norm": 0.9},
        start_rpt_cycle=200,
        proposed_action="D",
        executed_history=("D", "M"),
        m1_e0_ah=0.0,
        feature_support_vector=[500.0, 9000.0],  # far outside dev support
    )
    assert result["ood_report"]["is_ood"] is True
    assert result["ood_report"]["policy"] == "conservative_fallback_with_inflated_uncertainty"
    assert result["fallback_applied"] is True
    assert result["point_prediction_ah"] == -0.4
    assert result["prediction_domain"] == "out_of_domain_proxy"
    assert result["decision_eligible"] is False
    assert calls == [calls[0]] and len(calls) == 1
    # Uncertainty width is larger under OOD than a matching in-distribution query.
    id_result = predictor.predict(
        stage1_features={"fade_seed": 0.4},
        stage2_features={"q_start_norm": 0.9},
        start_rpt_cycle=200,
        proposed_action="D",
        executed_history=("D", "M"),
        m1_e0_ah=0.0,
        feature_support_vector=[1.0, 1.0],
    )
    assert id_result["ood_report"]["is_ood"] is False
    assert id_result["decision_eligible"] is True
    assert (
        result["upper_80_ah"] - result["lower_80_ah"]
        > id_result["upper_80_ah"] - id_result["lower_80_ah"]
    )


def test_severe_feature_ood_rejects_without_calling_model():
    rng = np.random.default_rng(2)
    features = [[float(i), float(i % 3)] for i in range(40)]
    detector = MahalanobisOODDetector.fit(features, threshold_quantile=0.9)
    calls = []

    def point_predictor(**kwargs):
        calls.append(kwargs)
        return -0.4

    predictor = _track_c_predictor(point_predictor, ood_detector=detector)
    result = predictor.predict(
        stage1_features={"fade_seed": 0.4},
        stage2_features={"q_start_norm": 0.9},
        start_rpt_cycle=200,
        proposed_action="D",
        executed_history=("D", "M"),
        m1_e0_ah=0.0,
        feature_support_vector=[5000.0, 90000.0],  # astronomically far outside support
    )
    assert result["ood_report"]["policy"] == "reject"
    assert result["point_prediction_ah"] is None
    assert result["assimilation_regime"] == "rejected"
    assert calls == []


def test_1c_trajectory_allows_reversible_recovery_and_never_fabricates_01c_labels():
    n = 100
    # Reversible recovery: Q[201] > Q[200] at the RPT boundary.
    capacities = {200: 3.10}
    for t in range(1, 101):
        capacities[200 + t] = 3.25 - 0.10 * (t / 100.0) ** 2
    metrics = evaluate_1c_cycle_trajectory(capacities, start_rpt_cycle=200)
    assert metrics["jump_J_mah"] > 0.0  # positive boundary jump is reported, not rejected
    assert metrics["e10_mah"] >= 0.0
    assert metrics["slope_10_50_mah_cyc"] <= 0.0
    assert metrics["knee_depth_min_d2_mah"] < 0.0
    # No 0.1C supervision keys are fabricated.
    assert "q_0p1c" not in metrics and "dq_01c_mah" not in metrics


def test_1c_trajectory_missing_cycle_raises_without_guessing():
    capacities = {200: 3.1, **{200 + t: 3.0 for t in range(1, 100)}}
    with pytest.raises(ValueError, match="cycle 300 is required"):
        evaluate_1c_cycle_trajectory(capacities, start_rpt_cycle=200)


def test_multi_interval_rollout_accumulates_without_intermediate_correction():
    predicted = {
        100: np.array([3.10, 3.11]),
        200: np.array([3.05, 3.06]),
        300: np.array([2.90, 2.92]),
    }
    observed = {
        100: np.array([3.10, 3.10]),
        200: np.array([3.02, 3.03]),
        300: np.array([2.80, 2.82]),
    }
    report = evaluate_multi_interval_rollout_errors(predicted, observed)
    assert report["no_intermediate_truth_correction"] is True
    assert report["terminal_node"] == 300
    assert report["terminal_cumulative_error_ah"] == pytest.approx(0.10, abs=1e-9)
    assert len(report["per_node"]) == 3
    assert report["per_node"][-1]["bias_ah"] == pytest.approx(0.10, abs=1e-9)


def test_predictor_science_boundary_fields_are_declared():
    predictor = _track_c_predictor(lambda **kwargs: -0.4)
    metadata = predictor.metadata()
    assert metadata["active_physical_axes"] == ["log10_D_sei"]
    assert metadata["fixed_physical_axes"] == 6
    assert metadata["parabolic_sei_q0_ah"] == pytest.approx(0.100, abs=1e-9)
    assert metadata["second_mechanism_supported"] is False
    assert metadata["parameter_truth_available"] is False
    assert metadata["verdict_emitted"] is False
