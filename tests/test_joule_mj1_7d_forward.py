"""Forward-runner diagnostics tests using a fake experiment simulation."""

from types import SimpleNamespace

import pytest

from degradation.joule_mj1_7d_forward import JouleMj1SevenDForward


class _FakeEmptySolution:
    pass


class _FakeCallback:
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


def test_rpt100_keeps_its_explicit_parameter_state_start_contract():
    from degradation.joule_mj1_7d_forward import (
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
    assert result["completion_provenance"]["next_m_cycle"] == 101


@pytest.mark.parametrize(("rpt_cycle", "next_m_cycle"), [(200, 201), (500, None)])
def test_rpt_discharge_accepts_only_explicit_full_charge_after_pulses_and_sets_next_cycle(
    rpt_cycle, next_m_cycle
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
    assert result["completion_provenance"]["next_m_cycle"] == next_m_cycle
    assert [spec["phase"] for spec in result["specs"]] == [
        "RPT_discharge_CC", "RPT_discharge_CV"
    ]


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
    from degradation.joule_mj1_7d_forward import (
        FIRST_M_CYCLE_BY_RPT,
        RPT_CONDITIONING_CYCLES,
        RPT_DISCHARGE_CYCLES,
        _m_cycle_start_provenance,
    )

    assert RPT_CONDITIONING_CYCLES == (100, 200, 300, 400)
    assert RPT_DISCHARGE_CYCLES == (100, 200, 300, 400, 500)
    assert FIRST_M_CYCLE_BY_RPT == {100: 101, 200: 201, 300: 301, 400: 401}
    with pytest.raises(ValueError, match="preceding completed M cycle"):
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
