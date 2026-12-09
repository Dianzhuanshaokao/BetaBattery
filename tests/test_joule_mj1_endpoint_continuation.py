"""Unit tests for mapping adopted 11D/7D coordinates into CCCV candidates."""

from types import SimpleNamespace

import pytest

from cccv_simulation.endpoint_continuation import prepare_endpoint_targets


def test_prepare_endpoint_targets_builds_one_candidate_and_forward():
    parameter_values = object()
    builder_calls = []
    forward_calls = []

    def candidate_builder(**kwargs):
        builder_calls.append(kwargs)
        return SimpleNamespace(parameter_values=parameter_values)

    def forward_factory(values, seven_d):
        forward_calls.append((values, seven_d))
        return "corrected-forward"

    request = SimpleNamespace(
        sampling_parameter_names=tuple(f"p{i}" for i in range(11)),
        physical_parameters_by_name={f"p{i}": float(i) for i in range(11)},
    )
    seven_d = tuple(-10.0 - index for index in range(7))

    target = prepare_endpoint_targets(
        request=request,
        source_parameter_values="source-parameters",
        seven_d_log10_values=seven_d,
        seven_d_role="interval_posterior_mean",
        sei_reference_thickness_m=4.8e-9,
        accessible_fraction=0.97,
        reference={"reference_id": "r1"},
        rpt_run_kwargs={"boundary": "b"},
        engine_kwargs={"solver_factory": "s"},
        forward_factory=forward_factory,
        candidate_builder=candidate_builder,
    )

    assert len(builder_calls) == 1
    call = builder_calls[0]
    assert call["source_parameter_values"] == "source-parameters"
    assert call["sampling_parameter_names"] == request.sampling_parameter_names
    assert call["physical_parameters_by_name"] == request.physical_parameters_by_name
    assert call["seven_d_log10_values"] == seven_d
    assert call["seven_d_role"] == "interval_posterior_mean"
    assert call["sei_reference_thickness_m"] == 4.8e-9

    assert forward_calls == [(parameter_values, seven_d)]
    assert target.forward == "corrected-forward"
    assert target.candidate.parameter_values is parameter_values
    assert target.engine_kwargs["candidate"] is target.candidate
    assert target.rpt_run_kwargs["full_parameter_values"] is parameter_values
    assert target.rpt_run_kwargs["log10_7d_parameters"] == seven_d
    assert target.accessible_fraction == 0.97
    assert target.reference == {"reference_id": "r1"}


def test_prepare_endpoint_targets_preserves_native_7d_through_reload_then_targets_engine():
    builder_calls = []
    forward_calls = []

    def candidate_builder(**kwargs):
        builder_calls.append(kwargs)
        role = kwargs["seven_d_role"]
        return SimpleNamespace(parameter_values=f"parameters-{role}", seven_d_role=role)

    def forward_factory(values, seven_d):
        forward_calls.append((values, seven_d))
        return f"forward-{values}"

    request = SimpleNamespace(
        sampling_parameter_names=tuple(f"p{i}" for i in range(11)),
        physical_parameters_by_name={f"p{i}": float(i) for i in range(11)},
    )
    native_seven_d = tuple(-18.0 - i for i in range(7))
    posterior_seven_d = tuple(-17.0 - i for i in range(7))
    target = prepare_endpoint_targets(
        request=request,
        source_parameter_values="native-parameter-values",
        seven_d_log10_values=posterior_seven_d,
        seven_d_role="posterior_validation_draw",
        sei_reference_thickness_m=4.8e-9,
        accessible_fraction=0.97,
        reference={"reference_id": "r1"},
        rpt_run_kwargs={"boundary": "b"},
        engine_kwargs={"solver_factory": "s"},
        forward_factory=forward_factory,
        rpt_tail_seven_d_log10_values=native_seven_d,
        rpt_tail_seven_d_role="native_checkpoint_preserved",
        candidate_builder=candidate_builder,
    )

    assert [call["seven_d_role"] for call in builder_calls] == [
        "posterior_validation_draw",
        "native_checkpoint_preserved",
    ]
    assert target.candidate.seven_d_role == "posterior_validation_draw"
    assert target.forward == "forward-parameters-native_checkpoint_preserved"
    assert forward_calls == [("parameters-native_checkpoint_preserved", native_seven_d)]
    assert target.rpt_run_kwargs["full_parameter_values"] == "parameters-native_checkpoint_preserved"
    assert target.rpt_run_kwargs["log10_7d_parameters"] == native_seven_d
    assert target.rpt_run_kwargs["_endpoint_rpt_tail_seven_d_role"] == "native_checkpoint_preserved"
    assert target.engine_kwargs["candidate"].seven_d_role == "posterior_validation_draw"


def test_prepare_endpoint_targets_rejects_a_wrong_seven_d_length():

    with pytest.raises(ValueError, match="seven"):
        prepare_endpoint_targets(
            request=SimpleNamespace(),
            source_parameter_values=None,
            seven_d_log10_values=(-18.0,),
            seven_d_role="interval_posterior_mean",
            sei_reference_thickness_m=4.8e-9,
            accessible_fraction=0.97,
            reference={},
            rpt_run_kwargs={},
            engine_kwargs={},
            forward_factory=lambda values, seven_d: None,
            candidate_builder=lambda **kwargs: None,
        )


def _counterfactual_checkpoint_engine():
    from types import SimpleNamespace
    from cccv_simulation.cccv_engine import JouleMj1CCCVEngine
    from cccv_simulation.dryout_bridge import DryoutBoundary
    from cccv_simulation.wetted_domain import SolidLithiumInventory
    from cccv_simulation.wetted_domain_boundary import AccessibleDomainBoundary
    from cccv_simulation.wetted_domain_forward import WettedDomainHandoff

    solid = SolidLithiumInventory(0, 0, 0, 0, 0, 0)
    local = DryoutBoundary(1e-6, 1e-6, 0, .01, .001, 0, 0, 1)
    boundary = AccessibleDomainBoundary(1, 0, local, solid)
    handoff = WettedDomainHandoff(1, 1, .01, .01, 1e-6, solid)
    candidate = SimpleNamespace(
        seven_d_log10_values=tuple(-18.0 - i for i in range(7)),
        parameter_values={"Initial SEI thickness [m]": 5e-9},
    )
    engine = JouleMj1CCCVEngine(
        candidate=candidate, state={"native": [1]}, boundary=boundary,
        pending_handoff=handoff, mechanical_lam_increment_mol=2e-9,
        model_time_s=123.0,
        state_provenance={
            "cell_id": 8, "rpt_cycle": 100, "completed_cycle": 100,
            "completed_event": "rpt100_two_mode_protocol_complete",
            "full_rpt_protocol_complete": True, "next_m_cycle": 101,
            "scope": "conditioned_rpt100_tail", "state_kind": "pybamm_solution",
        },
        protocol_history="DMMMM", solver_factory=lambda: None, var_pts={"x": 1},
        amount_tolerance_mol=1e-10, volume_tolerance_m3=1e-12,
        ec_partial_molar_volume_m3_mol=1e-5,
    )
    return engine, candidate


def test_counterfactual_fork_is_independent_and_requires_explicit_actions():
    engine, _ = _counterfactual_checkpoint_engine()
    branch = engine.fork_counterfactual(action_sequence=("M", "H"))
    assert branch._state is not engine._state
    assert branch.boundary is not engine.boundary
    assert branch._pending_handoff is not engine._pending_handoff
    assert branch._state_provenance == engine.state_provenance
    assert branch._trajectory == engine._trajectory
    assert branch.parameter_values is not engine.parameter_values
    assert branch._counterfactual_planned_actions == ["M", "H"]
    assert engine.last_accepted_cycle == 100
    with pytest.raises(ValueError, match="exactly one"):
        engine.fork_counterfactual()


def test_counterfactual_checkpoint_roundtrip_and_nominal_rejection(tmp_path, monkeypatch):
    import json
    from cccv_simulation.cccv_engine import (
        JouleMj1CCCVEngine, validate_counterfactual_cccv_checkpoint_provenance,
        validate_nominal_cccv_checkpoint_provenance,
    )
    from cccv_simulation.endpoint_state import save_endpoint_checkpoint
    from cccv_simulation.rpt_protocol import ContinuousCCCVAction

    engine, candidate = _counterfactual_checkpoint_engine()
    continuous_action = ContinuousCCCVAction(2.0, 3.925, "A1")
    action_history = ["M", continuous_action.to_record()]
    provenance = {
        "cell_id": 8, "rpt_cycle": 200, "completed_cycle": 200,
        "completed_event": "rpt200_two_mode_protocol_complete",
        "full_rpt_protocol_complete": True, "next_m_cycle": 201,
        "scope": "counterfactual_simulated", "state_kind": "pybamm_solution",
        "protocol_mode": "counterfactual_cccv", "is_counterfactual": True,
        "checkpoint_origin": "counterfactual_simulated", "nominal_history_matched": False,
        "upstream_protocol_mode": "counterfactual_cccv",
        "counterfactual_action_history": action_history,
    }
    path = save_endpoint_checkpoint(tmp_path, {
        "cell_id": 8, "rpt_cycle": 200,
        "batch": {"cell_id": 8, "rpt_cycle": 200, "kind": "simulated_two_mode_complete"},
        "provenance": provenance, "solution": {"native": [2]},
        "boundary": engine.boundary, "handoff": engine._pending_handoff,
        "mechanical_lam_increment_mol": 4e-9, "model_time_s": 987.0,
        "seven_d_log10_values": candidate.seven_d_log10_values,
        "sei_reference_thickness_m": 5e-9,
    })
    metadata = json.loads(path.read_text())
    assert validate_counterfactual_cccv_checkpoint_provenance(
        metadata, cell_id=8, rpt_cycle=200, expected_action_history=action_history,
    )["status"] == "accepted"
    with pytest.raises(ValueError, match="counterfactual"):
        validate_nominal_cccv_checkpoint_provenance(
            metadata, cell_id=8, rpt_cycle=200, protocol_history="DMMMM",
            source_evidence={"cycle_records": []},
        )
    with pytest.raises(ValueError):
        JouleMj1CCCVEngine.from_nominal_checkpoint(
            path, cell_id=8, rpt_cycle=200, protocol_history="DMMMM",
            target_builder=lambda *_: None, source_evidence={"cycle_records": []},
        )

    restored = JouleMj1CCCVEngine.from_counterfactual_checkpoint(
        path, candidate=candidate, protocol_history="DMMMM", solver_factory=lambda: None,
        var_pts={"x": 1}, amount_tolerance_mol=1e-10, volume_tolerance_m3=1e-12,
        ec_partial_molar_volume_m3_mol=1e-5, expected_action_history=action_history,
    )
    assert restored.model_time_s == 987.0
    assert restored.mechanical_lam_increment_mol == 4e-9
    assert restored.sei_reference_thickness_m == 5e-9
    assert restored.last_accepted_cycle == 200
    assert restored._counterfactual_action_history == action_history
    assert restored.state == {"native": [2]}

    from cccv_simulation.cccv_engine import JouleMj1CCCVEngine
    def fake_cycle(self, cycle_number, *, explicit_protocol_code=None, explicit_action=None):
        action_code = "CONTINUOUS" if explicit_action is not None else explicit_protocol_code
        history_entry = explicit_action.to_record() if explicit_action is not None else explicit_protocol_code
        self._state = {"cycle": cycle_number, "action": history_entry}
        self._state_provenance = {
            **dict(self._state_provenance), "completed_cycle": cycle_number,
            "protocol_code": action_code, "completed_event": "m_cycle_complete",
        }
        self._model_time_s += 20.0
        self.mechanical_lam_increment_mol += 2e-12
        self._counterfactual_action_history.append(history_entry)
        record = {"status": "completed", "accepted_for_continuation": True,
                  "cycle_number": cycle_number, "protocol_code": action_code}
        self._trajectory.append(record)
        return record
    monkeypatch.setattr(JouleMj1CCCVEngine, "run_cycle", fake_cycle)
    reloaded = JouleMj1CCCVEngine.from_counterfactual_checkpoint(
        path, candidate=candidate, protocol_history="DMMMM", solver_factory=lambda: None,
        var_pts={"x": 1}, amount_tolerance_mol=1e-10, volume_tolerance_m3=1e-12,
        ec_partial_molar_volume_m3_mol=1e-5,
    )
    restored.run_continuous_action_interval([continuous_action])
    reloaded.run_continuous_action_interval([continuous_action])
    restored.run_counterfactual_interval(cycles=2, protocol_code="H")
    reloaded.run_counterfactual_interval(cycles=2, protocol_code="H")
    assert restored.state == reloaded.state
    assert restored.model_time_s == reloaded.model_time_s
    assert restored.mechanical_lam_increment_mol == reloaded.mechanical_lam_increment_mol
    assert restored.state_provenance == reloaded.state_provenance
    assert restored._counterfactual_action_history == reloaded._counterfactual_action_history


def test_counterfactual_rollout_requires_explicit_domain_and_stops_at_limit():
    from cccv_simulation.twin_rollout import run_multi_interval_counterfactual_rollout

    engine, _ = _counterfactual_checkpoint_engine()
    with pytest.raises(ValueError, match="RPT500"):
        run_multi_interval_counterfactual_rollout(
            engine, interval_actions=("M", "D", "H", "M", "D"), cycles_per_interval=100,
        )
    with pytest.raises(ValueError, match="max_intervals"):
        run_multi_interval_counterfactual_rollout(
            engine, interval_actions=("M", "D"), cycles_per_interval=300,
            allow_beyond_rpt500=True,
        )


def test_counterfactual_rpt_input_accepts_explicit_native_action_provenance():
    from cccv_simulation.rpt_protocol import _incoming_state
    from cccv_simulation.rpt_protocol import ContinuousCCCVAction

    action = ContinuousCCCVAction(2.0, 3.925, "A1")
    provenance = {
        "cell_id": 8, "completed_cycle": 200, "completed_event": "m_cycle_complete",
        "protocol_code": "CONTINUOUS", "state_kind": "pybamm_solution",
        "protocol_mode": "counterfactual_cccv", "is_counterfactual": True,
        "upstream_protocol_mode": "counterfactual_cccv", "incoming_protocol_code": "CONTINUOUS",
        "continuous_action": action.to_record(),
    }
    _incoming_state(
        200, False, object(), provenance, cell_id=8, history_code="DMMMM",
        incoming_protocol_mode="counterfactual_cccv",
    )
    with pytest.raises(ValueError, match="completed native CCCV"):
        _incoming_state(
            200, False, object(), {**provenance, "completed_cycle": 100}, cell_id=8,
            history_code="DMMMM", incoming_protocol_mode="counterfactual_cccv",
        )


def test_simulated_rpt_checkpoint_can_reload_and_failed_rpt_does_not_mutate(tmp_path, monkeypatch):
    from cccv_simulation.cccv_engine import JouleMj1CCCVEngine
    from cccv_simulation.rpt_protocol import ContinuousCCCVAction
    import cccv_simulation.rpt_protocol as rpt_module

    engine, candidate = _counterfactual_checkpoint_engine()
    continuous_action = ContinuousCCCVAction(2.0, 3.925, "A1")
    action_history = ["M", continuous_action.to_record()]
    engine._state_provenance.update(
        completed_cycle=200, rpt_cycle=200, completed_event="m_cycle_complete",
        protocol_code="CONTINUOUS", upstream_protocol_mode="counterfactual_cccv",
        protocol_mode="counterfactual_cccv", is_counterfactual=True,
        nominal_history_matched=False, continuous_action=continuous_action.to_record(),
    )
    engine._model_time_s = 400.0
    engine._counterfactual_action_history = list(action_history)
    before_rpt = engine.fork_continuous_actions([continuous_action])

    def fake_rpt(**kwargs):
        return {
            "status": "completed", "full_rpt_protocol_complete": True,
            "completed_model_time_s": 50.0, "continuation_solution": {"native": "rpt200"},
            "continuation_state_provenance": {
                "cell_id": 8, "rpt_cycle": 200, "completed_cycle": 200,
                "completed_event": "rpt200_two_mode_protocol_complete",
                "full_rpt_protocol_complete": True, "next_m_cycle": 201,
                "completed_mode_rates": [0.1, 0.5],
                "state_kind": "pybamm_solution", "protocol_mode": "counterfactual_cccv",
                "is_counterfactual": True, "checkpoint_origin": "counterfactual_simulated",
                "nominal_history_matched": False, "upstream_protocol_mode": "counterfactual_cccv",
                "counterfactual_action_history": action_history,
                "beyond_registered_rpt500_domain": False,
            },
            "final_boundary": kwargs["boundary"], "final_handoff": kwargs["handoff"],
            "mechanical_lam_increment_mol": 6e-9,
        }

    monkeypatch.setattr(rpt_module, "run_nominal_rpt", fake_rpt)
    state_before = engine.state
    record, path = engine.run_simulated_rpt(
        rpt_cycle=200, reference={"cell_id": 8, "protocol_code": "DMMMM"},
        checkpoint_dir=tmp_path / "rpt200",
    )
    assert record["status"] == "completed" and path is not None
    restored = JouleMj1CCCVEngine.from_counterfactual_checkpoint(
        path, candidate=candidate, protocol_history="DMMMM", solver_factory=lambda: None,
        var_pts={"x": 1}, amount_tolerance_mol=1e-10, volume_tolerance_m3=1e-12,
        ec_partial_molar_volume_m3_mol=1e-5,
    )
    assert restored.state == {"native": "rpt200"}
    assert restored.model_time_s == 450.0
    assert restored.mechanical_lam_increment_mol == 6e-9
    assert restored.state_provenance["counterfactual_action_history"] == action_history
    assert state_before is not engine.state
    with pytest.raises(ValueError, match="already completed"):
        engine.run_simulated_rpt(rpt_cycle=200, reference={"cell_id": 8, "protocol_code": "DMMMM"})

    def failed_rpt(**_kwargs):
        return {"status": "rpt_execution_error", "failure_message": "fake failure"}
    monkeypatch.setattr(rpt_module, "run_nominal_rpt", failed_rpt)
    engine = before_rpt
    snapshot = (engine.state, engine.model_time_s, engine.mechanical_lam_increment_mol,
                engine.state_provenance, list(engine._trajectory))
    failed, saved = engine.run_simulated_rpt(
        rpt_cycle=200, reference={"cell_id": 8, "protocol_code": "DMMMM"},
    )
    assert failed["status"] == "rpt_execution_error" and saved is None
    assert (engine.state, engine.model_time_s, engine.mechanical_lam_increment_mol,
            engine.state_provenance, list(engine._trajectory)) == snapshot

    def incomplete_rpt(**_kwargs):
        return {"status": "completed", "full_rpt_protocol_complete": False}

    monkeypatch.setattr(rpt_module, "run_nominal_rpt", incomplete_rpt)
    incomplete, saved = engine.run_simulated_rpt(
        rpt_cycle=200, reference={"cell_id": 8, "protocol_code": "DMMMM"},
    )
    assert incomplete["status"] == "rpt_incomplete" and saved is None
    assert (engine.state, engine.model_time_s, engine.mechanical_lam_increment_mol,
            engine.state_provenance, list(engine._trajectory)) == snapshot
    partial, saved = engine.run_simulated_rpt(
        rpt_cycle=200, reference={"cell_id": 8, "protocol_code": "DMMMM"}, full_two_mode=False,
    )
    assert partial["status"] == "rpt_incomplete" and saved is None
    assert (engine.state, engine.model_time_s, engine.mechanical_lam_increment_mol,
            engine.state_provenance, list(engine._trajectory)) == snapshot


def test_multi_interval_rollout_runs_only_explicit_actions_and_preserves_parent(monkeypatch):
    from cccv_simulation.cccv_engine import JouleMj1CCCVEngine
    from cccv_simulation.twin_observation import TwinActionPlan
    from cccv_simulation.twin_rollout import (
        branch_counterfactual_actions, run_multi_interval_counterfactual_rollout,
    )

    def fake_cycle(self, cycle_number, *, explicit_protocol_code=None):
        code = explicit_protocol_code
        self._state = {"cycle": cycle_number, "action": code}
        self._state_provenance = {
            **dict(self._state_provenance), "completed_cycle": cycle_number,
            "protocol_code": code, "completed_event": "m_cycle_complete",
            "state_kind": "pybamm_solution", "protocol_mode": "counterfactual_cccv",
            "is_counterfactual": True, "upstream_protocol_mode": "counterfactual_cccv",
            "nominal_history_matched": False,
        }
        self._counterfactual_action_history.append(code)
        self._model_time_s += 10.0
        self.mechanical_lam_increment_mol += 1e-12
        record = {"status": "completed", "accepted_for_continuation": True,
                  "cycle_number": cycle_number, "protocol_code": code,
                  "whole_cell_lithium_balance_residual_mol": 0.0}
        self._trajectory.append(record)
        return record

    monkeypatch.setattr(JouleMj1CCCVEngine, "run_cycle", fake_cycle)
    engine, _ = _counterfactual_checkpoint_engine()
    parent_state, parent_time, parent_history = engine.state, engine.model_time_s, list(engine._trajectory)
    result = run_multi_interval_counterfactual_rollout(
        engine, interval_actions=("M", "D"), cycles_per_interval=3,
    )
    assert result["status"] == "completed"
    assert [r["cycles_completed"] for r in result["intervals"]] == [3, 3]
    assert result["action_history"] == ["M"] * 3 + ["D"] * 3
    assert result["end_cycle"] == 106
    assert result["internal_state_diagnostics"]["model_time_s"] == 183.0
    history = result["simulated_observation_history"]
    assert history.executed_action_in_window(101, 103) == "M"
    assert history.executed_action_in_window(104, 106) == "D"
    assert result["belief_state"].current_cycle == 106
    assert engine.state is parent_state and engine.model_time_s == parent_time
    assert engine._trajectory == parent_history
    repeated = run_multi_interval_counterfactual_rollout(
        engine, interval_actions=("M", "D"), cycles_per_interval=3,
    )
    assert repeated["action_history"] == result["action_history"]
    assert repeated["end_cycle"] == result["end_cycle"]
    assert repeated["internal_state_diagnostics"] == result["internal_state_diagnostics"]

    branches = branch_counterfactual_actions(
        engine, {"maintain": TwinActionPlan(proposed_protocol_code="M"),
                 "discharge": TwinActionPlan(proposed_protocol_code="D")},
        cycles_per_action=2,
    )
    assert branches["maintain"]["action_sequence"] == ["M"]
    assert branches["discharge"]["action_sequence"] == ["D"]
    assert branches["maintain"]["engine"]._state["action"] == "M"
    assert branches["discharge"]["engine"]._state["action"] == "D"
    assert engine.state is parent_state and engine.model_time_s == parent_time

    # Passing a TwinBeliefState directly must unwrap physical_state_ref before cycle bounds checks.
    from cccv_simulation.twin_observation import TwinBeliefState
    belief = TwinBeliefState(
        physical_state_ref=engine,
        checkpoint_ref=None,
        current_cycle=engine.last_accepted_cycle,
        model_time_s=engine.model_time_s,
    )
    from_belief = run_multi_interval_counterfactual_rollout(
        belief, interval_actions=("H", "M"), cycles_per_interval=2,
    )
    assert from_belief["status"] == "completed"
    assert from_belief["action_history"] == ["H", "H", "M", "M"]

    # Any counterfactual branch (even via fork_counterfactual) must fail closed on nominal run_terminal_rpt.
    cf_branch = engine.fork_counterfactual(protocol_code="H")
    with pytest.raises(ValueError, match="counterfactual CCCV does not support terminal RPT"):
        cf_branch.run_terminal_rpt(rpt_cycle=200, reference={}, method_contract={})


def test_m_cycle_start_provenance_counterfactual_transition_guards():
    from cccv_simulation.ageing_forward import (
        M_CYCLE_COMPLETE_EVENT,
        PYBAMM_SOLUTION_STATE_KIND,
        _m_cycle_start_provenance,
    )

    prev_m = {
        "cell_id": 8,
        "state_kind": PYBAMM_SOLUTION_STATE_KIND,
        "completed_cycle": 102,
        "completed_event": M_CYCLE_COMPLETE_EVENT,
        "protocol_code": "M",
        "source": "joule_mj1_7d_forward.run_m_cycle",
    }
    # Nominal mode must reject switching M -> H mid-interval.
    with pytest.raises(ValueError, match="preceding completed cycle"):
        _m_cycle_start_provenance(prev_m, 103, cell_id=8, protocol_code="H", history_code="DMMHD")
    # Explicit counterfactual transition allows M -> H switching.
    accepted = _m_cycle_start_provenance(
        prev_m, 103, cell_id=8, protocol_code="H", history_code="DMMHD",
        allow_counterfactual_transition=True,
    )
    assert accepted["protocol_code"] == "M"

    # Counterfactual simulated RPT provenance requires allow_counterfactual_transition=True.
    cf_rpt = {
        "cell_id": 8,
        "state_kind": PYBAMM_SOLUTION_STATE_KIND,
        "completed_cycle": 200,
        "completed_event": "rpt200_two_mode_protocol_complete",
        "protocol_code": "DMMHD",
        "protocol_mode": "counterfactual_cccv",
        "is_counterfactual": True,
        "full_rpt_protocol_complete": True,
        "completed_mode_rates": [0.1, 0.5],
        "next_m_cycle": 201,
        "scope": "counterfactual_simulated",
        "source": "joule_mj1_rpt.run_nominal_rpt",
    }
    with pytest.raises(ValueError, match="counterfactual provenance"):
        _m_cycle_start_provenance(cf_rpt, 201, cell_id=8, protocol_code="H", history_code="DMMHD")
    accepted_cf = _m_cycle_start_provenance(
        cf_rpt, 201, cell_id=8, protocol_code="H", history_code="DMMHD",
        allow_counterfactual_transition=True,
    )
    assert accepted_cf["scope"] == "counterfactual_simulated"

    # P0-Q1: Same-action counterfactual cycle provenance must STILL be rejected on default nominal path.
    cf_same_action = {
        **prev_m,
        "protocol_code": "M",
        "is_counterfactual": True,
        "protocol_mode": "counterfactual_cccv",
    }
    with pytest.raises(ValueError, match="counterfactual provenance"):
        _m_cycle_start_provenance(cf_same_action, 103, cell_id=8, protocol_code="M", history_code="DMMHD")

    # P0-Q1: A forked counterfactual engine must reject nominal run_cycle() without explicit protocol_code.
    engine, _ = _counterfactual_checkpoint_engine()
    forked = engine.fork_counterfactual(protocol_code="M")
    with pytest.raises(ValueError, match="counterfactual branch requires an explicit protocol_code"):
        forked.run_cycle(101)
    with pytest.raises(ValueError, match="action-sequence counterfactual forks"):
        forked.run_cycles(max_cycles=1, end_rpt_cycle=200)
    engine.counterfactual_protocol_code = "M"
    with pytest.raises(ValueError, match="conflicts with counterfactual_protocol_code"):
        engine.run_cycle(101, explicit_protocol_code="H")

    # P0-Q2: Counterfactual RPT batch 0 allows H on a nominal DMMHD cell, and RPT600 works when allow_beyond_rpt500=True.
    from cccv_simulation.ageing_forward import _rpt_batch_contract, _rpt_batch_start_provenance
    batch_200 = {
        "rpt_cycle": 200, "batch_index": 0, "mode_c_rate": 0.1, "kind": "pulse_point",
        "soc_index": 0, "reference_id": "ref", "cell_id": 8, "history_code": "DMMHD",
        "steps": [{"phase": "p0"}],
    }
    cf_end_h = {
        "cell_id": 8, "state_kind": PYBAMM_SOLUTION_STATE_KIND, "completed_cycle": 200,
        "completed_event": M_CYCLE_COMPLETE_EVENT, "protocol_code": "H",
        "is_counterfactual": True, "protocol_mode": "counterfactual_cccv",
        "source": "joule_mj1_7d_forward.run_m_cycle",
    }
    # Nominal RPT batch 0 rejects counterfactual provenance.
    with pytest.raises(ValueError, match="counterfactual provenance"):
        _rpt_batch_start_provenance(cf_end_h, batch_200, incoming_protocol_mode="nominal_cccv")
    # Counterfactual RPT batch 0 accepts H even though nominal DMMHD stage 2 is M.
    ok_b0 = _rpt_batch_start_provenance(cf_end_h, batch_200, incoming_protocol_mode="counterfactual_cccv")
    assert ok_b0["protocol_code"] == "H"
    # RPT600 rejected by default, accepted with allow_beyond_rpt500=True.
    batch_600 = {**batch_200, "rpt_cycle": 600}
    with pytest.raises(ValueError, match="batch.rpt_cycle"):
        _rpt_batch_contract(batch_600, allow_beyond_rpt500=False)
    assert _rpt_batch_contract(batch_600, allow_beyond_rpt500=True)["rpt_cycle"] == 600


def test_rollout_propagates_simulated_rpt_failure_to_outer_status(monkeypatch):
    from cccv_simulation.cccv_engine import JouleMj1CCCVEngine
    from cccv_simulation.twin_rollout import run_multi_interval_counterfactual_rollout

    def ok_cycle(self, cycle_number, *, explicit_protocol_code=None):
        code = explicit_protocol_code or "M"
        self._state_provenance = {**self._state_provenance, "completed_cycle": cycle_number, "protocol_code": code}
        self._counterfactual_action_history.append(code)
        self._model_time_s += 5.0
        return {"status": "completed", "accepted_for_continuation": True, "cycle_number": cycle_number, "protocol_code": code}

    monkeypatch.setattr(JouleMj1CCCVEngine, "run_cycle", ok_cycle)
    monkeypatch.setattr(
        JouleMj1CCCVEngine,
        "run_simulated_rpt",
        lambda self, **kwargs: ({"status": "rpt_failed", "checkpoint_exported": False}, None),
    )
    engine, _ = _counterfactual_checkpoint_engine()
    res = run_multi_interval_counterfactual_rollout(
        engine, interval_actions=("M", "D"), cycles_per_interval=100,
        rpt_reference={"reference_id": "r", "protocol_code": "DMMHD"},
    )
    assert res["status"] == "simulated_rpt_failed"
    assert len(res["intervals"]) == 1
    assert res["end_cycle"] == 200
    assert engine.last_accepted_cycle == 100


def test_native_belief_transitions_keep_real_anchor_and_isolate_assimilation(tmp_path, monkeypatch):
    from cccv_simulation import rpt_protocol
    from cccv_simulation.cccv_engine import JouleMj1CCCVEngine
    from cccv_simulation.twin_observation import (
        AssimilationMode, InventoryAdjustmentLedger, TwinActionPlan, TwinBeliefState,
        TwinObservationHistory, assimilate_observation, build_transition_context,
    )
    from cccv_simulation.twin_rollout import execute_native_transition

    def accepted_cycle(self, cycle_number, *, explicit_protocol_code=None):
        self._state = {"cycle": cycle_number, "action": explicit_protocol_code}
        self._state_provenance = {
            **self._state_provenance, "completed_cycle": cycle_number, "completed_event": "m_cycle_complete",
        }
        self._model_time_s += 2.0
        self._counterfactual_action_history.append(explicit_protocol_code)
        return {
            "status": "completed", "accepted_for_continuation": True, "cycle_number": cycle_number,
            "protocol_code": explicit_protocol_code, "whole_cell_lithium_balance_residual_mol": 1e-15,
        }

    def accepted_rpt(**kwargs):
        cycle = kwargs["rpt_cycle"]
        return {
            "status": "completed", "full_rpt_protocol_complete": True, "completed_model_time_s": 20.0,
            "continuation_state_provenance": {
                "state_kind": "pybamm_solution", "cell_id": 8, "rpt_cycle": cycle,
                "completed_cycle": cycle, "completed_event": f"rpt{cycle}_two_mode_protocol_complete",
                "protocol_mode": "counterfactual_cccv", "is_counterfactual": True,
                "full_rpt_protocol_complete": True, "next_m_cycle": cycle + 1,
                "completed_mode_rates": [0.1, 0.5],
                "counterfactual_action_history": list(kwargs["counterfactual_action_history"]),
            },
            "continuation_solution": {"cycle": cycle, "rpt": True},
            "final_boundary": kwargs["boundary"], "final_handoff": kwargs["handoff"],
            "mechanical_lam_increment_mol": 2e-9,
        }

    monkeypatch.setattr(JouleMj1CCCVEngine, "run_cycle", accepted_cycle)
    monkeypatch.setattr(rpt_protocol, "run_nominal_rpt", accepted_rpt)
    engine, _ = _counterfactual_checkpoint_engine()
    engine._state_provenance.update(completed_cycle=200, rpt_cycle=200)
    identity = {"cell_id": 8, "trajectory_id": "joule:8"}
    initial = TwinObservationHistory(("D", "M"), {}, {}, {}, frozenset(), 200, **identity)
    ledger = InventoryAdjustmentLedger(4e-12, -8e-10, -0.001)
    parent = TwinBeliefState(
        engine, None, 200, engine.model_time_s, tuple(engine.log10_7d_parameters),
        observation_history=initial, eleven_d_coordinates=tuple(index / 10 for index in range(11)),
        ledger=ledger, **identity,
    )

    def run(state, action, **kwargs):
        context = build_transition_context(
            state, TwinActionPlan(proposed_protocol_code=action),
            assimilation_mode=AssimilationMode.SIMULATED_ROLLOUT,
        )
        return execute_native_transition(context, **kwargs)

    reference = {"reference_id": "test", "protocol_code": "DMMMM"}
    m = run(parent, "M", rpt_reference=reference, checkpoint_dir=str(tmp_path / "m"))["belief_state"]
    h = run(parent, "H", rpt_reference=reference, checkpoint_dir=str(tmp_path / "h"))["belief_state"]
    for branch, action in ((m, "M"), (h, "H")):
        assert branch.current_cycle == branch.physical_state_ref.last_accepted_cycle == 300
        assert branch.model_time_s == branch.physical_state_ref.model_time_s == parent.model_time_s + 220
        assert branch.checkpoint_ref and branch.physical_state_ref.state == {"cycle": 300, "rpt": True}
        assert branch.observation_history.as_of_cycle == 200
        assert branch.observation_history.trajectory_id == parent.trajectory_id
        assert branch.simulated_history.executed_protocol_history == ("D", "M", action)
        assert branch.eleven_d_coordinates == parent.eleven_d_coordinates
        assert branch.seven_d_log10 == parent.seven_d_log10
        assert branch.ledger.physical_evolution_lithium_delta_mol == pytest.approx(4.1e-12, abs=1e-16)
        assert branch.ledger.assimilation_11d_lithium_delta_mol == -8e-10
    assert m.trajectory_id != h.trajectory_id
    next_h = run(h, "D", cycles_per_interval=1)["belief_state"]
    assert next_h.current_cycle == 301 and next_h.checkpoint_ref is None
    assert next_h.simulated_history.executed_action_by_cycle[301] == "D"
    assert h.current_cycle == 300 and parent.current_cycle == engine.last_accepted_cycle == 200

    actual = TwinObservationHistory(("D", "M", "M"), {}, {}, {}, frozenset(), 300, **identity)
    for simulation in (m, h):
        with pytest.raises(ValueError, match="counterfactual"):
            assimilate_observation(simulation, actual, executed_history=actual)
    from dataclasses import replace
    with pytest.raises(ValueError, match="requires a counterfactual belief"):
        replace(m, counterfactual=False, observation_history=None)
    real = replace(parent, physical_state_ref=None, model_time_s=None, current_cycle=300)
    observed = assimilate_observation(real, actual, executed_history=actual)
    assert observed.observation_history.as_of_cycle == 300 and observed.ledger == ledger
    assert parent.observation_history.as_of_cycle == 200
    with pytest.raises(ValueError, match="capacity_probe"):
        run(parent, "M", min_capacity_ah=2.9)
