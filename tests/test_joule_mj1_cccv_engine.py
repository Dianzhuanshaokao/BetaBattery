from __future__ import annotations

from types import SimpleNamespace

import pytest


def _boundary_pair():
    from mscc_simulation.dryout_bridge import DryoutBoundary
    from mscc_simulation.wetted_domain import SolidLithiumInventory
    from mscc_simulation.wetted_domain_boundary import AccessibleDomainBoundary
    from mscc_simulation.wetted_domain_forward import WettedDomainHandoff

    solid = SolidLithiumInventory(
        negative_particles_mol=0.01,
        positive_particles_mol=0.02,
        planar_sei_mol=0.001,
        crack_sei_mol=0.001,
        plated_mol=1e-7,
        dead_mol=1e-7,
    )
    local = DryoutBoundary(
        pore_volume_m3=4.0e-6,
        jelly_roll_liquid_volume_m3=4.0e-6,
        reservoir_volume_m3=0.0,
        jelly_roll_lithium_mol=0.004,
        jelly_roll_ec_mol=0.018,
        reservoir_lithium_mol=0.0,
        reservoir_ec_mol=0.0,
        effective_wetted_fraction=1.0,
    )
    boundary = AccessibleDomainBoundary(
        accessible_fraction=1.0,
        dry_pore_volume_m3=0.0,
        local=local,
        dry_solid_increment=SolidLithiumInventory(**{k: 0.0 for k in solid.__dataclass_fields__}),
    )
    handoff = WettedDomainHandoff(
        source_fraction=1.0,
        target_fraction=1.0,
        source_liquid_lithium_mol=0.004,
        target_liquid_lithium_mol=0.004,
        target_pore_volume_m3=4.0e-6,
        target_solid_lithium=solid,
    )
    return boundary, handoff


def _prepared_state():
    from mscc_simulation.endpoint_initial_state import PostRPTPreparedState

    boundary, handoff = _boundary_pair()
    candidate = SimpleNamespace(
        parameter_values={"Initial SEI thickness [m]": 5e-9},
        seven_d_log10_values=(-17.0, -4.5, -5.6, -8.6, -8.0, -8.0, -20.0),
        seven_d_role="feasibility_seed",
    )
    provenance = {
        "cell_id": 8,
        "rpt_cycle": 400,
        "completed_cycle": 400,
        "completed_event": "rpt400_two_mode_protocol_complete",
        "full_rpt_protocol_complete": True,
        "completed_mode_rates": [0.1, 0.5],
        "expected_step_count": 74,
        "completed_step_count": 74,
        "expected_batch_count": 20,
        "completed_batch_count": 20,
        "next_m_cycle": 401,
        "scope": "conditioned_rpt400_tail",
        "state_kind": "pybamm_solution",
        "protocol_code": "DMMHD",
        "source": "joule_mj1_rpt.run_nominal_rpt",
    }
    state = object()
    prepared = PostRPTPreparedState(
        status="completed",
        corrected=SimpleNamespace(provenance={}),
        rpt={"status": "completed", "full_rpt_protocol_complete": True},
        native_state=state,
        boundary=boundary,
        pending_handoff=handoff,
        mechanical_lam_increment_mol=1e-9,
        zero_anchor_discharge_capacity_ah=3.1,
        baseline_0p1c_discharge_capacity_ah=3.1,
        model_time_s=12345.0,
        state_provenance=provenance,
        observation_qv=None,
        candidate=candidate,
        engine_kwargs={
            "solver_factory": lambda: object(),
            "var_pts": {"x_n": 5},
            "amount_tolerance_mol": 2e-9,
            "volume_tolerance_m3": 1e-11,
            "ec_partial_molar_volume_m3_mol": 6.667e-5,
            "max_step_duration": "48 hours",
        },
    )
    return prepared


def _engine(forward_factory=None):
    from mscc_simulation.cccv_engine import JouleMj1CCCVEngine

    return JouleMj1CCCVEngine.from_post_rpt_state(
        _prepared_state(),
        protocol_history="DMMHD",
        forward_factory=forward_factory,
        seven_d_source={"seven_d_source": "test"},
    )


def _nominal_step_results(code="D"):
    from mscc_simulation.cccv_engine import _expected_step_termination
    from mscc_simulation.rpt_protocol import cycle_step_list

    values = []
    for index, step in enumerate(cycle_step_list(code)):
        if step["control"] == "CC":
            target = {
                "c_rate": float(step["c_rate"]),
                "voltage_v": float(step["until_voltage_v"]),
                "current_cutoff_c_rate": None,
                "duration_s": None,
            }
        else:
            target = {
                "c_rate": None,
                "voltage_v": float(step["voltage_v"]),
                "current_cutoff_c_rate": float(step["until_current_c_rate"]),
                "duration_s": None,
            }
        expected_term = _expected_step_termination(step)
        values.append(
            {
                "phase": step["phase"],
                "control": step["control"],
                "direction": step["direction"],
                "target": target,
                "expected_termination": expected_term,
                "actual_termination": expected_term,
                "event_completed": True,
                "start_time_s": float(index * 100),
                "end_time_s": float((index + 1) * 100),
            }
        )
    return values


def test_mscc_checkpoint_with_nominal_looking_protocol_code_is_rejected():
    from mscc_simulation.cccv_engine import validate_nominal_cccv_checkpoint_provenance

    provenance = {
        "cell_id": 8,
        "rpt_cycle": 400,
        "completed_event": "rpt400_full_charge_after_soc_pulses",
        "protocol_code": "DMMHD",
        "state_kind": "pybamm_solution",
        "source": "joule_mj1_7d_forward.run_rpt_batch",
        "incoming_protocol_code": "MSCC",
    }
    checkpoint = {
        "cell_id": 8,
        "rpt_cycle": 400,
        "provenance": provenance,
        "batch": {
            "cell_id": 8,
            "rpt_cycle": 400,
            "history_code": "DMMHD",
            "mode_c_rate": 0.1,
            "kind": "full_charge",
            "batch_index": 17,
        },
    }
    with pytest.raises(ValueError, match="MSCC-upstream"):
        validate_nominal_cccv_checkpoint_provenance(
            checkpoint,
            cell_id=8,
            rpt_cycle=400,
            protocol_history="DMMHD",
            source_evidence={"cycle_records": []},
        )

    # A fake single-letter H label also cannot stand in for the verified history.
    provenance.pop("incoming_protocol_code")
    provenance["protocol_code"] = "H"
    with pytest.raises(ValueError, match="protocol_code"):
        validate_nominal_cccv_checkpoint_provenance(
            checkpoint,
            cell_id=8,
            rpt_cycle=400,
            protocol_history="DMMHD",
            source_evidence={"cycle_records": []},
        )


def test_from_nominal_checkpoint_rejects_mscc_before_loading_or_projecting(tmp_path, monkeypatch):
    from mscc_simulation.cccv_engine import JouleMj1CCCVEngine
    import mscc_simulation.endpoint_state as endpoint_state

    metadata = {
        "cell_id": 8,
        "rpt_cycle": 400,
        "provenance": {
            "cell_id": 8,
            "rpt_cycle": 400,
            "completed_event": "rpt400_full_charge_after_soc_pulses",
            "protocol_code": "DMMHD",
            "state_kind": "pybamm_solution",
            "source": "joule_mj1_7d_forward.run_rpt_batch",
            "upstream_protocol_mode": "mscc_interval",
        },
        "batch": {
            "cell_id": 8,
            "rpt_cycle": 400,
            "history_code": "DMMHD",
            "mode_c_rate": 0.1,
            "kind": "full_charge",
            "batch_index": 17,
        },
    }
    path = tmp_path / "endpoint_checkpoint.json"
    path.write_text(__import__("json").dumps(metadata), encoding="utf-8")
    monkeypatch.setattr(
        endpoint_state,
        "load_endpoint_checkpoint",
        lambda _path: pytest.fail("native state must not load before provenance validation"),
    )
    with pytest.raises(ValueError, match="MSCC-upstream"):
        JouleMj1CCCVEngine.from_nominal_checkpoint(
            path,
            cell_id=8,
            rpt_cycle=400,
            protocol_history="DMMHD",
            target_builder=lambda *_args: pytest.fail("projection target must not be built"),
        )


def test_from_nominal_checkpoint_reuses_shared_post_rpt_preparation(tmp_path, monkeypatch):
    from mscc_simulation.cccv_engine import JouleMj1CCCVEngine
    import mscc_simulation.cccv_engine as cccv
    import mscc_simulation.endpoint_state as endpoint_state

    path = tmp_path / "endpoint_checkpoint.json"
    path.write_text("{}", encoding="utf-8")
    checkpoint = object()
    context = object()
    prepared = _prepared_state()
    calls = []
    monkeypatch.setattr(
        cccv,
        "validate_nominal_cccv_checkpoint_provenance",
        lambda *args, **kwargs: calls.append("validate") or {"status": "accepted"},
    )
    monkeypatch.setattr(
        endpoint_state, "load_endpoint_checkpoint", lambda _path: calls.append("load") or checkpoint
    )
    monkeypatch.setattr(
        endpoint_state.NativeEndpointContext,
        "from_rpt_checkpoint",
        staticmethod(lambda _checkpoint: context),
    )
    monkeypatch.setattr(
        cccv,
        "prepare_post_rpt_state",
        lambda *_args, **_kwargs: calls.append("prepare") or prepared,
    )
    target = SimpleNamespace(
        request=object(),
        forward=object(),
        accessible_fraction=1.0,
        reference={},
        rpt_run_kwargs={},
        engine_kwargs={},
        candidate=prepared.candidate,
    )

    engine = JouleMj1CCCVEngine.from_nominal_checkpoint(
        path,
        cell_id=8,
        rpt_cycle=400,
        protocol_history="DMMHD",
        target_builder=lambda got_checkpoint, got_context: (
            calls.append("target") or target
            if got_checkpoint is checkpoint and got_context is context
            else pytest.fail("target builder received the wrong checkpoint/context")
        ),
    )
    assert calls == ["validate", "load", "target", "prepare"]
    assert engine.state is prepared.native_state
    assert engine.post_rpt_state is prepared
    assert engine.provenance_validation["status"] == "accepted"


def test_nominal_source_validation_requires_exact_prior_mdh_records():
    from mscc_simulation.cccv_engine import validate_nominal_cccv_checkpoint_provenance
    from mscc_simulation.rpt_protocol import cycle_step_list

    protocol_history = "DMMHD"
    records = []
    previous_code = None
    for cycle in range(301, 401):
        code = protocol_history[(cycle - 1) // 100]
        forward = {
            "status": "completed",
            "cell_id": 8,
            "cycle_number": cycle,
            "phase": "ageing_cycle",
            "protocol_code": code,
            "completed_event_count": 6,
            "all_named_events_completed": True,
            "step_results": _nominal_step_results(code),
            "continuation_state_provenance": {
                "cell_id": 8,
                "completed_cycle": cycle,
                "completed_event": "m_cycle_complete",
                "protocol_code": code,
                "state_kind": "pybamm_solution",
                "source": "joule_mj1_7d_forward.run_m_cycle",
            },
        }
        forward["starting_state_provenance"] = (
            {
                "cell_id": 8,
                "completed_cycle": 300,
                "completed_event": "rpt300_two_mode_protocol_complete",
                "protocol_code": protocol_history,
                "full_rpt_protocol_complete": True,
                "next_m_cycle": 301,
                "state_kind": "pybamm_solution",
            }
            if cycle == 301
            else {
                "cell_id": 8,
                "completed_cycle": cycle - 1,
                "completed_event": "m_cycle_complete",
                "protocol_code": previous_code,
                "state_kind": "pybamm_solution",
            }
        )
        records.append(
            {
                "status": "completed",
                "accepted_for_continuation": True,
                "cycle_number": cycle,
                "forward": forward,
            }
        )
        previous_code = code

    checkpoint = {
        "cell_id": 8,
        "rpt_cycle": 400,
        "provenance": {
            "cell_id": 8,
            "rpt_cycle": 400,
            "completed_event": "rpt400_full_charge_after_soc_pulses",
            "protocol_code": protocol_history,
            "state_kind": "pybamm_solution",
            "source": "joule_mj1_7d_forward.run_rpt_batch",
        },
        "batch": {
            "cell_id": 8,
            "rpt_cycle": 400,
            "history_code": protocol_history,
            "mode_c_rate": 0.1,
            "kind": "full_charge",
            "batch_index": 17,
        },
    }
    result = validate_nominal_cccv_checkpoint_provenance(
        checkpoint,
        cell_id=8,
        rpt_cycle=400,
        protocol_history=protocol_history,
        source_evidence={"cycle_records": records},
    )
    assert result["status"] == "accepted"
    assert result["source_cycle_range"] == [301, 400]
    assert len(cycle_step_list("D")) == 6

    with pytest.raises(ValueError, match="exactly the preceding 100"):
        validate_nominal_cccv_checkpoint_provenance(
            checkpoint,
            cell_id=8,
            rpt_cycle=400,
            protocol_history=protocol_history,
            source_evidence={"cycle_records": records[:99]},
        )


def test_run_nominal_rpt_partial_mode_has_no_continuation_qualification(monkeypatch):
    import mscc_simulation.rpt_protocol as rpt

    boundary, handoff = _boundary_pair()
    state = SimpleNamespace(last_state=object())
    batch = {
        "rpt_cycle": 400,
        "cell_id": 8,
        "history_code": "DMMHD",
        "batch_index": 0,
        "mode_c_rate": 0.1,
        "kind": "full_charge",
        "reference_id": "r400",
        "steps": [{"phase": "one_partial_step"}],
    }
    monkeypatch.setattr(rpt, "_require_method", lambda _value: None)
    monkeypatch.setattr(rpt, "_validate_observed_soc", lambda *_args: None)
    monkeypatch.setattr(rpt, "_validate_rpt_batch_record", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(rpt, "_pulse_records", lambda *_args: [])
    monkeypatch.setattr(rpt, "cache_physical_state", lambda _state: {})
    monkeypatch.setattr(
        rpt,
        "nominal_rpt_batch_plan",
        lambda *_args, **_kwargs: {
            "selected_mode_rates": [0.1],
            "batches": [batch],
            "batch_count": 1,
            "step_count": 1,
        },
    )
    monkeypatch.setattr(rpt, "rebuild_boundary_and_handoff", lambda _record: (boundary, handoff))

    class FakeForward:
        def __init__(self, **_kwargs):
            pass

        def run_coupled_rpt_batch(self, **kwargs):
            solved = {
                "status": "completed",
                "cell_id": 8,
                "cycle_number": 400,
                "phase": "rpt_protocol_batch",
                "protocol_code": "DMMHD",
                "completed_event_count": 1,
                "step_results": [{
                    "event_completed": True,
                    "discharge_capacity_ah": [0.0, 3.1],
                    "start_time_s": 0.0,
                    "end_time_s": 1.0,
                }],
                "continuation_solution": state,
                "continuation_state_provenance": {
                    "cell_id": 8,
                    "rpt_cycle": 400,
                    "completed_cycle": 400,
                    "completed_event": "rpt400_batch_complete",
                    "protocol_code": "DMMHD",
                    "state_kind": "pybamm_solution",
                    "source": "test",
                },
            }
            return {
                "status": "completed",
                "accepted_for_continuation": True,
                "boundary_update": {"accepted": True},
                "dryout_observables": {"physical_state_valid": True},
                "whole_cell_lithium_balance_residual_mol": 0.0,
                "mechanical_lam_increment_mol": 1e-9,
                "forward": solved,
                "batch": kwargs["batch"],
            }

    monkeypatch.setattr(rpt, "JouleMj1WettedDomainForward", FakeForward, raising=False)
    result = rpt.run_nominal_rpt(
        rpt_cycle=400,
        reference={
            "cell_id": 8,
            "protocol_code": "DMMHD",
            "reference_id": "r400",
            "source": {"kind": "external_explicit_proxy"},
            "source_matched": False,
            "controller_stop_event_verified": False,
        },
        starting_solution=object(),
        starting_state_provenance={
            "cell_id": 8,
            "completed_cycle": 400,
            "completed_event": "m_cycle_complete",
            "protocol_code": "H",
            "state_kind": "pybamm_solution",
        },
        boundary=boundary,
        handoff=handoff,
        mechanical_lam_increment_mol=0.0,
        full_parameter_values={},
        log10_7d_parameters=(-17.0,) * 7,
        solver_factory=lambda: object(),
        max_step_duration="1 hour",
        var_pts={"x_n": 5},
        amount_tolerance_mol=2e-9,
        volume_tolerance_m3=1e-11,
        ec_partial_molar_volume_m3_mol=6.667e-5,
        method_contract={},
        mode_c_rates=(0.1,),
    )
    assert result["status"] == "completed", (
        result.get("failure_message"), result.get("failure_traceback")
    )
    assert result["full_rpt_protocol_complete"] is False
    assert result["continuation_state_provenance"]["next_m_cycle"] is None
    assert result["continuation_state_provenance"]["scope"] == "partial_nominal_rpt400"

    with pytest.raises(ValueError, match="only the complete two-mode"):
        rpt.run_nominal_rpt(
            rpt_cycle=400,
            reference={"cell_id": 8, "protocol_code": "DMMHD"},
            starting_solution=object(),
            starting_state_provenance={"cell_id": 8},
            boundary=boundary,
            handoff=handoff,
            mechanical_lam_increment_mol=0.0,
            full_parameter_values={},
            log10_7d_parameters=(-17.0,) * 7,
            solver_factory=lambda: object(),
            max_step_duration="1 hour",
            var_pts={"x_n": 5},
            amount_tolerance_mol=2e-9,
            volume_tolerance_m3=1e-11,
            ec_partial_molar_volume_m3_mol=6.667e-5,
            method_contract={},
            mode_c_rates=(0.1,),
            on_full_charge_state=lambda *_args: None,
        )


def test_rejected_cycle_keeps_last_accepted_native_state_and_ledger():
    class FakeForward:
        def __init__(self, **_kwargs):
            self.kwargs = _kwargs

        def run_coupled_m_cycle(self, **kwargs):
            self.kwargs.update(kwargs)
            return {
                "status": "cycle_boundary_rejected",
                "accepted_for_continuation": False,
                "forward": {"failure_traceback": "full fake trace"},
            }

    engine = _engine(lambda **kwargs: FakeForward(**kwargs))
    before = (engine.state, engine.model_time_s, engine.boundary, engine.mechanical_lam_increment_mol)
    result = engine.run_cycle(401)
    assert result["status"] == "cycle_boundary_rejected"
    assert result["last_accepted_cycle"] == 400
    assert "full fake trace" in str(result)
    assert engine.state is before[0]
    assert engine.model_time_s == before[1]
    assert engine.boundary is before[2]
    assert engine.mechanical_lam_increment_mol == before[3]


def test_successful_cycle_matches_run_coupled_m_cycle_contract_and_advances_atomically(monkeypatch):
    import mscc_simulation.cccv_engine as cccv

    next_state = object()
    boundary, handoff = _boundary_pair()
    calls = []

    class FakeForward:
        def __init__(self, **_kwargs):
            pass

        def run_coupled_m_cycle(self, **kwargs):
            calls.append(kwargs)
            forward = {
                "status": "completed",
                "all_named_events_completed": True,
                "step_results": _nominal_step_results("D"),
                "continuation_solution": next_state,
                "continuation_state_provenance": {
                    "cell_id": 8,
                    "completed_cycle": 401,
                    "completed_event": "m_cycle_complete",
                    "protocol_code": "D",
                    "state_kind": "pybamm_solution",
                    "source": "joule_mj1_7d_forward.run_m_cycle",
                },
            }
            return {
                "status": "completed",
                "accepted_for_continuation": True,
                "forward": forward,
                "boundary_update": {
                    "accepted": True,
                    "diagnostics": {
                        "physical_pore_volume_conservation_residual_m3": 1e-16,
                    },
                    "external_update": {
                        "diagnostics": {
                            "reaction_ec_balance_residual_mol": 2e-18,
                            "post_reservoir_ec_candidate_residual_mol": 3e-18,
                        }
                    },
                    "external_batch": {
                        "planar_sei": {"ec_mol": 0.001},
                        "crack_sei": {"ec_mol": 0.002},
                    },
                    "solid_transfer": {"wetted": {}},
                    "source_dfn_end_liquid_lithium_mol": 0.004,
                    "target_mixed_liquid_lithium_mol": 0.004,
                    "state": {
                        "accessible_fraction": 1.0,
                        "dry_pore_volume_m3": 0.0,
                        "local": {
                            "pore_volume_m3": 4e-6,
                            "jelly_roll_liquid_volume_m3": 4e-6,
                            "reservoir_volume_m3": 0.0,
                            "jelly_roll_lithium_mol": 0.004,
                            "jelly_roll_ec_mol": 0.018,
                            "reservoir_lithium_mol": 0.0,
                            "reservoir_ec_mol": 0.0,
                            "effective_wetted_fraction": 1.0,
                        },
                        "dry_solid_increment": {
                            "negative_particles_mol": 0.0,
                            "positive_particles_mol": 0.0,
                            "planar_sei_mol": 0.0,
                            "crack_sei_mol": 0.0,
                            "plated_mol": 0.0,
                            "dead_mol": 0.0,
                        },
                    },
                },
                "mechanical_lam_increment_mol": 2e-9,
                "whole_cell_lithium_balance_residual_mol": 1e-12,
            }

    monkeypatch.setattr(cccv, "rebuild_boundary_and_handoff", lambda _record: (boundary, handoff))
    engine = _engine(lambda **kwargs: FakeForward(**kwargs))
    result = engine.run_cycle(401)
    assert result["status"] == "completed"
    assert result["named_event_passed"] if "named_event_passed" in result else True
    assert engine.state is next_state
    assert engine.model_time_s == pytest.approx(12945.0)
    assert engine.last_accepted_cycle == 401
    assert calls[0]["cycle_number"] == 401
    assert calls[0]["protocol_code"] == "D"
    assert calls[0]["history_code"] == "DMMHD"
    assert calls[0]["boundary"] is not None
    assert calls[0]["starting_solution"] is not None
    metrics = engine._aggregate_metrics([result])
    assert metrics["ec_consumption_cumulative_mol"] == pytest.approx(0.003)
    assert metrics["max_abs_ec_balance_residual_mol"] == pytest.approx(3e-18)
    assert metrics["max_abs_pore_volume_residual_m3"] == pytest.approx(1e-16)


def test_fork_and_capacity_probe_do_not_write_to_main_trajectory(monkeypatch):
    import mscc_simulation.cccv_engine as cccv

    monkeypatch.setattr(
        cccv,
        "compute_0p1c_qv_summary",
        lambda _steps, _obs=None: {"status": "completed", "model_capacity_ah": 3.05},
    )

    class FakeForward:
        def __init__(self, **_kwargs):
            pass

        def _run(self, **kwargs):
            return {
                "status": "completed",
                "all_named_events_completed": True,
                "step_results": [{"phase": "discharge_CC", "event_completed": True}],
                "starting_solution_provenance": kwargs["starting_state_provenance"],
            }

    engine = _engine(lambda **kwargs: FakeForward(**kwargs))
    branch = engine.fork()
    assert branch is not engine
    assert branch.state is engine.state
    assert branch.boundary is engine.boundary
    before = (engine.state, engine.model_time_s, engine.boundary, engine.mechanical_lam_increment_mol)
    probe = engine.probe_capacity(cycle_index=0)
    assert probe["status"] == "completed"
    assert probe["capacity_ah"] == pytest.approx(3.05)
    assert probe["main_state_isolated"] is True
    assert probe["branch_state_isolated"] is True
    assert engine.state is before[0]
    assert engine.model_time_s == before[1]
    assert engine.boundary is before[2]
    assert engine.mechanical_lam_increment_mol == before[3]


def test_terminal_rpt_exports_checkpoint_only_after_complete_two_mode_protocol(
    monkeypatch, tmp_path
):
    import mscc_simulation.cccv_engine as cccv
    import mscc_simulation.rpt_protocol as rpt

    monkeypatch.setattr(
        cccv,
        "compute_0p1c_qv_summary",
        lambda _steps, _obs=None: {"status": "completed", "model_capacity_ah": 2.9},
    )
    engine = _engine()
    engine._state_provenance = {
        "cell_id": 8,
        "completed_cycle": 500,
        "completed_event": "m_cycle_complete",
        "protocol_code": "D",
        "state_kind": "pybamm_solution",
        "source": "joule_mj1_7d_forward.run_m_cycle",
        "upstream_protocol_mode": "nominal_cccv",
        "incoming_protocol_code": "D",
    }

    staged_solution = {"state": "rpt500_0p1c_full_charge"}

    def successful_rpt(**kwargs):
        assert kwargs["incoming_protocol_mode"] == "nominal_cccv"
        assert kwargs.get("anchor_at_0p1c_discharge", False) is False
        assert kwargs["mode_c_rates"] is None
        callback = kwargs["on_full_charge_state"]
        callback(
            {
                "rpt_cycle": 500,
                "cell_id": 8,
                "batch": {
                    "rpt_cycle": 500,
                    "cell_id": 8,
                    "batch_index": 17,
                    "kind": "full_charge",
                    "mode_c_rate": 0.1,
                },
                "solution": staged_solution,
                "boundary": engine.boundary,
                "handoff": engine._pending_handoff,
                "mechanical_lam_increment_mol": 1.1e-9,
                "provenance": {
                    "cell_id": 8,
                    "rpt_cycle": 500,
                    "completed_event": "rpt500_full_charge_after_soc_pulses",
                    "protocol_code": "DMMHD",
                    "state_kind": "pybamm_solution",
                    "source": "joule_mj1_7d_forward.run_rpt_batch",
                    "upstream_protocol_mode": "nominal_cccv",
                    "incoming_protocol_code": "D",
                },
                "model_time_s": 500.0,
                "seven_d_log10_values": engine.log10_7d_parameters,
                "sei_reference_thickness_m": 5e-9,
            }
        )
        return {
            "status": "completed",
            "full_rpt_protocol_complete": True,
            "completed_mode_rates": [0.1, 0.5],
            "completed_step_count": 144,
            "accepted_batch_count": 38,
            "completed_model_time_s": 2000.0,
            "continuation_solution": {"state": "rpt500_end"},
            "continuation_state_provenance": {
                "cell_id": 8,
                "rpt_cycle": 500,
                "completed_event": "rpt500_two_mode_protocol_complete",
                "protocol_code": "DMMHD",
                "full_rpt_protocol_complete": True,
                "completed_mode_rates": [0.1, 0.5],
                "state_kind": "pybamm_solution",
            },
            "final_boundary": engine.boundary,
            "final_handoff": engine._pending_handoff,
            "mechanical_lam_increment_mol": 1.2e-9,
            "capacity_observation_record": {
                "forward": {"step_results": [{"phase": "discharge_CC"}]}
            },
        }

    monkeypatch.setattr(rpt, "run_nominal_rpt", successful_rpt)
    checkpoint_dir = tmp_path / "rpt500_checkpoint"
    full_report, checkpoint_path = engine.run_terminal_rpt(
        rpt_cycle=500,
        reference={"cell_id": 8, "protocol_code": "DMMHD"},
        method_contract={},
        observation_qv=None,
        full_two_mode=True,
        checkpoint_dir=checkpoint_dir,
    )
    assert full_report["status"] == "completed"
    assert full_report["full_rpt_protocol_complete"] is True
    assert full_report["completed_batch_count"] == 38
    assert full_report["completed_step_count"] == 144
    assert checkpoint_path is not None
    metadata = __import__("json").loads(
        (checkpoint_dir / "endpoint_checkpoint.json").read_text(encoding="utf-8")
    )
    assert metadata["provenance"]["upstream_protocol_mode"] == "nominal_cccv"
    assert metadata["provenance"]["incoming_protocol_code"] == "D"
    assert metadata["provenance"]["incoming_protocol_code"] != "MSCC"
    assert metadata["model_time_s"] == pytest.approx(12845.0)


def test_partial_terminal_rpt_never_stages_or_exports_a_checkpoint(monkeypatch, tmp_path):
    import mscc_simulation.cccv_engine as cccv
    import mscc_simulation.rpt_protocol as rpt

    monkeypatch.setattr(
        cccv,
        "compute_0p1c_qv_summary",
        lambda _steps, _obs=None: {"status": "completed", "model_capacity_ah": 2.9},
    )
    engine = _engine()
    engine._state_provenance = {
        "cell_id": 8,
        "completed_cycle": 500,
        "completed_event": "m_cycle_complete",
        "protocol_code": "D",
        "state_kind": "pybamm_solution",
        "source": "joule_mj1_7d_forward.run_m_cycle",
        "upstream_protocol_mode": "nominal_cccv",
        "incoming_protocol_code": "D",
    }

    def partial_rpt(**kwargs):
        assert kwargs["incoming_protocol_mode"] == "nominal_cccv"
        assert kwargs["mode_c_rates"] == (0.1,)
        assert kwargs["on_full_charge_state"] is None
        return {
            "status": "completed",
            "full_rpt_protocol_complete": False,
            "completed_mode_rates": [0.1],
            "completed_step_count": 74,
            "accepted_batch_count": 20,
            "completed_model_time_s": 1000.0,
            "continuation_solution": {"state": "partial_end"},
            "continuation_state_provenance": {
                "cell_id": 8,
                "rpt_cycle": 500,
                "completed_event": "rpt500_partial_mode_protocol_complete",
                "protocol_code": "DMMHD",
                "full_rpt_protocol_complete": False,
                "next_m_cycle": None,
            },
            "final_boundary": engine.boundary,
            "final_handoff": engine._pending_handoff,
            "mechanical_lam_increment_mol": 1.2e-9,
            "capacity_observation_record": {
                "forward": {"step_results": [{"phase": "discharge_CC"}]}
            },
        }

    monkeypatch.setattr(rpt, "run_nominal_rpt", partial_rpt)
    checkpoint_dir = tmp_path / "partial_checkpoint"
    report, checkpoint = engine.run_terminal_rpt(
        rpt_cycle=500,
        reference={"cell_id": 8, "protocol_code": "DMMHD"},
        method_contract={},
        full_two_mode=False,
        checkpoint_dir=checkpoint_dir,
    )
    assert report["status"] == "completed"
    assert report["full_rpt_protocol_complete"] is False
    assert report["checkpoint_exported"] is False
    assert checkpoint is None
    assert not checkpoint_dir.exists()


def test_historical_termination_and_cell_id_mismatches_are_rejected():
    from mscc_simulation.cccv_engine import validate_nominal_cccv_checkpoint_provenance

    protocol_history = "DMMHD"
    records = []
    previous_code = None
    for cycle in range(301, 401):
        code = protocol_history[(cycle - 1) // 100]
        records.append({
            "status": "completed",
            "accepted_for_continuation": True,
            "cycle_number": cycle,
            "forward": {
                "status": "completed",
                "cell_id": 8,
                "cycle_number": cycle,
                "phase": "ageing_cycle",
                "protocol_code": code,
                "completed_event_count": 6,
                "all_named_events_completed": True,
                "step_results": _nominal_step_results(code),
                "continuation_state_provenance": {
                    "cell_id": 8,
                    "completed_cycle": cycle,
                    "completed_event": "m_cycle_complete",
                    "protocol_code": code,
                    "state_kind": "pybamm_solution",
                    "source": "joule_mj1_7d_forward.run_m_cycle",
                },
                "starting_state_provenance": (
                    {
                        "cell_id": 8,
                        "completed_cycle": 300,
                        "completed_event": "rpt300_two_mode_protocol_complete",
                        "protocol_code": protocol_history,
                        "full_rpt_protocol_complete": True,
                        "next_m_cycle": 301,
                        "state_kind": "pybamm_solution",
                    }
                    if cycle == 301
                    else {
                        "cell_id": 8,
                        "completed_cycle": cycle - 1,
                        "completed_event": "m_cycle_complete",
                        "protocol_code": previous_code,
                        "state_kind": "pybamm_solution",
                    }
                ),
            },
        })
        previous_code = code

    checkpoint = {
        "cell_id": 8,
        "rpt_cycle": 400,
        "provenance": {
            "cell_id": 8,
            "rpt_cycle": 400,
            "completed_event": "rpt400_full_charge_after_soc_pulses",
            "protocol_code": protocol_history,
            "state_kind": "pybamm_solution",
            "source": "joule_mj1_7d_forward.run_rpt_batch",
        },
        "batch": {
            "cell_id": 8,
            "rpt_cycle": 400,
            "history_code": protocol_history,
            "mode_c_rate": 0.1,
            "kind": "full_charge",
            "batch_index": 17,
        },
    }

    bad_term = [dict(item) for item in records]
    bad_term[-1] = {
        **bad_term[-1],
        "forward": {
            **bad_term[-1]["forward"],
            "step_results": [
                {**s, "actual_termination": "event: Voltage > 4.25 [V] [experiment]"}
                if s["phase"] == "CC2"
                else s
                for s in bad_term[-1]["forward"]["step_results"]
            ],
        },
    }
    with pytest.raises(ValueError, match="termination differs"):
        validate_nominal_cccv_checkpoint_provenance(
            checkpoint,
            cell_id=8,
            rpt_cycle=400,
            protocol_history=protocol_history,
            source_evidence={"cycle_records": bad_term},
        )

    bad_cell = [dict(item) for item in records]
    bad_cell[0] = {
        **bad_cell[0],
        "forward": {
            **bad_cell[0]["forward"],
            "continuation_state_provenance": {
                **bad_cell[0]["forward"]["continuation_state_provenance"],
                "cell_id": 99,
            },
        },
    }
    with pytest.raises(ValueError, match="completion provenance"):
        validate_nominal_cccv_checkpoint_provenance(
            checkpoint,
            cell_id=8,
            rpt_cycle=400,
            protocol_history=protocol_history,
            source_evidence={"cycle_records": bad_cell},
        )


def test_review_hardening_override_export_nonadjacent_rpt_and_summary_truth(monkeypatch, tmp_path):
    import os
    from scripts import joule_mj1_cccv_interval as cli
    import mscc_simulation.rpt_protocol as rpt

    monkeypatch.setattr(os, "environ", os.environ.copy())

    engine = _engine()
    with pytest.raises(ValueError, match="adjacent 100-cycle RPT"):
        engine.run_cycles(max_cycles=1, end_rpt_cycle=400)

    prepared = _prepared_state()
    prepared = type(prepared)(
        **{
            **prepared.__dict__,
            "state_provenance": {
                "cell_id": 8,
                "rpt_cycle": 200,
                "completed_cycle": 200,
                "completed_event": "rpt200_two_mode_protocol_complete",
                "full_rpt_protocol_complete": True,
                "completed_mode_rates": [0.1, 0.5],
                "expected_step_count": 74,
                "completed_step_count": 74,
                "expected_batch_count": 20,
                "completed_batch_count": 20,
                "next_m_cycle": 201,
                "scope": "conditioned_rpt200_tail",
                "state_kind": "pybamm_solution",
                "protocol_code": "DMMHD",
                "source": "joule_mj1_rpt.run_nominal_rpt",
            },
        }
    )
    from mscc_simulation.cccv_engine import JouleMj1CCCVEngine

    engine_200 = JouleMj1CCCVEngine.from_post_rpt_state(prepared, protocol_history="DMMHD")
    with pytest.raises(ValueError, match="adjacent 100-cycle RPT"):
        engine_200.run_cycles(max_cycles=1, end_rpt_cycle=400)

    data_dir = tmp_path / "data"
    results_dir = tmp_path / "results"
    data_dir.mkdir()
    results_dir.mkdir()
    parser = cli._parser()
    args = parser.parse_args([
        "--cell-id", "8",
        "--start-rpt", "200",
        "--end-rpt", "400",
        "--max-cycles", "1",
        "--data-dir", str(data_dir),
        "--results-dir", str(results_dir),
        "--output-dir", str(results_dir / "bad_interval"),
    ])
    with pytest.raises(ValueError, match="end_rpt == start_rpt \\+ 100"):
        cli.run(args)
    assert os.environ.get("BETABATTERY_DATA_DIR") != str(data_dir)
    assert os.environ.get("BETABATTERY_RESULTS_DIR") != str(results_dir)

    engine._diagnostic_mscc_override = True
    with pytest.raises(ValueError, match="diagnostic MSCC-upstream override"):
        engine.run_cycles(
            max_cycles=100,
            end_rpt_cycle=500,
            run_terminal_rpt=True,
            full_two_mode_rpt=True,
            rpt_reference={},
            rpt_method_contract={},
            checkpoint_dir=tmp_path / "blocked_export",
        )
    with pytest.raises(ValueError, match="diagnostic MSCC-upstream override"):
        engine.run_terminal_rpt(
            rpt_cycle=500,
            reference={},
            method_contract={},
            full_two_mode=True,
            checkpoint_dir=tmp_path / "blocked_export",
        )

    saw_no_stage = []
    monkeypatch.setattr(
        rpt,
        "run_nominal_rpt",
        lambda **kwargs: (
            saw_no_stage.append(kwargs["on_full_charge_state"])
            or {
                "status": "completed",
                "full_rpt_protocol_complete": True,
                "completed_mode_rates": [0.1, 0.5],
                "completed_step_count": 144,
                "accepted_batch_count": 38,
                "completed_model_time_s": 100.0,
                "continuation_solution": object(),
                "continuation_state_provenance": {"rpt_cycle": 500, "full_rpt_protocol_complete": True},
                "final_boundary": engine.boundary,
                "final_handoff": engine._pending_handoff,
                "mechanical_lam_increment_mol": 1e-9,
                "capacity_observation_record": {"forward": {"step_results": []}},
            }
        ),
    )
    term_report, saved = engine.run_terminal_rpt(
        rpt_cycle=500,
        reference={},
        method_contract={},
        full_two_mode=True,
        checkpoint_dir=None,
    )
    assert saw_no_stage == [None]
    assert saved is None
    assert term_report["checkpoint_exported"] is False
    assert term_report["diagnostic_mscc_upstream_override"] is True
    assert term_report["exact_waveform_match"] is False

    clean_engine = _engine()
    monkeypatch.setattr(
        clean_engine,
        "run_cycle",
        lambda cycle_number: {
            "cycle_number": cycle_number,
            "protocol_code": "D",
            "status": "completed",
            "accepted_for_continuation": False,
            "forward": {"step_results": _nominal_step_results("D")},
        },
    )
    monkeypatch.setattr(
        clean_engine,
        "probe_capacity",
        lambda *, cycle_index, probe_rate_c=0.1: {
            "cycle_index": cycle_index,
            "capacity_ah": 3.0 - 0.01 * cycle_index,
        },
    )
    bad_summary = clean_engine.run_cycles(
        max_cycles=1,
        end_rpt_cycle=500,
        probe_at_start=False,
    )
    assert bad_summary["status"] == "cycle_failed"
    assert bad_summary["completed_cycles"] == 0
    assert bad_summary["named_event_passed"] == 0
    assert bad_summary["q0_minus_qend_probe_mah"] is None
    assert bad_summary["exact_waveform_match"] is False
