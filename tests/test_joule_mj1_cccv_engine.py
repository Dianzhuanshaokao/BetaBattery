from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest


def test_cccv_import_does_not_load_mscc_runtime() -> None:
    root = Path(__file__).resolve().parents[1]
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        str(path)
        for path in (root / "src", root, *([Path(env["PYTHONPATH"])] if env.get("PYTHONPATH") else []))
    )
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; import mscc_simulation.cccv_engine; "
            "assert 'mscc_simulation.arbitrary_rpt_runner' not in sys.modules; "
            "assert 'mscc_simulation.mscc_engine' not in sys.modules",
        ],
        check=True,
        cwd=root,
        env=env,
        capture_output=True,
        text=True,
    )


def test_cccv_checkpoint_resolver_uses_cccv_tree_and_allows_explicit_archive(tmp_path) -> None:
    from mscc_simulation.cccv_checkpoint import resolve_cccv_checkpoint_path

    results = tmp_path / "results"
    mscc_checkpoint = results / "MSCC/cell_8/rpt_400/endpoint_checkpoint.json"
    mscc_checkpoint.parent.mkdir(parents=True)
    mscc_checkpoint.write_text("{}", encoding="utf-8")
    assert resolve_cccv_checkpoint_path(
        results_dir=results, cell_id=8, rpt_cycle=400, allow_missing=True
    ) is None

    cccv_checkpoint = (
        results / "CCCV/cell_8/rpt_400/endpoint_full_charge/endpoint_checkpoint.json"
    )
    cccv_checkpoint.parent.mkdir(parents=True)
    cccv_checkpoint.write_text("{}", encoding="utf-8")
    assert resolve_cccv_checkpoint_path(
        results_dir=results, cell_id=8, rpt_cycle=400
    ) == cccv_checkpoint.resolve()
    assert resolve_cccv_checkpoint_path(
        results_dir=results,
        cell_id=8,
        rpt_cycle=400,
        checkpoint_path=mscc_checkpoint,
    ) == mscc_checkpoint.resolve()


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
        lambda *args, **kwargs: calls.append(
            f"validate:{kwargs['protocol_history']}"
        ) or {"status": "accepted"},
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
        counterfactual_protocol_code="M",
    )
    assert calls == ["validate:DMMHD", "load", "target", "prepare"]
    assert engine.state is prepared.native_state
    assert engine.post_rpt_state is prepared
    assert engine.provenance_validation["status"] == "accepted"
    assert engine.counterfactual_protocol_code == "M"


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


def _run_fake_m1_nominal_rpt(monkeypatch, *, q_sim, q_obs=3.1, q_initial=0.0, m1_only=False):
    import mscc_simulation.rpt_protocol as rpt

    boundary, handoff = _boundary_pair()
    batches = [
        {
            "rpt_cycle": 400,
            "cell_id": 8,
            "history_code": "DMMHD",
            "batch_index": 0,
            "mode_c_rate": 0.1,
            "kind": "full_discharge",
            "reference_id": "r400",
            "steps": [{"phase": "discharge_cc"}, {"phase": "discharge_cv"}],
        },
        {
            "rpt_cycle": 400,
            "cell_id": 8,
            "history_code": "DMMHD",
            "batch_index": 1,
            "mode_c_rate": 0.5,
            "kind": "full_charge",
            "reference_id": "r400",
            "steps": [{"phase": "charge_cc"}, {"phase": "charge_cv"}],
        },
    ]
    plan = {
        "selected_mode_rates": [0.1, 0.5],
        "batches": batches,
        "batch_count": len(batches),
        "step_count": 4,
    }
    monkeypatch.setattr(rpt, "_require_method", lambda _value: None)
    monkeypatch.setattr(rpt, "_validate_observed_soc", lambda *_args: None)
    monkeypatch.setattr(rpt, "_validate_rpt_batch_record", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(rpt, "_pulse_records", lambda *_args: [])
    monkeypatch.setattr(rpt, "_incoming_state", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(rpt, "nominal_rpt_batch_plan", lambda *_args, **_kwargs: plan)
    monkeypatch.setattr(rpt, "rebuild_boundary_and_handoff", lambda _record: (boundary, handoff))
    monkeypatch.setattr(rpt, "cache_physical_state", lambda _state: None)
    events = []
    calls = []

    class FakeForward:
        def __init__(self, **_kwargs):
            pass

        def run_coupled_rpt_batch(self, *, batch, **_kwargs):
            calls.append(batch["batch_index"])
            next_state = SimpleNamespace(last_state=object())
            solved = {
                "status": "completed",
                "cell_id": 8,
                "cycle_number": 400,
                "phase": "rpt_protocol_batch",
                "protocol_code": "DMMHD",
                "completed_event_count": len(batch["steps"]),
                "step_results": [
                    {
                        "event_completed": True,
                        "discharge_capacity_ah": (
                            [q_initial, q_initial + 0.7 * q_sim]
                            if batch["batch_index"] == 0 and index == 0
                            else [q_initial + 0.7 * q_sim, q_initial + q_sim]
                            if batch["batch_index"] == 0
                            else [0.0, 0.0]
                        ),
                        "terminal_voltage_v": (
                            [3.0, 2.7] if index == 0 else [2.7, 2.5]
                        ),
                        "start_time_s": float(index),
                        "end_time_s": float(index + 1),
                    }
                    for index, _step in enumerate(batch["steps"])
                ],
                "continuation_solution": next_state,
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
                "batch": batch,
            }

    monkeypatch.setattr(rpt, "JouleMj1WettedDomainForward", FakeForward, raising=False)
    result = rpt.run_nominal_rpt(
        rpt_cycle=400,
        reference={"cell_id": 8, "protocol_code": "DMMHD", "reference_id": "r400"},
        starting_solution=object(),
        starting_state_provenance={"cell_id": 8, "completed_cycle": 400},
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
        anchor_at_0p1c_discharge=True,
        m1_reference_capacity_ah=q_obs,
        m1_reference_source="report.json",
        m1_only=m1_only,
        publish_progress=events.append,
    )
    return result, calls, events


@pytest.mark.parametrize(
    ("q_sim", "expected_pass", "expected_batches"),
    ((3.104, True, 2), (3.105, False, 1)),
)
def test_m1_capacity_gate_is_strict_and_stops_rpt_tail_on_failure(
    monkeypatch, q_sim, expected_pass, expected_batches
):
    result, calls, events = _run_fake_m1_nominal_rpt(monkeypatch, q_sim=q_sim)

    assert result["m1_gate"]["e0_mAh"] == pytest.approx(1000 * (q_sim - 3.1))
    assert result["m1_gate"]["m1_pass"] is expected_pass
    assert result["m1_gate"]["comparison"] == "abs(e0_mAh) < 5.0"
    assert len(result["batches"]) == expected_batches
    assert len(calls) == expected_batches
    if not expected_pass:
        assert result["status"] == "m1_gate_failed"
        assert result["batches"][0]["accepted_for_continuation"] is True
        assert events[-1]["current_batch_record"]["batch"]["batch_index"] == 0


@pytest.mark.parametrize(("q_sim", "expected_pass"), ((3.104, True), (3.105, False)))
def test_m1_gate_uses_net_capacity_when_rpt_discharge_starts_above_zero(
    monkeypatch, q_sim, expected_pass
):
    result, calls, _events = _run_fake_m1_nominal_rpt(
        monkeypatch,
        q_sim=q_sim,
        q_initial=0.062245,
    )

    assert result["m1_gate"]["q_sim_ah"] == pytest.approx(q_sim)
    assert result["m1_gate"]["e0_mAh"] == pytest.approx((q_sim - 3.1) * 1000.0)
    assert result["m1_gate"]["m1_pass"] is expected_pass
    assert len(calls) == (2 if expected_pass else 1)


def test_m1_only_returns_after_first_batch_with_zero_aging_cycles(monkeypatch):
    result, calls, events = _run_fake_m1_nominal_rpt(
        monkeypatch, q_sim=3.104, m1_only=True
    )

    assert result["status"] == "m1_only_complete"
    assert result["m1_gate"]["m1_pass"] is True
    assert result["m1_gate"]["aging_cycles"] == 0
    assert len(result["batches"]) == len(calls) == 1
    assert events[-1]["current_batch_record"]["batch"]["batch_index"] == 0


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
    from dataclasses import replace
    import mscc_simulation.cccv_engine as cccv
    import mscc_simulation.rpt_protocol as rpt
    from mscc_simulation.cccv_engine import JouleMj1CCCVEngine
    from mscc_simulation.equation_diagnostic import EquationDiagnosticSpec

    monkeypatch.setattr(
        cccv,
        "compute_0p1c_qv_summary",
        lambda _steps, _obs=None: {"status": "completed", "model_capacity_ah": 2.9},
    )
    readonly_telemetry = EquationDiagnosticSpec(
        track="test", candidate_id="readonly", enable_stress_lam_telemetry=True
    )
    engine = JouleMj1CCCVEngine.from_post_rpt_state(
        replace(_prepared_state(), equation_diagnostic=readonly_telemetry),
        protocol_history="DMMHD",
    )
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
    with pytest.raises(ValueError, match="diagnostic MSCC-upstream override"):
        engine.run_terminal_rpt(
            rpt_cycle=500,
            reference={},
            method_contract={},
            full_two_mode=True,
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
        full_two_mode=False,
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


def test_counterfactual_protocol_validation_and_source_history_are_strict(tmp_path, monkeypatch):
    from mscc_simulation.cccv_engine import JouleMj1CCCVEngine
    import mscc_simulation.cccv_engine as cccv
    import mscc_simulation.endpoint_state as endpoint_state

    with pytest.raises(ValueError, match="counterfactual_protocol_code"):
        JouleMj1CCCVEngine.from_post_rpt_state(
            _prepared_state(), protocol_history="DMMHD", counterfactual_protocol_code="X"
        )

    path = tmp_path / "endpoint_checkpoint.json"
    path.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="cannot be combined"):
        JouleMj1CCCVEngine.from_nominal_checkpoint(
            path,
            cell_id=8,
            rpt_cycle=400,
            protocol_history="DMMHD",
            target_builder=lambda *_: pytest.fail("must reject before loading"),
            allow_mscc_upstream_diagnostic=True,
            counterfactual_protocol_code="D",
        )

    monkeypatch.setattr(
        endpoint_state,
        "load_endpoint_checkpoint",
        lambda _path: pytest.fail("strict source evidence must validate before checkpoint load"),
    )
    monkeypatch.setattr(
        cccv,
        "validate_nominal_cccv_checkpoint_provenance",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(ValueError("bad nominal source history")),
    )
    with pytest.raises(ValueError, match="bad nominal source history"):
        JouleMj1CCCVEngine.from_nominal_checkpoint(
            path,
            cell_id=8,
            rpt_cycle=400,
            protocol_history="DMMHD",
            target_builder=lambda *_: pytest.fail("must reject before target assembly"),
            source_evidence={"cycle_records": []},
            counterfactual_protocol_code="M",
        )


def test_counterfactual_same_code_marks_branch_and_continues_actual_provenance(monkeypatch):
    from mscc_simulation.cccv_engine import JouleMj1CCCVEngine
    import mscc_simulation.cccv_engine as cccv

    boundary, handoff = _boundary_pair()
    states = [object(), object(), object()]
    calls = []

    class FakeForward:
        parameter_values = {}

        def run_coupled_m_cycle(self, **kwargs):
            calls.append(kwargs)
            cycle_number = kwargs["cycle_number"]
            forward = {
                "status": "completed",
                "all_named_events_completed": True,
                "step_results": _nominal_step_results("D"),
                "continuation_solution": states[cycle_number - 401],
                "continuation_state_provenance": {
                    "cell_id": 8,
                    "completed_cycle": cycle_number,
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
                "handoff": {"source_fraction": 1.0, "target_fraction": 1.0},
                "boundary_update": {"accepted": True},
                "mechanical_lam_increment_mol": 2e-9,
                "whole_cell_lithium_balance_residual_mol": 0.0,
            }

    monkeypatch.setattr(cccv, "rebuild_boundary_and_handoff", lambda _record: (boundary, handoff))
    engine = JouleMj1CCCVEngine.from_post_rpt_state(
        _prepared_state(),
        protocol_history="DMMHD",
        forward_factory=lambda **_kwargs: FakeForward(),
        counterfactual_protocol_code="D",  # same as the nominal stage code
    )
    first = engine.run_cycle(401)
    second = engine.run_cycle(402)
    assert first["status"] == second["status"] == "completed"
    assert first["protocol_mode"] == "counterfactual_cccv"
    assert first["is_counterfactual"] is True
    assert first["nominal_history_matched"] is False
    assert first["forward"]["continuation_state_provenance"]["protocol_history"] == "DMMHD"
    assert first["forward"]["continuation_state_provenance"]["protocol_code"] == "D"
    assert first["forward"]["continuation_state_provenance"]["upstream_protocol_mode"] == "counterfactual_cccv"
    assert engine.state_provenance["upstream_protocol_mode"] == "counterfactual_cccv"
    assert engine.state_provenance["protocol_history"] == "DMMHD"
    assert engine.state_provenance["protocol_code"] == "D"
    assert engine.state_provenance["is_counterfactual"] is True
    assert calls[0]["starting_state_provenance"]["protocol_code"] == "DMMHD"
    assert calls[0]["history_code"] == "DMMHD"
    assert calls[1]["starting_state_provenance"]["protocol_code"] == "D"
    summary_engine = JouleMj1CCCVEngine.from_post_rpt_state(
        _prepared_state(),
        protocol_history="DMMHD",
        forward_factory=lambda **_kwargs: FakeForward(),
        counterfactual_protocol_code="D",
    )
    report = summary_engine.run_cycles(max_cycles=1, end_rpt_cycle=500, probe_at_start=False)
    assert report["protocol_mode"] == "counterfactual_cccv"
    assert report["is_counterfactual"] is True
    assert report["counterfactual_protocol_code"] == "D"
    assert report["nominal_history_matched"] is False


def test_counterfactual_rejection_rolls_back_all_engine_state():
    class RejectingForward:
        def run_coupled_m_cycle(self, **_kwargs):
            return {
                "status": "cycle_boundary_rejected",
                "accepted_for_continuation": False,
                "forward": {"failure_traceback": "rejected"},
            }

    engine = _engine(lambda **_kwargs: RejectingForward())
    engine.counterfactual_protocol_code = "M"
    before = (
        engine.state,
        engine.state_provenance,
        engine.model_time_s,
        engine.boundary,
        engine._pending_handoff,
        engine.mechanical_lam_increment_mol,
    )
    result = engine.run_cycle(401)
    assert result["status"] == "cycle_boundary_rejected"
    assert result["accepted_for_continuation"] is False
    assert engine.state is before[0]
    assert engine.state_provenance == before[1]
    assert engine.model_time_s == before[2]
    assert engine.boundary is before[3]
    assert engine._pending_handoff is before[4]
    assert engine.mechanical_lam_increment_mol == before[5]


def test_terminal_export_gates_and_readonly_telemetry_exception(tmp_path):
    from dataclasses import replace
    from mscc_simulation.cccv_engine import JouleMj1CCCVEngine, _has_non_readonly_equation_overrides
    from mscc_simulation.equation_diagnostic import EquationDiagnosticSpec

    readonly = EquationDiagnosticSpec(
        track="test", candidate_id="telemetry", enable_stress_lam_telemetry=True
    )
    assert _has_non_readonly_equation_overrides(readonly) is False
    engine = JouleMj1CCCVEngine.from_post_rpt_state(
        replace(_prepared_state(), equation_diagnostic=readonly), protocol_history="DMMHD"
    )
    engine._validate_terminal_export_options(
        run_terminal_rpt=True,
        full_two_mode_rpt=True,
        checkpoint_dir=tmp_path / "readonly_checkpoint",
    )

    physical = EquationDiagnosticSpec(
        track="test", candidate_id="reservoir", extra_external_reservoir_ul=1.0
    )
    physical_engine = JouleMj1CCCVEngine.from_post_rpt_state(
        replace(_prepared_state(), equation_diagnostic=physical), protocol_history="DMMHD"
    )
    with pytest.raises(ValueError, match="physical overrides"):
        physical_engine.run_cycles(
            max_cycles=10, end_rpt_cycle=500, full_two_mode_rpt=True, run_terminal_rpt=True
        )
    with pytest.raises(ValueError, match="physical overrides"):
        physical_engine.run_cycles(
            max_cycles=10, end_rpt_cycle=500, checkpoint_dir=tmp_path / "physical_checkpoint"
        )
    with pytest.raises(ValueError, match="physical overrides"):
        physical_engine.run_terminal_rpt(
            rpt_cycle=500, reference={}, method_contract={}, full_two_mode=True
        )
    with pytest.raises(ValueError, match="physical overrides"):
        physical_engine.run_terminal_rpt(
            rpt_cycle=500,
            reference={},
            method_contract={},
            checkpoint_dir=tmp_path / "physical_terminal_checkpoint",
        )

    counterfactual = JouleMj1CCCVEngine.from_post_rpt_state(
        _prepared_state(), protocol_history="DMMHD", counterfactual_protocol_code="H"
    )
    with pytest.raises(ValueError, match="counterfactual CCCV"):
        counterfactual.run_cycles(max_cycles=10, end_rpt_cycle=500, run_terminal_rpt=True)
    with pytest.raises(ValueError, match="counterfactual CCCV"):
        counterfactual.run_cycles(
            max_cycles=10, end_rpt_cycle=500, checkpoint_dir=tmp_path / "counterfactual_checkpoint"
        )
    with pytest.raises(ValueError, match="counterfactual CCCV"):
        counterfactual.run_terminal_rpt(
            rpt_cycle=500, reference={}, method_contract={}, checkpoint_dir=None
        )


def test_stress_lam_telemetry_error_is_diagnostic_only(monkeypatch):
    from dataclasses import replace
    from mscc_simulation.cccv_engine import JouleMj1CCCVEngine
    from mscc_simulation.equation_diagnostic import EquationDiagnosticSpec
    import mscc_simulation.cccv_engine as cccv

    boundary, handoff = _boundary_pair()
    next_state = object()

    class FakeForward:
        parameter_values = {"actual": "runner parameters"}

        def run_coupled_m_cycle(self, **_kwargs):
            return {
                "status": "completed",
                "accepted_for_continuation": True,
                "forward": {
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
                },
                "boundary_update": {"accepted": True},
                "mechanical_lam_increment_mol": 2e-9,
                "whole_cell_lithium_balance_residual_mol": 0.0,
            }

    monkeypatch.setattr(cccv, "rebuild_boundary_and_handoff", lambda _record: (boundary, handoff))
    monkeypatch.setattr(
        "mscc_simulation.equation_diagnostic.summarize_stress_lam_cycle",
        lambda *_args: (_ for _ in ()).throw(RuntimeError("telemetry broke")),
    )
    spec = EquationDiagnosticSpec(
        track="test", candidate_id="telemetry", enable_stress_lam_telemetry=True
    )
    engine = JouleMj1CCCVEngine.from_post_rpt_state(
        replace(_prepared_state(), equation_diagnostic=spec),
        protocol_history="DMMHD",
        forward_factory=lambda **_kwargs: FakeForward(),
    )
    result = engine.run_cycle(401)
    assert result["status"] == "completed"
    assert result["accepted_for_continuation"] is True
    assert result["stress_lam_telemetry"] == {
        "status": "unavailable", "reason": "RuntimeError: telemetry broke"
    }


def test_cccv_metric_aggregation_uses_accepted_cycles_and_keeps_missing_values_null():
    engine = _engine()
    telemetry_a = {
        "status": "available", "compressive_stress_pa_s": 2.0,
        "tensile_stress_pa_s": 3.0, "compressive_stress_power_integral_s": 4.0,
        "tensile_stress_power_integral_s": 5.0, "peak_compressive_stress_pa": 7.0,
        "peak_tensile_stress_pa": 8.0,
    }
    telemetry_b = {**telemetry_a, "compressive_stress_pa_s": 6.0, "peak_tensile_stress_pa": 12.0}
    names = (
        "planar_sei_lithium_loss_mol", "crack_sei_lithium_loss_mol",
        "plating_lithium_loss_mol", "negative_lam_lithium_loss_mol",
        "positive_lam_lithium_loss_mol",
    )
    losses = {name: index * 1e-9 for index, name in enumerate(names, start=1)}

    def accepted(cycle, telemetry, incoming_fraction, post_cycle_fraction, throughput_total):
        steps = _nominal_step_results("D")
        per_step = throughput_total / len(steps)
        steps = [{**step, "throughput_capacity_change_ah": per_step} for step in steps]
        return {
            "cycle_number": cycle, "status": "completed", "accepted_for_continuation": True,
            "forward": {"step_results": steps},
            "handoff": {"source_fraction": incoming_fraction + 0.01, "target_fraction": incoming_fraction},
            "boundary_update": {"accepted": True, "state": {"accessible_fraction": post_cycle_fraction}},
            "dryout_observables": {"loss_increments_mol": losses},
            "stress_lam_telemetry": telemetry,
        }

    first = accepted(401, telemetry_a, 0.99, 0.90, 0.24)
    second = accepted(402, telemetry_b, 0.90, 0.80, 0.36)
    rejected = {**accepted(403, telemetry_b, 0.80, 0.70, 0.42), "status": "cycle_rejected", "accepted_for_continuation": False}
    summary = engine._aggregate_metrics([first, second, rejected])
    assert summary["stress_lam_summary"] == {
        "available_cycles": 2, "total_cycles": 2,
        "compressive_stress_pa_s_total": 8.0, "tensile_stress_pa_s_total": 6.0,
        "compressive_stress_power_integral_s_total": 8.0,
        "tensile_stress_power_integral_s_total": 10.0,
        "peak_compressive_stress_pa": 7.0, "peak_tensile_stress_pa": 12.0,
    }
    assert summary["loss_increments_cumulative_mol"][names[0]] == pytest.approx(2e-9)
    assert summary["wetted_fraction_start"] == pytest.approx(0.99)
    assert summary["wetted_fraction_end"] == pytest.approx(0.80)
    assert summary["wetted_fraction_min"] == pytest.approx(0.80)
    assert summary["throughput_capacity_total_ah"] == pytest.approx(0.60)
    partial = engine._aggregate_metrics([first, accepted(402, {"status": "unavailable"}, 0.90, 0.80, 0.36)])
    assert partial["stress_lam_summary"]["available_cycles"] == 1
    assert partial["stress_lam_summary"]["total_cycles"] == 2
    assert partial["stress_lam_summary"]["compressive_stress_pa_s_total"] is None
    assert partial["stress_lam_summary"]["peak_tensile_stress_pa"] is None
    missing = engine._aggregate_metrics([{
        "status": "completed", "accepted_for_continuation": True,
        "stress_lam_telemetry": {"status": "unavailable"},
    }])
    assert missing["stress_lam_summary"]["compressive_stress_pa_s_total"] is None
    assert missing["loss_increments_cumulative_mol"][names[0]] is None
    assert missing["wetted_fraction_start"] is None
    assert missing["wetted_fraction_end"] is None
    assert missing["wetted_fraction_min"] is None
    assert missing["throughput_capacity_total_ah"] is None


def test_interval_cli_rejects_export_overrides_before_environment_writes(tmp_path):
    import os
    from scripts import joule_mj1_cccv_interval as cli

    data_dir = tmp_path / "data"
    results_dir = tmp_path / "results"
    data_dir.mkdir()
    results_dir.mkdir()
    old_data = os.environ.get("BETABATTERY_DATA_DIR")
    old_results = os.environ.get("BETABATTERY_RESULTS_DIR")
    parser = cli._parser()
    base = [
        "--cell-id", "8", "--start-rpt", "400", "--end-rpt", "500", "--max-cycles", "10",
        "--eleven-d-mode", "explicit", "--eleven-d-values", *(["0"] * 11),
        "--data-dir", str(data_dir), "--results-dir", str(results_dir),
        "--output-dir", str(results_dir / "candidate"), "--full-two-mode-rpt",
    ]
    with pytest.raises(ValueError, match="cannot export a full two-mode"):
        cli.run(parser.parse_args(base + ["--counterfactual-protocol-code", "M"]))
    with pytest.raises(ValueError, match="cannot export a full two-mode"):
        cli.run(parser.parse_args(base + ["--extra-reservoir-ul", "150"]))
    assert os.environ.get("BETABATTERY_DATA_DIR") == old_data
    assert os.environ.get("BETABATTERY_RESULTS_DIR") == old_results
    assert not (results_dir / "candidate").exists()


def test_export_override_detector_checks_every_registered_physical_override():
    from mscc_simulation.cccv_engine import _has_non_readonly_equation_overrides

    assert _has_non_readonly_equation_overrides(None) is False
    assert _has_non_readonly_equation_overrides(SimpleNamespace(
        enable_stress_lam_telemetry=True,
    )) is False
    cases = (
        {"model_option_overrides": {"LAM": "changed"}},
        {"parameter_overrides": {"param": 1.0}},
        {"extra_external_reservoir_ul": 1.0},
        {"metal_porosity_lambda": 0.9},
        {"metal_porosity_reference_profile": (0.1,)},
        {"graphite_volume_stress_mode": "ai2020"},
        {"submodel_hook": lambda _model: None},
        {"volume_change_spec": object()},
    )
    for fields in cases:
        assert _has_non_readonly_equation_overrides(SimpleNamespace(**fields)) is True


def test_interval_cli_lam_beta_must_match_registered_7d_coordinate_and_box(tmp_path):
    from scripts import joule_mj1_cccv_interval as cli

    data_dir = tmp_path / "data"
    results_dir = tmp_path / "results"
    data_dir.mkdir()
    results_dir.mkdir()
    base = [
        "--cell-id", "8", "--start-rpt", "400", "--end-rpt", "500", "--max-cycles", "1",
        "--data-dir", str(data_dir), "--results-dir", str(results_dir),
        "--output-dir", str(results_dir / "unused"), "--model-dir", str(tmp_path / "model"),
        "--seven-d-mode", "b0_corner", "--lam-mode", "asymmetric_stress",
    ]
    parser = cli._parser()
    mismatch = parser.parse_args(base + ["--lam-beta-n-log10", "-8.1"])
    with pytest.raises(ValueError, match=r"must match seven_d_log10\[5\]"):
        cli._validate_cli_args(mismatch)
    outside = parser.parse_args(base + ["--lam-beta-n-log10", "-7.9"])
    with pytest.raises(ValueError, match="outside the registered 7D prior"):
        cli._validate_cli_args(outside)
    accepted = parser.parse_args(base + ["--lam-beta-n-log10", "-8.0"])
    seven_d = cli._seven_d_info(accepted)
    spec = cli._equation_diagnostic_spec(accepted, seven_d)
    assert spec.parameter_overrides[
        "Negative electrode LAM constant proportional term (compressive) [s-1]"
    ] == pytest.approx(1e-8)


def test_interval_cli_defaults_to_frozen_composite_mechanics_for_projection_rpt_and_aging(
    tmp_path,
):
    from dataclasses import replace
    from scripts import joule_mj1_cccv_interval as cli
    from mscc_simulation.cccv_engine import (
        JouleMj1CCCVEngine,
        _checkpoint_export_diagnostic_allowed,
        _has_non_readonly_equation_overrides,
    )
    from mscc_simulation.composite_anode_mechanics import FROZEN_GR_SIOX_MODE_NAME
    from mscc_simulation.endpoint_continuation import prepare_endpoint_targets

    args = cli._parser().parse_args([
        "--cell-id", "8", "--start-rpt", "400", "--end-rpt", "500", "--max-cycles", "1",
        "--eleven-d-mode", "explicit", "--eleven-d-values", *("0" for _ in range(11)),
        "--data-dir", str(tmp_path), "--results-dir", str(tmp_path),
        "--output-dir", str(tmp_path / "unused"),
    ])
    spec = cli._equation_diagnostic_spec(args, cli._seven_d_info(args))
    assert spec.graphite_volume_stress_mode == FROZEN_GR_SIOX_MODE_NAME
    assert spec.volume_change_spec.name == FROZEN_GR_SIOX_MODE_NAME
    assert _has_non_readonly_equation_overrides(spec) is False
    assert _checkpoint_export_diagnostic_allowed(spec) is True

    calls = []

    def forward_factory(*_args, **kwargs):
        calls.append(kwargs)
        return object()

    target = prepare_endpoint_targets(
        request=SimpleNamespace(sampling_parameter_names=(), physical_parameters_by_name={}),
        source_parameter_values={},
        seven_d_log10_values=(-17.0,) * 7,
        seven_d_role="test",
        sei_reference_thickness_m=5e-9,
        accessible_fraction=1.0,
        reference={},
        rpt_run_kwargs={},
        engine_kwargs={},
        forward_factory=forward_factory,
        candidate_builder=lambda **_kwargs: SimpleNamespace(parameter_values={"target": 1}),
        equation_diagnostic=spec,
    )
    assert calls[0]["equation_diagnostic"] is spec
    assert target.rpt_run_kwargs["equation_diagnostic"] is spec

    aging_kwargs = {}
    engine = JouleMj1CCCVEngine.from_post_rpt_state(
        replace(_prepared_state(), equation_diagnostic=spec),
        protocol_history="DMMHD",
        forward_factory=lambda **kwargs: aging_kwargs.update(kwargs) or object(),
    )
    engine._make_forward()
    assert aging_kwargs["equation_diagnostic"] is spec
    engine._validate_terminal_export_options(
        run_terminal_rpt=True,
        full_two_mode_rpt=True,
        checkpoint_dir=tmp_path / "frozen_checkpoint",
    )


def test_interval_cli_accepts_snapshot_and_conditional_sbi_draw0_modes(tmp_path):
    from scripts import joule_mj1_cccv_interval as cli

    data_dir = tmp_path / "data"
    results_dir = tmp_path / "results"
    data_dir.mkdir()
    results_dir.mkdir()
    base = [
        "--cell-id", "8", "--start-rpt", "400", "--end-rpt", "500", "--max-cycles", "1",
        "--data-dir", str(data_dir), "--results-dir", str(results_dir),
    ]
    snapshot = cli._parser().parse_args(
        base + ["--eleven-d-mode", "snapshot_0p1c", "--output-dir", str(results_dir / "snapshot")]
    )
    cli._validate_cli_args(snapshot)
    missing_model = cli._parser().parse_args(
        base + ["--eleven-d-mode", "conditional_sbi", "--output-dir", str(results_dir / "conditional")]
    )
    with pytest.raises(ValueError, match="conditional_sbi requires --model-dir"):
        cli._validate_cli_args(missing_model)
    conditional = cli._parser().parse_args(
        base + [
            "--eleven-d-mode", "conditional_sbi", "--model-dir", str(tmp_path / "model"),
            "--output-dir", str(results_dir / "conditional_valid"),
        ]
    )
    cli._validate_cli_args(conditional)


def test_interval_cli_passes_dynamic_volume_stress_diagnostic_into_target_assembler(tmp_path, monkeypatch):
    from scripts import joule_mj1_cccv_interval as cli
    import mscc_simulation.cccv_checkpoint as checkpoint_paths
    import mscc_simulation.cccv_engine as cccv
    import mscc_simulation.config as config
    import mscc_simulation.endpoint_target as endpoint_target
    import mscc_simulation.rpt_protocol as rpt
    from mscc_simulation.equation_diagnostic import SUPPORTED_VOLUME_STRESS_MODES

    data_dir = tmp_path / "data"
    results_dir = tmp_path / "results"
    data_dir.mkdir()
    results_dir.mkdir()
    report_path = data_dir / "LG_MJ1/observations/cell_8/rpt_400/report.json"
    report_path.parent.mkdir(parents=True)
    report_path.write_text(json.dumps({"endpoint_capacity_ah": 3.1}), encoding="utf-8")
    checkpoint = results_dir / "checkpoint.json"
    checkpoint.write_text(json.dumps({"provenance": {"protocol_code": "DMMHD"}}), encoding="utf-8")
    monkeypatch.setattr(checkpoint_paths, "resolve_cccv_checkpoint_path", lambda **_kwargs: checkpoint)
    monkeypatch.setattr(cccv, "validate_nominal_cccv_checkpoint_provenance", lambda *_args, **_kwargs: {"status": "accepted"})
    monkeypatch.setattr(endpoint_target, "load_observation_qv", lambda **_kwargs: None)
    monkeypatch.setattr(endpoint_target, "_resolve_rpt_reference", lambda **_kwargs: {"protocol_code": "DMMHD"})
    monkeypatch.setattr(
        config,
        "load_p2d_runtime_config",
        lambda *_args, **_kwargs: (
            {"source_contracts": {"method_contract": "method.json"}, "solver": {
                "rtol": 1e-6, "atol": 1e-6,
                "registered_algebraic_root_tol": 1e-9,
                "registered_algebraic_root_step_tol": 1e-9,
            }}, None, None, tmp_path / "simulation.json",
        ),
    )
    monkeypatch.setattr(rpt, "load_nominal_rpt_method_contract", lambda *_args, **_kwargs: {})
    observed = {}
    monkeypatch.setattr(
        endpoint_target,
        "_build_default_target_assembler",
        lambda **kwargs: (observed.update(kwargs) or (
            lambda *_args: SimpleNamespace(reference={}, rpt_run_kwargs={})
        ), {}),
    )
    monkeypatch.setattr(cli, "replace", lambda target, **_kwargs: target)
    prepared = SimpleNamespace(
        status="completed",
        rpt={"accepted_batch_count": 20, "completed_step_count": 74, "full_rpt_protocol_complete": True},
        qv_diagnostic={}, observation_qv=None, candidate_projection_delta=None,
        engine_candidate_handoff_rebind=None, equation_diagnostic=None,
        zero_anchor_discharge_capacity_ah=3.1,
    )

    class FakeEngine:
        post_rpt_state = prepared

        def run_cycles(self, **_kwargs):
            return {"status": "completed", "cycle_records": [], "completed_cycles": 0}

    monkeypatch.setattr(
        cccv.JouleMj1CCCVEngine,
        "from_nominal_checkpoint",
        classmethod(lambda _cls, *_args, **kwargs: (
            kwargs["target_builder"](object(), object()), FakeEngine()
        )[1]),
    )
    assert "ai2020" in SUPPORTED_VOLUME_STRESS_MODES
    args = cli._parser().parse_args([
        "--cell-id", "8", "--start-rpt", "400", "--end-rpt", "500", "--max-cycles", "1",
        "--seven-d-mode", "b0_corner",
        "--eleven-d-mode", "explicit", "--eleven-d-values", *(["0"] * 11),
        "--data-dir", str(data_dir), "--results-dir", str(results_dir),
        "--output-dir", str(results_dir / "ai2020_run"), "--volume-stress-mode", "ai2020",
        "--enable-stress-lam-telemetry",
    ])
    import os

    prev_data = os.environ.get("BETABATTERY_DATA_DIR")
    prev_results = os.environ.get("BETABATTERY_RESULTS_DIR")
    result = cli.run(args)
    assert os.environ.get("BETABATTERY_DATA_DIR") == prev_data
    assert os.environ.get("BETABATTERY_RESULTS_DIR") == prev_results
    assert result["status"] == "completed"
    spec = observed["equation_diagnostic"]
    assert spec.graphite_volume_stress_mode == "ai2020"
    assert callable(spec.submodel_hook)
    assert spec.enable_stress_lam_telemetry is True


def _screen_checkpoint(cell_id, rpt_cycle, history, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({
        "cell_id": cell_id,
        "rpt_cycle": rpt_cycle,
        "provenance": {
            "cell_id": cell_id, "rpt_cycle": rpt_cycle,
            "protocol_code": history,
            "completed_event": f"rpt{rpt_cycle}_full_charge_after_soc_pulses",
            "state_kind": "pybamm_solution",
            "source": "joule_mj1_7d_forward.run_rpt_batch",
        },
        "batch": {
            "cell_id": cell_id, "rpt_cycle": rpt_cycle, "history_code": history,
            "mode_c_rate": 0.1, "kind": "full_charge", "batch_index": 17,
        },
    }), encoding="utf-8")
    return path


def _screen_checkpoints(tmp_path):
    return {
        (60, 200): _screen_checkpoint(60, 200, "DHMDH", tmp_path / "ckpts/60-200.json"),
        (77, 200): _screen_checkpoint(77, 200, "DHHDD", tmp_path / "ckpts/77-200.json"),
        (33, 300): _screen_checkpoint(33, 300, "DDMDH", tmp_path / "ckpts/33-300.json"),
        (47, 300): _screen_checkpoint(47, 300, "DDHMD", tmp_path / "ckpts/47-300.json"),
        (8, 400): _screen_checkpoint(8, 400, "DMMHD", tmp_path / "ckpts/8-400.json"),
        (21, 400): _screen_checkpoint(21, 400, "DMHMH", tmp_path / "ckpts/21-400.json"),
    }


def test_stage_a_prepare_has_fixed_10_plus_4_roster_pending_row_and_no_overwrite(tmp_path, monkeypatch):
    from scripts import joule_mj1_cccv_stage_a_screen as screen

    data_dir = tmp_path / "data"
    results_dir = tmp_path / "results"
    data_dir.mkdir()
    results_dir.mkdir()
    monkeypatch.setattr(screen, "_resolve_checkpoints", lambda _root: _screen_checkpoints(tmp_path))
    manifest_path = results_dir / "stage_a" / "manifest.json"
    args = SimpleNamespace(
        data_dir=data_dir, results_dir=results_dir, manifest=manifest_path,
        volume_stress_mode="gr_siox_composite",
    )
    path = screen.prepare(args)
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert len(payload["rows"]) == 14
    assert [sum(row["slice"] == i for row in payload["rows"]) for i in (1, 2)] == [10, 4]
    assert [row["index"] for row in payload["rows"] if row["is_counterfactual"]] == [6, 7, 8, 9]
    assert payload["rows"][13]["run_eligibility"] == "pending_curve_freeze"
    assert all(row["max_cycles"] == 10 and row["probe_every"] == 10 for row in payload["rows"])
    assert all(row["cell_id"] not in (22, 43, 66) for row in payload["rows"])
    with pytest.raises(FileExistsError, match="manifest"):
        screen.prepare(args)


def test_stage_a_prepare_refuses_test_split_cells_and_existing_row_output(tmp_path, monkeypatch):
    from scripts import joule_mj1_cccv_stage_a_screen as screen

    checkpoints = _screen_checkpoints(tmp_path)
    original = screen._source_contract

    def test_cell_contract():
        payload, endpoints = original()
        endpoints[8]["group"] = "test"
        return payload, endpoints

    monkeypatch.setattr(screen, "_source_contract", test_cell_contract)
    with pytest.raises(ValueError, match="refuses sealed test cell 8"):
        screen._registered_rows(
            checkpoint_by_cell_rpt=checkpoints,
            output_root=tmp_path / "screen",
            volume_stress_mode="gr_siox_composite",
        )

    monkeypatch.setattr(screen, "_source_contract", original)
    results_dir = tmp_path / "results"
    data_dir = tmp_path / "data"
    results_dir.mkdir()
    data_dir.mkdir()
    rows = screen._registered_rows(
        checkpoint_by_cell_rpt=checkpoints,
        output_root=results_dir,
        volume_stress_mode="gr_siox_composite",
    )
    Path(rows[0]["output_dir"]).mkdir(parents=True)
    manifest = results_dir / "manifest.json"
    monkeypatch.setattr(screen, "_resolve_checkpoints", lambda _root: checkpoints)
    with pytest.raises(FileExistsError, match="row output"):
        screen.prepare(SimpleNamespace(
            data_dir=data_dir, results_dir=results_dir, manifest=manifest,
            volume_stress_mode="gr_siox_composite",
        ))


def test_stage_a_run_one_pending_and_output_overwrite_rejection(tmp_path):
    from scripts import joule_mj1_cccv_stage_a_screen as screen

    results_dir = tmp_path / "results"
    results_dir.mkdir()
    rows = screen._registered_rows(
        checkpoint_by_cell_rpt=_screen_checkpoints(tmp_path),
        output_root=results_dir / "screen",
        volume_stress_mode="gr_siox_composite",
    )
    manifest = results_dir / "manifest.json"
    manifest.write_text(
        json.dumps({"rows": rows, "results_dir": str(results_dir), "data_dir": str(tmp_path / "data")}),
        encoding="utf-8",
    )
    assert screen.run_one(SimpleNamespace(manifest=manifest, index=13)) == 3
    pending = json.loads(
        (Path(rows[13]["output_dir"]) / "stage_a_row_status.json").read_text(encoding="utf-8")
    )
    assert pending["status"] == "pending_curve_freeze"
    with pytest.raises(FileExistsError, match="row output"):
        screen.run_one(SimpleNamespace(manifest=manifest, index=13))


def test_stage_a_run_one_delegates_active_rows_to_interval_run(tmp_path, monkeypatch):
    from scripts import joule_mj1_cccv_interval as interval
    from scripts import joule_mj1_cccv_stage_a_screen as screen

    results_dir = tmp_path / "results"
    results_dir.mkdir()
    rows = screen._registered_rows(
        checkpoint_by_cell_rpt=_screen_checkpoints(tmp_path),
        output_root=results_dir / "screen",
        volume_stress_mode="gr_siox_composite",
    )
    manifest = results_dir / "manifest.json"
    manifest.write_text(
        json.dumps({"rows": rows, "results_dir": str(results_dir), "data_dir": str(tmp_path / "data")}),
        encoding="utf-8",
    )
    complete_report = {
        "status": "completed",
        "completed_cycles": 10,
        "named_event_passed": 60,
        "named_event_expected": 60,
        "capacity_probes": [
            {"cycle_index": 0, "status": "completed", "capacity_ah": 3.1},
            {"cycle_index": 10, "status": "completed", "capacity_ah": 3.05},
        ],
    }
    calls = []
    monkeypatch.setattr(interval, "run", lambda args: calls.append(args) or complete_report)
    assert screen.run_one(SimpleNamespace(manifest=manifest, index=0)) == 0
    assert len(calls) == 1
    assert calls[0].cell_id == 60
    assert calls[0].max_cycles == 10
    assert calls[0].probe_every == 10
    assert calls[0].enable_stress_lam_telemetry is True

    # Lead A finding #2: probe failure with 10/10 cycles and 60/60 events must return non-zero.
    broken_probe_report = {
        **complete_report,
        "capacity_probes": [
            {"cycle_index": 0, "status": "completed", "capacity_ah": 3.1},
            {"cycle_index": 10, "status": "probe_failed", "capacity_ah": None},
        ],
    }
    monkeypatch.setattr(interval, "run", lambda args: broken_probe_report)
    assert screen.run_one(SimpleNamespace(manifest=manifest, index=4)) == 1

    # Lead A finding #3: tampered sealed test cell in manifest must be rejected at execution time.
    tampered_rows = [dict(row) for row in rows]
    tampered_rows[1]["cell_id"] = 22
    tampered_manifest = results_dir / "tampered_manifest.json"
    tampered_manifest.write_text(
        json.dumps({"rows": tampered_rows, "results_dir": str(results_dir), "data_dir": str(tmp_path / "data")}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="sealed test cell"):
        screen.run_one(SimpleNamespace(manifest=tampered_manifest, index=1))

    # Tampering row 13 run_eligibility='ready' still respects the Gr-SiOx freeze gate.
    tampered_row13 = [dict(row) for row in rows]
    tampered_row13[13]["run_eligibility"] = "ready"
    tampered_row13[13]["output_dir"] = str(results_dir / "screen" / "row_13_tampered")
    tampered_row13_manifest = results_dir / "tampered_row13.json"
    tampered_row13_manifest.write_text(
        json.dumps({"rows": tampered_row13, "results_dir": str(results_dir), "data_dir": str(tmp_path / "data")}),
        encoding="utf-8",
    )
    dispatched = []
    monkeypatch.setattr(interval, "run", lambda args: dispatched.append(args) or complete_report)
    assert screen.run_one(SimpleNamespace(manifest=tampered_row13_manifest, index=13)) == 3
    assert dispatched == []

    # Pure-graphite ai2020 must be rejected for row 13 (l8_ctrl4_gr_siox_composite).
    with pytest.raises(ValueError, match="rejects non-Gr-SiOx mode"):
        screen._registered_rows(
            checkpoint_by_cell_rpt=_screen_checkpoints(tmp_path),
            output_root=results_dir / "bad_mode",
            volume_stress_mode="ai2020",
        )


def test_stage_a_aggregate_retains_failures_and_compares_triplets_and_controls(tmp_path):
    from scripts import joule_mj1_cccv_stage_a_screen as screen

    results_dir = tmp_path / "results"
    output_root = results_dir / "screen"
    results_dir.mkdir()
    rows = screen._registered_rows(
        checkpoint_by_cell_rpt=_screen_checkpoints(tmp_path),
        output_root=output_root,
        volume_stress_mode="gr_siox_composite",
    )
    manifest_path = results_dir / "manifest.json"
    manifest_path.write_text(json.dumps({
        "rows": rows, "results_dir": str(results_dir), "data_dir": str(tmp_path / "data")
    }), encoding="utf-8")
    loss_names = (
        "planar_sei_lithium_loss_mol", "crack_sei_lithium_loss_mol",
        "plating_lithium_loss_mol", "negative_lam_lithium_loss_mol",
        "positive_lam_lithium_loss_mol",
    )
    for row in rows:
        if row["index"] == 1:
            continue
        out = Path(row["output_dir"])
        out.mkdir(parents=True)
        if row["index"] == 13:
            pass
        elif row["index"] == 0:
            (out / "cccv_interval_report.json").write_text(json.dumps({
                "status": "cycle_failed", "completed_cycles": 2,
                "named_event_passed": 12, "named_event_expected": 12,
            }), encoding="utf-8")
        else:
            q0 = 3.0 + 0.001 * row["index"]
            q10 = q0 - (0.01 + 0.001 * row["index"])
            if row["index"] == 4:
                q0, q10 = 3.054770294, 3.040966325
            report = {
                "status": "completed", "completed_cycles": 10,
                "named_event_passed": 60, "named_event_expected": 60,
                "capacity_probes": [
                    {"cycle_index": 0, "status": "completed", "capacity_ah": q0},
                    {"cycle_index": 10, "status": "completed", "capacity_ah": q10},
                ],
                "stress_lam_summary": {"compressive_stress_pa_s_total": row["index"]},
                "loss_increments_cumulative_mol": {name: row["index"] * 1e-9 for name in loss_names},
            }
            (out / "cccv_interval_report.json").write_text(json.dumps(report), encoding="utf-8")
    old_dir = results_dir / "old_step_c"
    old_dir.mkdir()
    (old_dir / "cccv_interval_report.json").write_text(json.dumps({
        "capacity_probes": [
            {"cycle_index": 0, "capacity_ah": 3.054770294},
            {"cycle_index": 10, "capacity_ah": 3.040966325},
        ]
    }), encoding="utf-8")
    summary = screen.aggregate(SimpleNamespace(
        manifest=manifest_path, output_dir=output_root, old_step_c_report=old_dir,
    ))
    assert len(summary["rows"]) == 14
    assert summary["rows"][0]["status"] == "cycle_failed"
    assert summary["rows"][0]["q0_q10_status"] == "incomplete"
    assert summary["rows"][0]["q0_minus_q10_mah"] is None
    assert summary["rows"][1]["status"] == "missing"
    assert summary["rows"][1]["completed_cycles"] is None
    assert summary["rows"][1]["q0_minus_q10_mah"] is None
    assert summary["rows"][13]["status"] == "pending_curve_freeze"
    assert summary["rows"][13]["q0_minus_q10_mah"] is None
    assert summary["rows"][4]["q0_minus_q10_mah"] == pytest.approx(13.803969)
    triplet = summary["comparisons"]["same_initial_b0_protocol_triplets"]["cell_8_r400"]["results"]
    assert set(triplet) == {"M", "D", "H"}
    assert summary["comparisons"]["l8_d_single_factor_controls_vs_row4"]["10"]["deltas"]["q0_minus_q10_mah"] is not None
    assert summary["comparisons"]["row4_vs_old_step_c"]["status"] == "available"
    assert summary["comparisons"]["row4_vs_old_step_c"]["row4_delta_q0_mah"] == pytest.approx(0.0)
    assert summary["comparisons"]["row4_vs_old_step_c"]["row4_delta_q10_mah"] == pytest.approx(0.0)
    assert summary["comparisons"]["row4_vs_old_step_c"]["row4_delta_q0_minus_q10_mah"] == pytest.approx(0.0)
    assert (output_root / "stage_a_screen_summary.json").is_file()
    assert (output_root / "stage_a_screen_table.csv").is_file()
    assert "null" in (output_root / "stage_a_screen_table.csv").read_text(encoding="utf-8")
    with pytest.raises(FileExistsError, match="overwrite existing Stage A aggregate"):
        screen.aggregate(SimpleNamespace(
            manifest=manifest_path, output_dir=output_root, old_step_c_report=old_dir,
        ))
    partial_vs_full = screen._metric_delta(
        {"q0_q10_status": "incomplete", "throughput_capacity_total_ah": 12.0, "stress_lam_summary": {"compressive_stress_pa_s_total": 5.0}},
        {"q0_q10_status": "complete", "throughput_capacity_total_ah": 60.0, "stress_lam_summary": {"compressive_stress_pa_s_total": 50.0}},
    )
    assert partial_vs_full["throughput_capacity_total_ah"] is None
    assert partial_vs_full["stress_lam_summary"]["compressive_stress_pa_s_total"] is None


def test_nominal_provenance_rejects_same_code_counterfactual_markers():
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
                "phase": "ageing_cycle",
                "cell_id": 8,
                "cycle_number": cycle,
                "protocol_code": code,
                "all_named_events_completed": True,
                "completed_event_count": 6,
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
    metadata = {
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
    assert (
        validate_nominal_cccv_checkpoint_provenance(
            metadata,
            cell_id=8,
            rpt_cycle=400,
            protocol_history=protocol_history,
            source_evidence={"cycle_records": records},
        )["status"]
        == "accepted"
    )
    bad_records = [dict(item) for item in records]
    bad_records[-1] = {
        **bad_records[-1],
        "protocol_mode": "counterfactual_cccv",
        "is_counterfactual": True,
        "nominal_history_matched": False,
    }
    with pytest.raises(ValueError, match="counterfactual provenance"):
        validate_nominal_cccv_checkpoint_provenance(
            metadata,
            cell_id=8,
            rpt_cycle=400,
            protocol_history=protocol_history,
            source_evidence={"cycle_records": bad_records},
        )
    bad_meta = {
        **metadata,
        "provenance": {**metadata["provenance"], "upstream_protocol_mode": "counterfactual_cccv"},
    }
    with pytest.raises(ValueError, match="counterfactual CCCV checkpoint"):
        validate_nominal_cccv_checkpoint_provenance(
            bad_meta,
            cell_id=8,
            rpt_cycle=400,
            protocol_history=protocol_history,
            source_evidence={"cycle_records": records},
        )


def test_stage_a_q0_q10_requires_all_ten_cycles_and_all_sixty_events():
    from scripts.joule_mj1_cccv_stage_a_screen import _complete_q0_q10

    report = {
        "completed_cycles": 10, "named_event_passed": 60, "named_event_expected": 60,
        "capacity_probes": [
            {"cycle_index": 0, "status": "completed", "capacity_ah": 3.1},
            {"cycle_index": 10, "status": "completed", "capacity_ah": 3.0},
        ],
    }
    status, q0, q10, delta = _complete_q0_q10(report)
    assert (status, q0, q10) == ("complete", 3.1, 3.0)
    assert delta == pytest.approx(100.0)
    report["named_event_passed"] = 59
    assert _complete_q0_q10(report) == ("incomplete", None, None, None)


def _stage_a_7d_nominal_checkpoints(tmp_path):
    checkpoints = {}
    for cell_id, rpt_cycle, history in (
        (60, 200, "DHMDH"),
        (77, 200, "DHHDD"),
        (33, 300, "DDMDH"),
        (47, 300, "DDHMD"),
        (8, 400, "DMMHD"),
        (21, 400, "DMHMH"),
    ):
        interval_dir = tmp_path / "ckpts_nominal" / f"cell_{cell_id}_rpt_{rpt_cycle}"
        ckpt_path = interval_dir / f"rpt_{rpt_cycle}_checkpoint" / "endpoint_checkpoint.json"
        _screen_checkpoint(cell_id, rpt_cycle, history, ckpt_path)
        first_cycle = rpt_cycle - 99
        previous_code = None
        for cycle in range(first_cycle, rpt_cycle + 1):
            code = history[(cycle - 1) // 100]
            record = {
                "cycle_number": cycle,
                "status": "completed",
                "accepted_for_continuation": True,
                "protocol_code": code,
                "forward": {
                    "status": "completed",
                    "phase": "ageing_cycle",
                    "cell_id": cell_id,
                    "cycle_number": cycle,
                    "protocol_code": code,
                    "all_named_events_completed": True,
                    "completed_event_count": 6,
                    "step_results": _nominal_step_results(code),
                    "continuation_state_provenance": {
                        "cell_id": cell_id,
                        "completed_cycle": cycle,
                        "completed_event": "m_cycle_complete",
                        "protocol_code": code,
                        "state_kind": "pybamm_solution",
                        "source": "joule_mj1_7d_forward.run_m_cycle",
                    },
                    "starting_state_provenance": (
                        {
                            "cell_id": cell_id,
                            "completed_cycle": cycle - 1,
                            "completed_event": f"rpt{cycle - 1}_two_mode_protocol_complete",
                            "protocol_code": history,
                            "full_rpt_protocol_complete": True,
                            "next_m_cycle": cycle,
                            "state_kind": "pybamm_solution",
                        }
                        if cycle == first_cycle
                        else {
                            "cell_id": cell_id,
                            "completed_cycle": cycle - 1,
                            "completed_event": "m_cycle_complete",
                            "protocol_code": previous_code,
                            "state_kind": "pybamm_solution",
                        }
                    ),
                },
            }
            (interval_dir / f"m_cycle_{cycle}.json").write_text(
                json.dumps(record), encoding="utf-8"
            )
            previous_code = code
        checkpoints[(cell_id, rpt_cycle)] = ckpt_path
    return checkpoints


def _stage_a_7d_prepared(tmp_path, monkeypatch):
    from scripts import joule_mj1_cccv_stage_a_7d_scan as scan

    data_dir = tmp_path / "data"
    results_dir = tmp_path / "results"
    data_dir.mkdir()
    results_dir.mkdir()
    checkpoints = _stage_a_7d_nominal_checkpoints(tmp_path)
    monkeypatch.setattr(scan, "_resolve_checkpoints", lambda _root: checkpoints)
    manifest = results_dir / "stage_a_7d" / "manifest.json"
    scan.prepare(SimpleNamespace(
        data_dir=data_dir,
        results_dir=results_dir,
        manifest=manifest,
        model_dir=tmp_path / "main-model" / "n8",
    ))
    return scan, manifest, checkpoints


def _stage_a_7d_run_manifest(row):
    has_physics = row.get("lam_mode") is not None
    model_opts = (
        {"loss of active material": ["asymmetric stress-driven", "stress-driven"]}
        if row.get("lam_mode") == "asymmetric_stress"
        else {}
    )
    param_opts = (
        {
            "Negative electrode LAM constant proportional term (compressive) [s-1]": 10.0
            ** float(row["lam_beta_n_log10"]),
            "Negative electrode LAM constant proportional term (tensile) [s-1]": 10.0
            ** float(row["lam_beta_n_log10"]),
        }
        if row.get("lam_mode") == "asymmetric_stress"
        else {}
    )
    return {
        "status": "completed",
        "cell_id": row["cell_id"],
        "start_rpt_cycle": row["start_rpt"],
        "end_rpt_cycle": row["end_rpt"],
        "max_cycles": row["max_cycles"],
        "checkpoint_path": row["checkpoint_path"],
        "protocol_history": row["protocol_history"],
        "eleven_d_mode": "B2",
        "eleven_d_selection": "draw",
        "eleven_d_seed": 0,
        "model_dir": row["model_dir"],
        "seven_d_source": {
            "seven_d_mode": row["seven_d_mode"],
            "seven_d_log10": list(row["seven_d_log10"]),
        },
        "protocol_mode": row["protocol_mode"],
        "is_counterfactual": row["is_counterfactual"],
        "counterfactual_protocol_code": row.get("counterfactual_protocol_code"),
        "equation_diagnostic": {
            "model_option_overrides": model_opts,
            "parameter_overrides": param_opts,
            "extra_external_reservoir_ul": 0.0,
            "graphite_volume_stress_mode": None,
            "volume_change_spec": None,
            "enable_stress_lam_telemetry": True,
        },
        "equation_diagnostic_has_physics_overrides": has_physics,
        "stress_lam_telemetry_enabled": True,
    }


def _stage_a_7d_report(row, *, e0=None, e100=None, q_decay=None):
    from scripts.joule_mj1_cccv_stage_a_7d_scan import LOSS_NAMES, STRESS_NAMES

    index = row["index"]
    e0 = (index + 1.0) if e0 is None else float(e0)
    if index == 0 and e0 == index + 1.0:
        e0 = -5.815
    e100 = (0.5 + index / 10.0) if e100 is None else float(e100)
    q_decay = (index + 1.0) if q_decay is None else float(q_decay)
    q_reload = 3.0 + index / 1000.0
    q_obs_start = q_reload - e0 / 1000.0
    q_pred_end = 2.7 + index / 10000.0
    terminal = None
    if not row["is_counterfactual"]:
        terminal = {
            "status": "completed",
            "rpt_cycle": row["end_rpt"],
            "completed_mode_rates": [0.1],
            "full_rpt_protocol_complete": False,
            "checkpoint_exported": False,
            "checkpoint_path": None,
            "q_pred_end_ah": q_pred_end,
            "q_obs_end_ah": q_pred_end - e100 / 1000.0,
            "end_error_mah": e100,
            "capacity_qv": {"encoded_qv_rmse": 0.02 + index / 1000.0},
        }
    return {
        "status": "completed",
        "cell_id": row["cell_id"],
        "start_rpt_cycle": row["start_rpt"],
        "end_rpt_cycle": row["end_rpt"],
        "protocol_history": row["protocol_history"],
        "protocol_mode": row["protocol_mode"],
        "is_counterfactual": row["is_counterfactual"],
        "counterfactual_protocol_code": row.get("counterfactual_protocol_code"),
        "stress_lam_telemetry_enabled": True,
        "protocol_code_by_cycle": {
            str(c): row["protocol_code"]
            for c in range(int(row["start_rpt"]) + 1, int(row["end_rpt"]) + 1)
        },
        "completed_cycles": 100,
        "named_event_passed": 600,
        "named_event_expected": 600,
        "terminal_checkpoint_path": None,
        "terminal_rpt": terminal,
        "q_reload_ah": q_reload,
        "q_obs_start_ah": q_obs_start,
        "reload_error_mah": e0,
        "capacity_probes": [
            {"cycle_index": 0, "status": "completed", "capacity_ah": 3.2 + index / 10000.0},
            {"cycle_index": 100, "status": "completed", "capacity_ah": 3.2 + index / 10000.0 - q_decay / 1000.0},
        ],
        "initial_post_rpt": {"qv_diagnostic": {"encoded_qv_rmse": 0.01 + index / 1000.0}},
        "stress_lam_summary": {name: float(index + i) for i, name in enumerate(STRESS_NAMES)},
        "loss_increments_cumulative_mol": {name: index * (i + 1) * 1e-9 for i, name in enumerate(LOSS_NAMES)},
        "wetted_fraction_start": 0.99 - index / 10000.0,
        "wetted_fraction_end": 0.95 - index / 10000.0,
        "wetted_fraction_min": 0.94 - index / 10000.0,
        "throughput_capacity_total_ah": 700.0 + index,
        "max_abs_li_balance_residual_mol": index * 1e-12,
        "max_abs_ec_balance_residual_mol": index * 1e-18,
        "max_abs_pore_volume_residual_m3": index * 1e-22,
    }


def test_stage_a_7d_prepare_fixed_48_roster_bounds_checkpoints_and_no_overwrite(tmp_path, monkeypatch):
    from scripts import joule_mj1_cccv_stage_a_7d_scan as scan

    script, manifest, checkpoints = _stage_a_7d_prepared(tmp_path, monkeypatch)
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    assert payload["row_count"] == 48
    assert [row["index"] for row in payload["rows"]] == list(range(48))
    assert len({row["row_id"] for row in payload["rows"]}) == 48
    assert payload["group_counts"] == {
        "nominal_7d_scan": 42,
        "lam_diagnostic_control": 2,
        "counterfactual_protocol_control": 4,
    }
    assert payload["calibration_candidate_count"] == 42
    assert payload["diagnostic_control_count"] == 6
    assert payload["sealed_test_cells"] == [22, 43, 66]
    assert payload["exact_waveform_match"] is False
    assert payload["parameter_truth_available"] is False
    assert payload["verdict_emitted"] is False
    points = scan._registered_points()
    prior = scan._prior()
    for cell_index in range(6):
        rows = payload["rows"][cell_index * 7:(cell_index + 1) * 7]
        assert [row["seven_d_point"] for row in rows] == list(scan.POINT_ORDER)
        assert all(row["row_group"] == "nominal_7d_scan" and row["in_calibration_grid"] for row in rows)
        assert all(row["max_cycles"] == 100 and row["probe_every"] == 100 for row in rows)
        assert all(row["full_two_mode_rpt"] is False and row["checkpoint_exported"] is False for row in rows)
        assert all(row["enable_stress_lam_telemetry"] is True and row["extra_reservoir_ul"] == 0.0 for row in rows)
        assert all(row["cell_id"] not in (22, 43, 66) for row in rows)
    for row in payload["rows"]:
        assert row["seven_d_log10"] == points[row["seven_d_point"]]["values"]
        assert len(row["seven_d_log10"]) == 7
        for value, spec in zip(row["seven_d_log10"], prior):
            assert spec.lower <= value <= spec.upper
    assert payload["rows"][2]["seven_d_log10"][1] == -4.522879
    assert payload["rows"][42]["seven_d_point"] == "S_lam"
    assert payload["rows"][42]["lam_mode"] == "asymmetric_stress"
    assert payload["rows"][42]["lam_beta_n_log10"] == -8.0
    assert payload["rows"][44]["counterfactual_protocol_code"] == "M"
    assert payload["rows"][47]["counterfactual_protocol_code"] == "H"
    with pytest.raises(FileExistsError, match="manifest"):
        scan.prepare(SimpleNamespace(
            data_dir=tmp_path / "data", results_dir=tmp_path / "results", manifest=manifest,
            model_dir=tmp_path / "main-model" / "n8",
        ))

    invalid_checkpoints = dict(checkpoints)
    bad_path = tmp_path / "ckpts" / "bad-source.json"
    bad_path.parent.mkdir(parents=True, exist_ok=True)
    bad = json.loads(checkpoints[(60, 200)].read_text(encoding="utf-8"))
    bad["provenance"]["source"] = "spoofed_run_rpt_batch"
    bad_path.write_text(json.dumps(bad), encoding="utf-8")
    invalid_checkpoints[(60, 200)] = bad_path
    monkeypatch.setattr(script, "_resolve_checkpoints", lambda _root: invalid_checkpoints)
    with pytest.raises(ValueError, match="full-charge event, protocol_code and source"):
        script.prepare(SimpleNamespace(
            data_dir=tmp_path / "data", results_dir=tmp_path / "results",
            manifest=tmp_path / "results" / "bad-checkpoint.json", model_dir=tmp_path / "model",
        ))

    monkeypatch.setattr(script, "_resolve_checkpoints", lambda _root: checkpoints)
    original_source_contract = script._source_contract
    def sealed_contract():
        config, endpoints = original_source_contract()
        endpoints[60]["group"] = "test"
        return config, endpoints
    monkeypatch.setattr(script, "_source_contract", sealed_contract)
    with pytest.raises(ValueError, match="sealed test cell"):
        script.prepare(SimpleNamespace(
            data_dir=tmp_path / "data", results_dir=tmp_path / "results",
            manifest=tmp_path / "results" / "sealed.json", model_dir=tmp_path / "model",
        ))

    monkeypatch.setattr(script, "_source_contract", original_source_contract)
    registered = script._registered_rows(
        checkpoint_by_cell_rpt=checkpoints,
        output_root=tmp_path / "results" / "stage_a_7d_existing",
        model_dir=tmp_path / "main-model" / "n8",
    )
    Path(registered[0]["output_dir"]).mkdir(parents=True)
    with pytest.raises(FileExistsError, match="row output directory"):
        script.prepare(SimpleNamespace(
            data_dir=tmp_path / "data", results_dir=tmp_path / "results",
            manifest=tmp_path / "results" / "stage_a_7d_existing" / "other.json",
            model_dir=tmp_path / "main-model" / "n8",
        ))


def test_stage_a_7d_run_one_contract_counterfactual_and_tamper_rejection(tmp_path, monkeypatch):
    from scripts import joule_mj1_cccv_interval as interval
    from scripts import joule_mj1_cccv_stage_a_7d_scan as scan

    _, manifest, _ = _stage_a_7d_prepared(tmp_path, monkeypatch)
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    calls = []
    by_output = {row["output_dir"]: row for row in payload["rows"]}
    monkeypatch.setattr(
        interval,
        "run",
        lambda parsed: calls.append(parsed) or _stage_a_7d_report(by_output[str(parsed.output_dir)]),
    )

    # Run dispatch uses the required 100-cycle/probe contract and keeps single-mode RPT.
    assert scan.run_one(SimpleNamespace(manifest=manifest, index=0)) == 0
    assert calls[-1].max_cycles == 100 and calls[-1].probe_every == 100
    assert calls[-1].full_two_mode_rpt is False
    assert calls[-1].seven_d_mode == "prior_mode"
    assert scan.run_one(SimpleNamespace(manifest=manifest, index=42)) == 0
    assert calls[-1].lam_mode == "asymmetric_stress"
    assert calls[-1].seven_d_mode == "explicit"
    assert calls[-1].seven_d_values[5] == -8.0
    assert scan.run_one(SimpleNamespace(manifest=manifest, index=44)) == 0
    assert calls[-1].counterfactual_protocol_code == "M"
    assert calls[-1].seven_d_mode == "explicit"

    row0 = payload["rows"][0]
    nominal = _stage_a_7d_report(row0)
    assert scan._execution_complete(row0, nominal) is True
    assert scan._execution_complete(row0, {**nominal, "terminal_rpt": None}) is False
    exported = {**nominal, "terminal_rpt": {**nominal["terminal_rpt"], "checkpoint_exported": True}}
    assert scan._execution_complete(row0, exported) is False
    short_events = {**nominal, "named_event_passed": 599}
    assert scan._execution_complete(row0, short_events) is False
    short_cycles = {**nominal, "completed_cycles": 99}
    assert scan._execution_complete(row0, short_cycles) is False
    bad_end_probe = {
        **nominal,
        "capacity_probes": [nominal["capacity_probes"][0], {"cycle_index": 100, "status": "completed", "capacity_ah": float("nan")}],
    }
    assert scan._execution_complete(row0, bad_end_probe) is False
    missing_probe = {**nominal, "capacity_probes": nominal["capacity_probes"][:1]}
    assert scan._execution_complete(row0, missing_probe) is False

    counterfactual = payload["rows"][44]
    cf_report = _stage_a_7d_report(counterfactual)
    assert cf_report["terminal_rpt"] is None
    assert scan._execution_complete(counterfactual, cf_report) is True
    assert scan._execution_complete(counterfactual, {**cf_report, "terminal_rpt": nominal["terminal_rpt"]}) is False
    cf_missing_terminal_key = dict(cf_report)
    cf_missing_terminal_key.pop("terminal_rpt")
    assert scan._execution_complete(counterfactual, cf_missing_terminal_key) is False
    assert scan._execution_complete(counterfactual, missing_probe) is False
    # Wrong-cell report dropped into row 0 must fail identity validation.
    wrong_cell_report = _stage_a_7d_report(payload["rows"][29])
    assert scan._execution_complete(row0, wrong_cell_report) is False

    for row_index, mutation, pattern in (
        (1, lambda row: row.update(cell_id=22), "sealed test cell"),
        (2, lambda row: row["seven_d_log10"].__setitem__(0, -5.0), "seven_d_log10"),
        (3, lambda row: row["seven_d_log10"].__setitem__(0, -16.999999999999996), "seven_d_log10"),
        (3, lambda row: row.update(full_two_mode_rpt=True), "full_two_mode_rpt"),
        (4, lambda row: row.update(checkpoint_exported=True), "checkpoint_exported"),
        (42, lambda row: row.update(checkpoint_path=payload["rows"][0]["checkpoint_path"]), "shared interval checkpoint"),
    ):
        tampered = json.loads(manifest.read_text(encoding="utf-8"))
        mutation(tampered["rows"][row_index])
        path = tmp_path / "results" / "stage_a_7d" / f"tampered-{row_index}-{pattern[:6].strip()}.json"
        tampered["manifest_path"] = str(path)
        path.write_text(json.dumps(tampered), encoding="utf-8")
        with pytest.raises(ValueError, match=pattern):
            scan.run_one(SimpleNamespace(manifest=path, index=row_index))

    existing = payload["rows"][5]["output_dir"]
    Path(existing).mkdir(parents=True)
    with pytest.raises(FileExistsError, match="row output"):
        scan.run_one(SimpleNamespace(manifest=manifest, index=5))


def test_stage_a_7d_aggregate_and_loo_keep_controls_out_and_compute_comparisons(tmp_path, monkeypatch):
    from scripts import joule_mj1_cccv_stage_a_7d_scan as scan

    _, manifest, _ = _stage_a_7d_prepared(tmp_path, monkeypatch)
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    for row in payload["rows"]:
        report = _stage_a_7d_report(row)
        if row["index"] in (42, 43):
            report = _stage_a_7d_report(row, e0=0.0, e100=0.0)
        if row["index"] == 44:
            report = _stage_a_7d_report(row, q_decay=10.0)
        output_dir = Path(row["output_dir"])
        output_dir.mkdir(parents=True)
        (output_dir / "run_manifest.json").write_text(
            json.dumps(_stage_a_7d_run_manifest(row)), encoding="utf-8"
        )
        (output_dir / "cccv_interval_report.json").write_text(json.dumps(report), encoding="utf-8")
    step_dir = tmp_path / "step_d"
    step_dir.mkdir()
    step_d = {
        "cell_id": 8,
        "start_rpt_cycle": 400,
        "end_rpt_cycle": 500,
        "protocol_history": "DMMHD",
        "q_reload_ah": 3.1,
        "capacity_probes": [
            {"cycle_index": 0, "capacity_ah": 3.0},
            {"cycle_index": 100, "capacity_ah": 2.9},
        ],
        "terminal_rpt": {
            "completed_mode_rates": [0.1, 0.5],
            "q_pred_end_ah": 2.8,
            "q_obs_end_ah": 2.79,
            "end_error_mah": 10.0,
        },
    }
    (step_dir / "cccv_interval_report.json").write_text(json.dumps(step_d), encoding="utf-8")
    summary = scan.aggregate(SimpleNamespace(manifest=manifest, output_dir=tmp_path / "results" / "stage_a_7d", step_d_report=step_dir))
    assert len(summary["rows"]) == 48
    assert sum(row["in_calibration_grid"] for row in summary["rows"]) == 42
    assert sum(not row["in_calibration_grid"] for row in summary["rows"]) == 6
    row2 = summary["rows"][2]
    assert row2["e0_mah"] == pytest.approx(3.0)
    assert row2["e100_mah"] == pytest.approx(0.7)
    assert row2["r_delta_mah"] == pytest.approx(2.3)
    assert row2["dq_sim_rpt_mah"] == pytest.approx(1000 * (row2["q_reload_ah"] - row2["q_pred_end_ah"]))
    assert row2["dq_obs_rpt_mah"] == pytest.approx(1000 * (row2["q_obs_start_ah"] - row2["q_obs_end_ah"]))
    assert row2["q0_minus_q100_probe_mah"] == pytest.approx(3.0)
    assert row2["start_encoded_qv_rmse"] == pytest.approx(0.012)
    assert row2["end_encoded_qv_rmse"] == pytest.approx(0.022)
    assert row2["checkpoint_exported"] is False
    axis = summary["comparisons"]["single_axis_effects_vs_S"]["by_cell"]["cell_60_r200"]
    assert axis["effects"]["S_D - S"]["delta_vs_S"]["r_delta_mah"] == pytest.approx(0.9)
    assert axis["effects"]["S_V - S"]["delta_vs_S"]["q0_minus_q100_probe_mah"] == pytest.approx(2.0)
    assert axis["effects"]["S_cr - S"]["delta_vs_S"]["loss_increments_cumulative_mol"][scan.LOSS_NAMES[0]] == pytest.approx(3e-9)
    assert axis["effects"]["S_lam - S"]["delta_vs_S"]["stress_lam_summary"][scan.STRESS_NAMES[0]] == pytest.approx(4.0)
    assert "B0 is a joint-corner control" in summary["comparisons"]["single_axis_effects_vs_S"]["scope"]
    lam = summary["comparisons"]["lam_controls_vs_nominal_S_lam"]["cell_8_r400_D"]
    assert lam["asymmetric_stress_row"]["index"] == 42
    assert lam["nominal_S_lam_row"]["index"] == 34
    assert lam["delta_asymmetric_stress_minus_nominal"]["r_delta_mah"] is not None
    cell8_triplet = summary["comparisons"]["same_initial_S_protocol_triplets"]["cell_8_r400"]
    assert cell8_triplet["protocol_rows"] == {"M": 44, "D": 30, "H": 45}
    assert cell8_triplet["ordering_by_q0_minus_q100_probe_mah_descending"] == ["H", "D", "M"]
    assert set(cell8_triplet["telemetry_and_ledger"]) == {"M", "D", "H"}
    assert summary["comparisons"]["cell60_reload_offset_note"]["e0_mah"] == pytest.approx(-5.815)
    old = summary["comparisons"]["cell8_b0_vs_step_d"]
    assert old["status"] == "available"
    assert old["b0_index"] == 29
    assert old["b0_row_id"] == "cell8_r400_500_D_B0"
    assert old["step_d_rpt_mode_rates"] == [0.1, 0.5]
    assert old["b0_rpt_mode_rates"] == [0.1]
    assert "two-mode RPT" in old["comparison_scope_note"]
    assert summary["rows"][29]["seven_d_point"] == "B0"
    assert old["b0_minus_step_d"]["q_reload_ah"] == pytest.approx(summary["rows"][29]["q_reload_ah"] - 3.1)
    bad_step_dir = tmp_path / "bad_step_d"
    bad_step_dir.mkdir()
    (bad_step_dir / "cccv_interval_report.json").write_text(
        json.dumps({**step_d, "cell_id": 60}), encoding="utf-8"
    )
    assert scan._step_d_comparison(bad_step_dir, summary["rows"][29])["status"] == "invalid_reference"

    # Mismatched report identity or run_manifest in aggregate is flagged and kept in denominator.
    wrong_row0_dir = Path(payload["rows"][0]["output_dir"])
    saved_row0 = (wrong_row0_dir / "cccv_interval_report.json").read_text(encoding="utf-8")
    (wrong_row0_dir / "cccv_interval_report.json").write_text(
        json.dumps(_stage_a_7d_report(payload["rows"][29])), encoding="utf-8"
    )
    mismatch_summary = scan.aggregate(
        SimpleNamespace(
            manifest=manifest,
            output_dir=tmp_path / "results" / "stage_a_7d_mismatch",
            step_d_report=None,
        )
    )
    assert mismatch_summary["rows"][0]["status"] == "report_identity_mismatch"
    assert mismatch_summary["rows"][0]["run_complete"] is False
    assert mismatch_summary["rows"][0]["r_delta_mah"] is None
    assert "cell_id" in str(mismatch_summary["rows"][0]["failure_message"])
    (wrong_row0_dir / "cccv_interval_report.json").write_text(saved_row0, encoding="utf-8")

    saved_manifest0 = (wrong_row0_dir / "run_manifest.json").read_text(encoding="utf-8")
    bad_m0 = _stage_a_7d_run_manifest(payload["rows"][0])
    bad_m0["seven_d_source"]["seven_d_log10"][0] = -17.0
    (wrong_row0_dir / "run_manifest.json").write_text(json.dumps(bad_m0), encoding="utf-8")
    bad_m_summary = scan.aggregate(
        SimpleNamespace(
            manifest=manifest,
            output_dir=tmp_path / "results" / "stage_a_7d_bad_manifest",
            step_d_report=None,
        )
    )
    assert bad_m_summary["rows"][0]["status"] == "report_identity_mismatch"
    assert bad_m_summary["rows"][0]["run_complete"] is False
    assert "seven_d_log10" in str(bad_m_summary["rows"][0]["failure_message"])
    (wrong_row0_dir / "run_manifest.json").write_text(saved_manifest0, encoding="utf-8")
    assert (tmp_path / "results" / "stage_a_7d" / "stage_a_7d_scan_summary.json").is_file()
    assert (tmp_path / "results" / "stage_a_7d" / "stage_a_7d_scan_table.csv").is_file()
    with pytest.raises(FileExistsError, match="overwrite"):
        scan.aggregate(SimpleNamespace(manifest=manifest, output_dir=tmp_path / "results" / "stage_a_7d", step_d_report=step_dir))

    # Diagnostic rows can carry arbitrarily attractive residuals without entering calibration.
    loo_rows = [dict(row) for row in summary["rows"]]
    for row in loo_rows[:42]:
        point_rank = row["index"] % 7
        cell_rank = row["index"] // 7
        row["r_delta_mah"] = float(point_rank + 1) + cell_rank / 100.0
        row["e100_mah"] = float(point_rank + 1) + cell_rank / 100.0
    control_zero = json.loads(json.dumps(loo_rows))
    for row in control_zero[42:]:
        row["run_complete"] = True
        row["r_delta_mah"] = 0.0
        row["e100_mah"] = 0.0
    base_loo = scan._fit_loo(loo_rows)
    assert base_loo["full_six_cell_dev_fit"]["selected_point"] == "prior_mode"
    assert base_loo["leave_one_cell_out"]["folds"][0]["selected_point"] == "prior_mode"
    assert base_loo["same_protocol_loo"]["folds"][0]["selected_point"] == "prior_mode"
    assert scan._fit_loo(control_zero) == base_loo

    summary_path = tmp_path / "results" / "stage_a_7d" / "stage_a_7d_scan_summary.json"
    fit_path = tmp_path / "results" / "fit_loo"
    fit = scan.fit_loo(SimpleNamespace(summary=summary_path, manifest=None, output_dir=fit_path))
    assert fit["loo_scope"] == "7d_point_selection_under_fixed_upstream_weights"
    assert fit["sealed_test_cells"] == [22, 43, 66]
    assert fit["parameter_truth_available"] is False and fit["verdict_emitted"] is False
    assert fit["full_six_cell_dev_fit"]["selected_point"] in scan.POINT_ORDER
    assert fit["diagnostic_control_count_excluded"] == 6
    controls_path = tmp_path / "results" / "stage_a_7d" / "controls_zero_summary.json"
    controls_summary = json.loads(summary_path.read_text(encoding="utf-8"))
    for row in controls_summary["rows"][42:]:
        row["run_complete"] = True
        row["r_delta_mah"] = 0.0
        row["e100_mah"] = 0.0
    controls_path.write_text(json.dumps(controls_summary), encoding="utf-8")
    fit_controls_zero = scan.fit_loo(SimpleNamespace(
        summary=controls_path, manifest=None, output_dir=tmp_path / "results" / "fit_loo_controls_zero"
    ))
    for section in ("leave_one_cell_out", "same_protocol_loo", "full_six_cell_dev_fit"):
        assert fit_controls_zero[section] == fit[section]
    with pytest.raises(FileExistsError, match="overwrite"):
        scan.fit_loo(SimpleNamespace(summary=summary_path, manifest=None, output_dir=fit_path))


def test_stage_a_7d_loo_is_holdout_independent_and_keeps_failures_in_six_cell_denominators(tmp_path, monkeypatch):
    from scripts import joule_mj1_cccv_stage_a_7d_scan as scan

    _, manifest, _ = _stage_a_7d_prepared(tmp_path, monkeypatch)
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    rows = []
    for row in payload["rows"]:
        result = scan._report_metrics(row, _stage_a_7d_report(row), None, Path(row["output_dir"]) / "cccv_interval_report.json")
        if row["index"] < 42:
            point_rank = row["index"] % 7
            cell_rank = row["index"] // 7
            result["r_delta_mah"] = float(point_rank + 1) + cell_rank / 100.0
            result["e100_mah"] = float(point_rank + 1) + cell_rank / 100.0
        rows.append(result)
    baseline = scan._fit_loo(rows)

    summary_template = {
        "row_count": 48,
        "group_counts": dict(scan.ROW_GROUP_COUNTS),
        "calibration_candidate_count": 42,
        "diagnostic_control_count": 6,
        "sealed_test_cells": [22, 43, 66],
        "results_dir": str(tmp_path / "results"),
        "manifest_path": str(manifest),
        "exact_waveform_match": False,
        "parameter_truth_available": False,
        "verdict_emitted": False,
    }
    def run_public_fit(name, fit_rows):
        source = tmp_path / "results" / f"{name}_summary.json"
        source.write_text(json.dumps({**summary_template, "rows": fit_rows}), encoding="utf-8")
        return scan.fit_loo(SimpleNamespace(
            summary=source, manifest=None, output_dir=tmp_path / "results" / name
        ))
    baseline_public = run_public_fit("loo_baseline", rows)

    # For each held-out cell, changing all seven held-out residuals cannot change either selected point.
    for cell_rank, (cell_id, _, _) in enumerate(scan.CELL_INTERVALS):
        mutated = [dict(row) for row in rows]
        for row in mutated[:42]:
            if row["cell_id"] == cell_id:
                row["r_delta_mah"] = (-10000.0 if row["seven_d_point"] == "prior_mode" else 10000.0)
        changed = scan._fit_loo(mutated)
        assert changed["leave_one_cell_out"]["folds"][cell_rank]["selected_point"] == baseline["leave_one_cell_out"]["folds"][cell_rank]["selected_point"]
        assert changed["same_protocol_loo"]["folds"][cell_rank]["selected_point"] == baseline["same_protocol_loo"]["folds"][cell_rank]["selected_point"]
        changed_public = run_public_fit(f"loo_holdout_{cell_id}", mutated)
        assert changed_public["leave_one_cell_out"]["folds"][cell_rank]["selected_point"] == baseline_public["leave_one_cell_out"]["folds"][cell_rank]["selected_point"]
        assert changed_public["same_protocol_loo"]["folds"][cell_rank]["selected_point"] == baseline_public["same_protocol_loo"]["folds"][cell_rank]["selected_point"]

    # Missing one training cell removes that point from eligibility for both selection rules.
    missing_training = [dict(row) for row in rows]
    prior_cell77 = next(row for row in missing_training[:42] if row["cell_id"] == 77 and row["seven_d_point"] == "prior_mode")
    prior_cell77.update(run_complete=False, r_delta_mah=None)
    loo_missing = scan._fit_loo(missing_training)
    assert loo_missing["leave_one_cell_out"]["folds"][0]["selected_point"] != "prior_mode"

    missing_pair = [dict(row) for row in rows]
    prior_cell47 = next(row for row in missing_pair[:42] if row["cell_id"] == 47 and row["seven_d_point"] == "prior_mode")
    prior_cell47.update(run_complete=False, r_delta_mah=None)
    same_missing = scan._fit_loo(missing_pair)
    assert same_missing["same_protocol_loo"]["folds"][0]["selected_point"] != "prior_mode"

    # A failed held-out cell remains one of six, and equality at 5 mAh is not a hit.
    fixed = [dict(row) for row in rows]
    for row in fixed[:42]:
        point_rank = row["index"] % 7
        row["r_delta_mah"] = float(point_rank)
        row["e100_mah"] = float(point_rank)
    for row in fixed[:42]:
        if row["cell_id"] == 60 and row["seven_d_point"] == "prior_mode":
            row["r_delta_mah"] = 5.0
            row["e100_mah"] = 5.0
        if row["cell_id"] == 60 and row["seven_d_point"] == "prior_mode":
            row["run_complete"] = False
            row["r_delta_mah"] = None
            row["e100_mah"] = None
    failed_fit = scan._fit_loo(fixed)
    fold60 = failed_fit["leave_one_cell_out"]["folds"][0]
    assert fold60["selected_point"] == "prior_mode"
    assert fold60["evaluation"]["status"] == "failed_or_missing"
    assert failed_fit["leave_one_cell_out"]["eligible_folds"] == 6
    assert failed_fit["leave_one_cell_out"]["evaluated_folds"] == 5
    assert failed_fit["leave_one_cell_out"]["evaluated_folds_denominator"] == 6
    assert failed_fit["leave_one_cell_out"]["strict_lt_5mah_r_delta_hits"]["denominator"] == 6

    boundary = [dict(row) for row in rows]
    for row in boundary[:42]:
        row["r_delta_mah"] = 0.0 if row["seven_d_point"] == "prior_mode" else 10.0
        row["e100_mah"] = 0.0 if row["seven_d_point"] == "prior_mode" else 10.0
    for row in boundary[:42]:
        if row["cell_id"] == 60 and row["seven_d_point"] == "prior_mode":
            row["r_delta_mah"] = 5.0
            row["e100_mah"] = 5.0
    boundary_fit = scan._fit_loo(boundary)
    assert boundary_fit["leave_one_cell_out"]["folds"][0]["selected_point"] == "prior_mode"
    assert boundary_fit["leave_one_cell_out"]["folds"][0]["evaluation"]["strict_lt_5mah_r_delta"] is False
    assert boundary_fit["leave_one_cell_out"]["folds"][0]["evaluation"]["strict_lt_5mah_e100"] is False
    assert boundary_fit["leave_one_cell_out"]["strict_lt_5mah_r_delta_hits"] == {"hits": 5, "denominator": 6}
    assert boundary_fit["leave_one_cell_out"]["strict_lt_5mah_e0_hits"]["denominator"] == 6
    assert boundary_fit["leave_one_cell_out"]["mae_abs_r_delta_expected_folds"] == 6
    assert boundary_fit["full_six_cell_dev_fit"]["strict_lt_5mah_e0_hits"]["denominator"] == 6
    assert boundary_fit["same_interval_reachability"]["strict_lt_5mah_r_delta_hits"]["denominator"] == 6


def test_cccv_verify_recomputes_strict_gates_roster_and_test_leakage(tmp_path, capsys):
    from decimal import Decimal
    from scripts import joule_mj1_cccv_interval as cli

    roster_path = tmp_path / "roster.json"
    roster = cli.build_interval_roster(
        data_dir=cli.PROJECT_ROOT / "data",
        output_path=roster_path,
    )
    assert len(roster["intervals"]) == 324
    assert len(roster["registered_groups"]["p1_6"]) == 6
    assert len(roster["registered_groups"]["val6"]) == 6
    assert len(roster["registered_groups"]["dev12"]) == 24

    reports_dir = tmp_path / "intervals"
    reports_dir.mkdir()
    target_rows = [
        row for row in roster["intervals"]
        if {"p1_6", "val6"} & set(row["roster_groups"])
    ]
    report_paths = {}
    for row in target_rows:
        q_start = float(row["start_observation"]["endpoint_capacity_ah"])
        q_end = float(row["end_observation"]["endpoint_capacity_ah"])
        m1_q_sim = float(Decimal(str(q_start)) + Decimal("0.004"))
        m3_q_sim = float(Decimal(str(q_end)) + Decimal("0.004"))
        start = row["start_rpt_cycle"]
        end = row["end_rpt_cycle"]
        cell_id = row["cell_id"]
        m1_q_initial = 0.062245
        probes = [
            {
                "cycle_index": index,
                "absolute_cycle": start + index,
                "status": "completed",
                "capacity_ah": 3.4 - index * 0.001,
                "fork_independent": True,
                "main_state_isolated": True,
                "branch_state_isolated": True,
            }
            for index in range(101)
        ]
        accepted_boundary = {
            "accepted": True,
            "diagnostics": {"physical_pore_volume_conservation_residual_m3": 0.0},
            "external_update": {
                "accepted": True,
                "diagnostics": {
                    "reaction_lithium_balance_residual_mol": 0.0,
                    "reaction_ec_balance_residual_mol": 0.0,
                    "post_reservoir_lithium_candidate_residual_mol": 0.0,
                    "post_reservoir_ec_candidate_residual_mol": 0.0,
                    "post_reservoir_volume_candidate_residual_m3": 0.0,
                    "solid_displacement_pore_residual_m3": 0.0,
                },
            },
        }
        batch = {
            "status": "completed",
            "accepted_for_continuation": True,
            "batch": {
                "cell_id": cell_id,
                "rpt_cycle": start,
                "batch_index": 0,
                "kind": "full_discharge",
                "mode_c_rate": 0.1,
            },
            "whole_cell_lithium_balance_residual_mol": 0.0,
            "boundary_update": accepted_boundary,
            "dryout_observables": {"physical_state_valid": True},
            "forward": {
                "status": "completed",
                "step_results": [
                    {
                        "event_completed": True,
                        "discharge_capacity_ah": [m1_q_initial, m1_q_initial + 0.7 * m1_q_sim],
                        "terminal_voltage_v": [3.0, 2.7],
                    },
                    {
                        "event_completed": True,
                        "discharge_capacity_ah": [m1_q_initial + 0.7 * m1_q_sim, m1_q_initial + m1_q_sim],
                        "terminal_voltage_v": [2.7, 2.5],
                    },
                ],
            },
        }
        report = {
            "cell_id": cell_id,
            "start_rpt_cycle": start,
            "end_rpt_cycle": end,
            "roster_groups": row["roster_groups"],
            "status": "completed",
            "protocol_mode": "nominal_cccv",
            "is_counterfactual": False,
            "m1_only": False,
            "initial_post_rpt": {"full_rpt_protocol_complete": True},
            "m1_gate": {
                "q_sim_ah": m1_q_sim,
                "q_obs_ah": q_start,
                "m1_pass": True,
                "batch_record": batch,
            },
            "capacity_probes": probes,
            "m2_probes": cli._m2_probe_summary(probes),
            "completed_cycles": 100,
            "attempted_cycles": 100,
            "last_accepted_cycle": end,
            "conservation_tolerances": {"lithium_mol": 2e-9, "pore_volume_m3": 1e-11},
            "cycle_records": [
                {
                    "cycle_number": start + index,
                    "status": "completed",
                    "accepted_for_continuation": True,
                    "whole_cell_lithium_balance_residual_mol": 0.0,
                    "boundary_update": accepted_boundary,
                    "dryout_observables": {"physical_state_valid": True},
                }
                for index in range(1, 101)
            ],
            "terminal_rpt": {
                "status": "completed",
                "rpt_cycle": end,
                "full_rpt_protocol_complete": True,
                "completed_mode_rates": [0.1, 0.5],
                "completed_step_count": 144,
                "q_pred_end_ah": m3_q_sim,
                "q_obs_end_ah": q_end,
                "capacity_qv": {"model_capacity_ah": m3_q_sim},
            },
            "exact_waveform_match": False,
            "parameter_truth_available": False,
            "verdict_emitted": False,
        }
        output = reports_dir / f"cell_{cell_id}_rpt_{start}" / "cccv_interval_report.json"
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report), encoding="utf-8")
        report_paths[(cell_id, start)] = output

    command = ["verify", "--roster", str(roster_path), "--reports-dir", str(reports_dir)]
    assert cli.main(command) == 0
    output = capsys.readouterr().out
    assert "DONE" in output
    summary = json.loads(output[: output.rfind("\nDONE")])
    assert summary["groups"]["p1_6"]["joint_pass_count"] == 6
    assert summary["groups"]["val6"]["joint_pass_count"] == 6
    assert summary["fixed_denominator"]["ledger_complete"] is True
    assert summary["test_split"]["zero_forward_reports"] is True
    assert summary["release_ready"] is False

    key = next(key for key in report_paths if key[0] == 60)
    path = report_paths[key]
    original = json.loads(path.read_text(encoding="utf-8"))

    equal_m1 = json.loads(json.dumps(original))
    q_obs = Decimal(str(equal_m1["m1_gate"]["q_obs_ah"]))
    q_sim = float(q_obs + Decimal("0.005"))
    q_initial = equal_m1["m1_gate"]["batch_record"]["forward"]["step_results"][0]["discharge_capacity_ah"][0]
    equal_m1["m1_gate"]["q_sim_ah"] = q_sim
    step0 = equal_m1["m1_gate"]["batch_record"]["forward"]["step_results"][0]["discharge_capacity_ah"]
    step1 = equal_m1["m1_gate"]["batch_record"]["forward"]["step_results"][1]["discharge_capacity_ah"]
    step0[-1] = q_initial + 0.7 * q_sim
    step1[0] = step0[-1]
    step1[-1] = q_initial + q_sim
    path.write_text(json.dumps(equal_m1), encoding="utf-8")
    assert cli.main(command) == 1
    assert "DONE" not in capsys.readouterr().out

    equal_m2 = json.loads(json.dumps(original))
    equal_m2["capacity_probes"][20]["capacity_ah"] = equal_m2["capacity_probes"][19]["capacity_ah"]
    equal_m2["m2_probes"]["capacities_ah"][20] = equal_m2["m2_probes"]["capacities_ah"][19]
    equal_m2["m2_probes"]["probe_records"][20]["capacity_ah"] = equal_m2["m2_probes"]["probe_records"][19]["capacity_ah"]
    path.write_text(json.dumps(equal_m2), encoding="utf-8")
    assert cli.main(command) == 1
    assert "DONE" not in capsys.readouterr().out

    equal_m3 = json.loads(json.dumps(original))
    q_obs_end = Decimal(str(equal_m3["terminal_rpt"]["q_obs_end_ah"]))
    q_sim_end = float(q_obs_end + Decimal("0.005"))
    equal_m3["terminal_rpt"]["q_pred_end_ah"] = q_sim_end
    equal_m3["terminal_rpt"]["capacity_qv"]["model_capacity_ah"] = q_sim_end
    path.write_text(json.dumps(equal_m3), encoding="utf-8")
    assert cli.main(command) == 1
    assert "DONE" not in capsys.readouterr().out

    path.write_text(json.dumps(original), encoding="utf-8")
    test_path = reports_dir / "test_leak" / "cccv_interval_report.json"
    test_path.parent.mkdir()
    test_path.write_text(json.dumps({"cell_id": 22, "start_rpt_cycle": 200, "end_rpt_cycle": 300}), encoding="utf-8")
    assert cli.main(command) == 1
    leaked = json.loads(capsys.readouterr().out)
    assert leaked["test_split"]["zero_forward_reports"] is False


def test_cccv_7d_grid_start_features_shared_slope_ridge_loo_and_roundtrip(tmp_path):
    from identification_7d.cccv_interval_model import (
        CANDIDATE_GRID,
        CANDIDATE_GRID_SHA256,
        CCCVInterval7DModel,
        FEATURE_NAMES,
        cross_cell_constant_baseline,
        evaluate_loo_folds,
        extract_cccv_7d_start_features,
    )
    from identification_7d.prior import decode_li2025_7d

    assert len(CANDIDATE_GRID) == 23
    assert len({tuple(point) for point in CANDIDATE_GRID}) == 23
    assert CANDIDATE_GRID_SHA256 == "8a73c892d3646c226312a18dddcaa27734d2d958a304a6e414b9e0b9dcc173d1"
    for point in CANDIDATE_GRID:
        decode_li2025_7d(point)
        assert (point[2], point[3], point[4]) == (-7.0, -10.0, -17.525828)
        assert -17.75 <= point[0] <= -17.0
        assert -4.522879 <= point[1] <= -4.282255
        assert -9.0 <= point[5] <= -8.0
        assert -25.0 <= point[6] <= -22.0

    start = extract_cccv_7d_start_features(
        protocol_code="D",
        start_rpt_cycle=300,
        observed_capacities_ah={200: 3.2, 300: 3.15, 400: 1.0},
        mean_log10_l_sei_m=-8.4,
        accessible_wetted_fraction=0.82,
    )
    changed_future = extract_cccv_7d_start_features(
        protocol_code="D",
        start_rpt_cycle=300,
        observed_capacities_ah={200: 3.2, 300: 3.15, 400: 3.4},
        mean_log10_l_sei_m=-8.4,
        accessible_wetted_fraction=0.82,
    )
    assert tuple(start) == FEATURE_NAMES
    assert start == changed_future
    assert start["prior_fade_rate"] == pytest.approx((3.2 - 3.15) / 3.5)

    contexts = []
    for cell_id in range(1, 7):
        for context_index in range(1 + cell_id % 2):
            features = {
                "is_protocol_D": 0.0,
                "is_protocol_H": 0.0,
                "start_rpt_cycle": float(200 + 100 * context_index),
                "q_start_norm": 0.8 + cell_id * 0.001 + context_index * 0.0002,
                "prior_fade_rate": cell_id * 0.0001,
                "mean_log10_l_sei_m": -8.5 + cell_id * 0.01,
                "accessible_wetted_fraction": 0.7 + cell_id * 0.01,
            }
            contexts.append({
                "cell_id": cell_id,
                "start_rpt_cycle": 200 + 100 * context_index,
                "features": features,
                "errors_ah": [0.02 + 0.001 * candidate + 0.0001 * cell_id + 0.0002 * context_index for candidate in range(23)],
            })
    expected_center = sum(
        sum(row["features"]["q_start_norm"] for row in contexts if row["cell_id"] == cell_id)
        / sum(row["cell_id"] == cell_id for row in contexts)
        for cell_id in range(1, 7)
    ) / 6
    expected_start_center = sum(
        sum(row["features"]["start_rpt_cycle"] for row in contexts if row["cell_id"] == cell_id)
        / sum(row["cell_id"] == cell_id for row in contexts)
        for cell_id in range(1, 7)
    ) / 6
    model = CCCVInterval7DModel.fit(contexts, lambdas=(0.1, 1.0, 10.0))
    assert model.center[0] == 0.0 and model.scale[0] == 1.0
    assert model.center[1] == 0.0 and model.scale[1] == 1.0
    assert model.center[2] == pytest.approx(expected_start_center)
    assert model.center[3] == pytest.approx(expected_center)
    assert len(model.slopes_ah) == 7 and len(model.intercepts_ah) == 23
    prediction = model.predict(start)
    assert len(prediction["predicted_residuals_ah"]) == 23
    assert prediction["seven_d_log10"] == list(CANDIDATE_GRID[prediction["selected_candidate_index"]])
    saved = model.save(tmp_path / "model.json")
    loaded = CCCVInterval7DModel.load(saved)
    assert loaded.predict(start) == prediction
    assert loaded.regularization == model.regularization
    assert loaded.to_dict()["parameter_truth_available"] is False
    assert loaded.to_dict()["verdict_emitted"] is False
    tied = CCCVInterval7DModel(
        center=(0.0,) * 7,
        scale=(1.0,) * 7,
        intercepts_ah=(0.0,) * 23,
        slopes_ah=(0.0,) * 7,
        regularization=1.0,
        lambda_cv_scores=(),
        training_cell_ids=(),
        training_context_count=0,
    )
    assert tied.predict(start)["selected_candidate_index"] == 0
    first_loo = evaluate_loo_folds(contexts, lambdas=(0.1, 1.0, 10.0))
    second_loo = evaluate_loo_folds(contexts, lambdas=(0.1, 1.0, 10.0))
    assert first_loo == second_loo
    assert len(first_loo["folds"]) == 6
    assert cross_cell_constant_baseline(contexts)["candidate_index"] == 0


def test_cccv_fit_7d_cli_freezes_the_registered_18_cell_model(tmp_path, capsys):
    from identification_7d.cccv_interval_model import CANDIDATE_GRID, CANDIDATE_GRID_SHA256, FEATURE_NAMES
    from scripts import joule_mj1_cccv_interval as cli

    pool = tmp_path / "training_pool"
    pool.mkdir()
    intervals = (*cli.DEFAULT_P1_6, *cli.DEFAULT_DEV12)
    protocol_by_cell = {60: "M", 77: "H", 33: "D", 47: "M", 8: "D", 21: "H"}
    for interval_index, (cell_id, start, end) in enumerate(intervals):
        protocol = protocol_by_cell.get(cell_id, ("M", "D", "H")[interval_index % 3])
        features = {
            "is_protocol_D": float(protocol == "D"),
            "is_protocol_H": float(protocol == "H"),
            "start_rpt_cycle": float(start),
            "q_start_norm": 0.8 + cell_id * 0.0001,
            "prior_fade_rate": cell_id * 0.00001,
            "mean_log10_l_sei_m": -8.5 + cell_id * 0.001,
            "accessible_wetted_fraction": 0.75 + cell_id * 0.0001,
        }
        assert tuple(features) == FEATURE_NAMES
        groups = cli._registered_interval_groups(cell_id, start, end)
        for candidate_index, candidate in enumerate(CANDIDATE_GRID):
            report = {
                "cell_id": cell_id,
                "start_rpt_cycle": start,
                "end_rpt_cycle": end,
                "roster_groups": groups,
                "status": "completed",
                "completed_cycles": 100,
                "m1_only": False,
                "start_features": features,
                "seven_d_log10": list(candidate),
                "terminal_rpt": {
                    "status": "completed",
                    "rpt_cycle": end,
                    "full_rpt_protocol_complete": True,
                    "completed_mode_rates": [0.1, 0.5],
                    "q_obs_end_ah": 3.0,
                    "capacity_qv": {"model_capacity_ah": 3.0 + 0.0001 * candidate_index},
                },
            }
            path = pool / f"cell_{cell_id}_rpt_{start}_candidate_{candidate_index}" / "cccv_interval_report.json"
            path.parent.mkdir()
            path.write_text(json.dumps(report), encoding="utf-8")

    model_path = tmp_path / "model" / "7D" / "joule_mj1_cccv_interval_model.json"
    report_path = tmp_path / "fit_report.json"
    loo_dir = tmp_path / "loo_models"
    rc = cli.main([
        "fit-7d",
        "--training-pool", str(pool),
        "--model-out", str(model_path),
        "--report-out", str(report_path),
        "--loo-models-dir", str(loo_dir),
    ])
    assert rc == 0
    result = json.loads(capsys.readouterr().out)
    saved = json.loads(model_path.read_text(encoding="utf-8"))
    assert result["training_cell_count"] == 18
    assert result["training_context_count"] == 30
    assert len(result["leave_one_cell_out"]["folds"]) == 18
    assert len(result["loo_model_paths"]) == 18
    fold_60 = json.loads(Path(result["loo_model_paths"]["60"]).read_text(encoding="utf-8"))
    assert 60 not in fold_60["training_cell_ids"]
    assert len(fold_60["training_cell_ids"]) == 17
    assert saved["candidate_grid_sha256"] == CANDIDATE_GRID_SHA256
    assert saved["parameter_truth_available"] is False
    assert saved["verdict_emitted"] is False

    data_dir = tmp_path / "data"
    results_dir = tmp_path / "results"
    data_dir.mkdir()
    results_dir.mkdir()
    args = cli._parser().parse_args([
        "--cell-id", "9", "--start-rpt", "200", "--end-rpt", "300", "--max-cycles", "100",
        "--seven-d-mode", "cccv_model", "--seven-d-model-dir", str(model_path.parent),
        "--eleven-d-mode", "explicit", "--eleven-d-values", *("0" for _ in range(11)),
        "--data-dir", str(data_dir), "--results-dir", str(results_dir),
        "--output-dir", str(results_dir / "interval"),
    ])
    seven_d, _equation, _data, _results, _output = cli._validate_cli_args(args)
    assert seven_d["seven_d_mode"] == "cccv_model"


def test_select_capacity_anchored_rule_tie_breaking_and_validation():
    import math
    import numpy as np
    from data_processing.mj1_raw_qv import load_config as load_prior_config
    from identification_11d.endpoint_evaluation import select_capacity_anchored
    from identification_11d.endpoint_shared import build_selector_identity

    prior_cfg = load_prior_config(Path("configs/sbi_0p1c_prior.json"))
    base = np.asarray(
        [-13.0, -13.0, -5.0, -5.0, 2.0, 1.5, -3.0, 0.6, 0.55, 0.7, 0.2],
        dtype=np.float64,
    )
    draws = np.stack([base + np.asarray([0.002 * i] + [0.0] * 10) for i in range(5)], axis=0)
    predicted = np.asarray([3.020, 3.097, 3.103, 3.101, 3.099], dtype=np.float64)

    # Tie at |3.101 - 3.100| == |3.099 - 3.100| == 0.001 must pick smallest index (3 < 4).
    selected, idx, report = select_capacity_anchored(
        draws,
        predicted,
        q_query_ah=3.100,
        prior_config=prior_cfg,
    )
    assert idx == 3
    assert np.allclose(selected, draws[3])
    assert report["selection_rule"] == "capacity_anchored_surrogate_residual_argmin"
    assert report["candidate_count"] == 5
    assert report["selected_index"] == 3
    assert report["q_query_within_predicted_range"] is True
    assert report["within_5mah_count"] == 4
    assert math.isclose(report["draw0_predicted_capacity_ah"], 3.020, abs_tol=1e-12)
    assert np.allclose(report["draw0_sampling_coordinates_11d"], draws[0])

    # Out-of-range query sets q_query_within_predicted_range=False and still picks closest boundary draw.
    _, idx_oob, report_oob = select_capacity_anchored(
        draws,
        predicted,
        q_query_ah=3.150,
        prior_config=prior_cfg,
    )
    assert idx_oob == 2
    assert report_oob["q_query_within_predicted_range"] is False
    assert report_oob["within_5mah_count"] == 0

    # Invalid domain draw raises.
    bad_draws = draws.copy()
    bad_draws[0, 7] = 0.99  # eps_s_n outside physical domain
    with pytest.raises(ValueError, match="outside the joint physical domain"):
        select_capacity_anchored(bad_draws, predicted, q_query_ah=3.10, prior_config=prior_cfg)

    identity = build_selector_identity(
        eleven_d_mode="capacity_anchored",
        feature_schema="qeq_local_phys",
        surrogate_sha256="a" * 64,
        surrogate_path="/tmp/fake_surrogate.joblib",
    )
    assert identity["eleven_d_mode"] == "capacity_anchored"
    assert identity["feature_schema"] == "qeq_local_phys"

    # MMSE risk selection: draw 3 has residual 0.001 but high sigma 0.015 (score 2.26e-4),
    # while draws 1 & 2 tie at residual 0.003 and sigma 0.001 (score 1.0e-5) -> must pick idx 1.
    sigmas = np.asarray([0.001, 0.001, 0.001, 0.015, 0.015], dtype=np.float64)
    mmse_sel, mmse_idx, mmse_report = select_capacity_anchored(
        draws,
        predicted,
        q_query_ah=3.100,
        prior_config=prior_cfg,
        predicted_sigma_ah=sigmas,
    )
    assert mmse_idx == 1
    assert np.allclose(mmse_sel, draws[1])
    assert mmse_report["selection_rule"] == "capacity_anchored_mmse_risk_argmin"
    assert math.isclose(mmse_report["selected_predicted_sigma_ah"], 0.001, abs_tol=1e-12)
    assert math.isclose(mmse_report["selected_mmse_score_ah2"], 0.003**2 + 0.001**2, abs_tol=1e-12)
    assert math.isclose(mmse_report["draw0_predicted_sigma_ah"], 0.001, abs_tol=1e-12)

    with pytest.raises(ValueError, match="predicted_sigma_ah must contain one finite nonnegative value"):
        select_capacity_anchored(
            draws,
            predicted,
            q_query_ah=3.100,
            prior_config=prior_cfg,
            predicted_sigma_ah=np.asarray([0.001, -0.001, 0.001, 0.001, 0.001]),
        )

    mmse_identity = build_selector_identity(
        eleven_d_mode="capacity_anchored",
        feature_schema="q25_local_phys_mmse",
        surrogate_sha256="b" * 64,
        surrogate_path="/tmp/fake_q25_mmse.joblib",
    )
    assert mmse_identity["feature_schema"] == "q25_local_phys_mmse"

    # Full-charge consistency risk: draw 1 has huge q_42 = -0.20 Ah, draw 2 has q_42 = -0.001 Ah -> must pick idx 2.
    q42 = np.asarray([-0.15, -0.20, -0.001, -0.001, -0.001], dtype=np.float64)
    v0 = np.asarray([4.11, 4.10, 4.199, 4.199, 4.199], dtype=np.float64)
    r42 = np.asarray([True, True, True, True, True], dtype=bool)
    fc_sel, fc_idx, fc_report = select_capacity_anchored(
        draws,
        predicted,
        q_query_ah=3.100,
        prior_config=prior_cfg,
        predicted_sigma_ah=sigmas,
        q_42_bounded_ah=q42,
        v_at_q0_v=v0,
        root_42_feasible=r42,
    )
    assert fc_idx == 2
    assert np.allclose(fc_sel, draws[2])
    assert fc_report["selection_rule"] == "capacity_anchored_mmse_full_charge_risk_argmin"
    assert math.isclose(fc_report["selected_q_42_bounded_ah"], -0.001, abs_tol=1e-12)
    assert math.isclose(fc_report["selected_v_at_q0_v"], 4.199, abs_tol=1e-12)
    assert fc_report["selected_root_42_feasible"] is True
    assert math.isclose(
        fc_report["selected_mmse_score_ah2"],
        0.003**2 + 0.001**2 + (-0.001) ** 2,
        abs_tol=1e-12,
    )
    assert math.isclose(fc_report["selected_risk_terms_ah2"]["q_42_sq_ah2"], 1e-6, abs_tol=1e-15)

    # Plan B: quantile crossing must be excluded (never rewarded with sigma=0),
    # all-crossed fails closed, and eligible R < 3.5 mAh picks the standardized 11D L2 medoid.
    crossed_draws = np.stack(
        [
            base + np.asarray([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.5, 0.0, 0.0, 0.0, 0.0]),  # outlier corner (crossed)
            base + np.asarray([-2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]), # eligible edge
            base + np.asarray([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),  # eligible center (medoid!)
            base + np.asarray([0.05, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
            base + np.asarray([-0.05, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
        ],
        axis=0,
    )
    pred_pb = np.asarray([3.100, 3.100, 3.101, 3.120, 3.080], dtype=np.float64)
    sig_pb = np.asarray([np.inf, 0.0005, 0.0008, 0.001, 0.001], dtype=np.float64)
    q42_pb = np.asarray([-0.0001, -0.0005, -0.0010, -0.001, -0.001], dtype=np.float64)
    crossed_mask = np.asarray([True, False, False, False, False], dtype=bool)
    pb_sel, pb_idx, pb_report = select_capacity_anchored(
        crossed_draws,
        pred_pb,
        q_query_ah=3.100,
        prior_config=prior_cfg,
        predicted_sigma_ah=sig_pb,
        q_42_bounded_ah=q42_pb,
        v_at_q0_v=v0,
        root_42_feasible=r42,
        quantile_crossed_mask=crossed_mask,
        medoid_risk_gate_ah=0.0035,
    )
    assert pb_idx == 2
    assert np.allclose(pb_sel, crossed_draws[2])
    assert pb_report["selection_rule"] == "capacity_anchored_mmse_full_charge_medoid_3p5mah"
    assert pb_report["quantile_crossed_count"] == 1
    assert pb_report["medoid_eligible_count"] == 2
    assert pb_report["medoid_fallback_used"] is False

    # Empty eligible set falls back to minimum non-crossing R.
    _, fb_idx, fb_report = select_capacity_anchored(
        crossed_draws,
        np.asarray([3.100, 3.104, 3.106, 3.120, 3.080], dtype=np.float64),
        q_query_ah=3.100,
        prior_config=prior_cfg,
        predicted_sigma_ah=sig_pb,
        q_42_bounded_ah=q42_pb,
        quantile_crossed_mask=crossed_mask,
        medoid_risk_gate_ah=0.0035,
    )
    assert fb_idx == 1
    assert fb_report["medoid_fallback_used"] is True
    assert fb_report["selection_rule"] == "capacity_anchored_mmse_full_charge_medoid_fallback_argmin"

    # All-crossed fails closed.
    with pytest.raises(ValueError, match="quantile crossing"):
        select_capacity_anchored(
            crossed_draws,
            pred_pb,
            q_query_ah=3.100,
            prior_config=prior_cfg,
            predicted_sigma_ah=np.full(5, np.inf),
            q_42_bounded_ah=q42_pb,
            quantile_crossed_mask=np.ones(5, dtype=bool),
            medoid_risk_gate_ah=0.0035,
        )


def test_interval_cli_validates_capacity_anchored_and_persists_draw_start_11d(tmp_path, monkeypatch):
    import math
    import numpy as np
    from scripts import joule_mj1_cccv_interval as cli
    import mscc_simulation.cccv_checkpoint as checkpoint_paths
    import mscc_simulation.endpoint_target as runner
    import mscc_simulation.cccv_engine as cccv
    import mscc_simulation.config as config
    import mscc_simulation.rpt_protocol as rpt

    data_dir = tmp_path / "data"
    results_dir = tmp_path / "results"
    data_dir.mkdir()
    results_dir.mkdir()
    surrogate_path = tmp_path / "surr.joblib"
    surrogate_path.write_bytes(b"placeholder")
    base = [
        "--cell-id", "8", "--start-rpt", "400", "--end-rpt", "500", "--max-cycles", "1",
        "--seven-d-mode", "prior_mode",
        "--data-dir", str(data_dir), "--results-dir", str(results_dir),
    ]

    # conditional_sbi + capacity_anchored requires surrogate and seed 0
    missing_surr = cli._parser().parse_args(
        base + [
            "--eleven-d-mode", "conditional_sbi",
            "--eleven-d-selection", "capacity_anchored",
            "--model-dir", str(tmp_path / "model"),
            "--output-dir", str(results_dir / "missing_surr"),
        ]
    )
    with pytest.raises(ValueError, match="capacity_anchored requires --capacity-surrogate"):
        cli._validate_cli_args(missing_surr)

    bad_seed = cli._parser().parse_args(
        base + [
            "--eleven-d-mode", "conditional_sbi",
            "--eleven-d-selection", "capacity_anchored",
            "--eleven-d-seed", "7",
            "--model-dir", str(tmp_path / "model"),
            "--capacity-surrogate", str(surrogate_path),
            "--output-dir", str(results_dir / "bad_seed"),
        ]
    )
    with pytest.raises(ValueError, match="conditional_sbi requires --eleven-d-seed 0"):
        cli._validate_cli_args(bad_seed)

    bad_snapshot = cli._parser().parse_args(
        base + [
            "--eleven-d-mode", "snapshot_0p1c",
            "--eleven-d-selection", "capacity_anchored",
            "--capacity-surrogate", str(surrogate_path),
            "--output-dir", str(results_dir / "bad_snapshot"),
        ]
    )
    with pytest.raises(ValueError, match="snapshot_0p1c requires draw0 with seed 0"):
        cli._validate_cli_args(bad_snapshot)

    valid = cli._parser().parse_args(
        base + [
            "--eleven-d-mode", "conditional_sbi",
            "--eleven-d-selection", "capacity_anchored",
            "--eleven-d-count", "64",
            "--eleven-d-seed", "0",
            "--model-dir", str(tmp_path / "model"),
            "--capacity-surrogate", str(surrogate_path),
            "--m1-only",
            "--output-dir", str(results_dir / "anchored_valid"),
        ]
    )
    cli._validate_cli_args(valid)

    # Verify draw_start_11d is persisted into manifest and report even when M1 stops early.
    report_path = data_dir / "LG_MJ1/observations/cell_8/rpt_400/report.json"
    report_path.parent.mkdir(parents=True)
    report_path.write_text(json.dumps({"endpoint_capacity_ah": 3.0}), encoding="utf-8")
    checkpoint = results_dir / "checkpoint.json"
    checkpoint.write_text(json.dumps({"provenance": {"protocol_code": "DMMHD"}}), encoding="utf-8")
    monkeypatch.setattr(checkpoint_paths, "resolve_cccv_checkpoint_path", lambda **_kwargs: checkpoint)
    monkeypatch.setattr(cccv, "validate_nominal_cccv_checkpoint_provenance", lambda *_args, **_kwargs: {"status": "accepted"})
    monkeypatch.setattr(runner, "load_observation_qv", lambda **_kwargs: np.zeros((100, 2), dtype=np.float32))
    monkeypatch.setattr(runner, "_resolve_rpt_reference", lambda **_kwargs: {"protocol_code": "DMMHD"})
    monkeypatch.setattr(
        config,
        "load_p2d_runtime_config",
        lambda *_args, **_kwargs: (
            {"source_contracts": {"method_contract": "method.json"}, "solver": {
                "rtol": 1e-6, "atol": 1e-6,
                "registered_algebraic_root_tol": 1e-9,
                "registered_algebraic_root_step_tol": 1e-9,
            }}, None, None, tmp_path / "simulation.json",
        ),
    )
    monkeypatch.setattr(rpt, "load_nominal_rpt_method_contract", lambda *_args, **_kwargs: {})
    monkeypatch.setattr(
        cli,
        "replace",
        lambda target, **kwargs: SimpleNamespace(**{**vars(target), **kwargs}),
    )
    fake_draw_meta = {
        "mode": "capacity_anchored",
        "selected_index": 7,
        "selected_predicted_capacity_ah": 3.0005,
        "capacity_anchored_report": {"selected_index": 7, "within_5mah_count": 21},
    }
    captured_mode: dict[str, Any] = {}

    def fake_assembler_builder(**kwargs):
        captured_mode["eleven_d_mode"] = kwargs["eleven_d_mode"]
        captured_mode["eleven_d_draw_count"] = kwargs["eleven_d_draw_count"]
        def _asm(_ckpt, _ctx):
            return SimpleNamespace(reference={"protocol_code": "DMMHD"}, rpt_run_kwargs={})
        return _asm, {"draw_start_11d": fake_draw_meta}

    monkeypatch.setattr(runner, "_build_default_target_assembler", fake_assembler_builder)

    def fake_from_checkpoint(_path, *, target_builder, **_kwargs):
        target = target_builder(None, None)
        target.rpt_run_kwargs["publish_progress"](
            {"m1_gate": {"m1_pass": True, "error_mah": 0.4, "threshold_mah": 5.0}}
        )
        raise RuntimeError("m1_only_stop")

    monkeypatch.setattr(cccv.JouleMj1CCCVEngine, "from_nominal_checkpoint", staticmethod(fake_from_checkpoint))
    out = cli.run(valid)
    assert captured_mode == {"eleven_d_mode": "capacity_anchored", "eleven_d_draw_count": 64}
    assert out["status"] == "m1_only_complete"
    assert out["draw_start_11d"] == fake_draw_meta
    saved_manifest = json.loads((results_dir / "anchored_valid" / "run_manifest.json").read_text(encoding="utf-8"))
    saved_report = json.loads((results_dir / "anchored_valid" / "cccv_interval_report.json").read_text(encoding="utf-8"))
    assert saved_manifest["draw_start_11d"] == fake_draw_meta
    assert saved_report["draw_start_11d"] == fake_draw_meta
    assert saved_manifest["eleven_d_selection"] == "capacity_anchored"
    assert saved_manifest["eleven_d_count"] == 64

    fake_ctx = SimpleNamespace(
        native_solution={
            "Negative SEI thickness [m]": SimpleNamespace(
                entries=np.asarray([[1e-8], [1e-8], [1e-8]], dtype=np.float64)
            )
        }
    )
    assert math.isclose(cli._mean_log10_negative_sei_m(fake_ctx), -8.0, abs_tol=1e-12)


def test_option_h_4d_medoid_and_domain_recheck():
    import math
    import numpy as np
    from data_processing.mj1_raw_qv import load_config as load_prior_config
    from identification_11d.endpoint_evaluation import select_capacity_anchored

    prior_cfg = load_prior_config(Path("configs/sbi_0p1c_prior.json"))
    # All draws share identical median kinetics on dims 0..6, differing on thermo dims 7..10.
    kin = [-13.1, -12.8, -3.6, -3.9, 2.8, 1.8, -3.95]
    draws = np.asarray(
        [
            kin + [0.68, 0.54, 0.72, 0.19],  # eligible edge (high eps_s_n)
            kin + [0.60, 0.54, 0.72, 0.19],  # eligible center (4D medoid!)
            kin + [0.59, 0.54, 0.72, 0.19],  # pool neighbor near center (ineligible)
            kin + [0.61, 0.54, 0.72, 0.19],  # pool neighbor near center (ineligible)
            kin + [0.60, 0.545, 0.715, 0.19],  # pool neighbor near center (ineligible)
        ],
        dtype=np.float64,
    )
    pred = np.asarray([3.100, 3.101, 3.120, 3.080, 3.070], dtype=np.float64)
    sig = np.asarray([0.0005, 0.0006, 0.001, 0.001, 0.001], dtype=np.float64)
    q42 = np.asarray([-0.0002, -0.0005, -0.001, -0.001, -0.001], dtype=np.float64)
    sel, idx, rep = select_capacity_anchored(
        draws,
        pred,
        q_query_ah=3.100,
        prior_config=prior_cfg,
        predicted_sigma_ah=sig,
        q_42_bounded_ah=q42,
        quantile_crossed_mask=np.zeros(5, dtype=bool),
        medoid_risk_gate_ah=0.0025,
        medoid_dims=(7, 8, 9, 10),
    )
    assert idx == 1
    assert np.allclose(sel, draws[1])
    assert rep["selection_rule"] == "capacity_anchored_mmse_full_charge_option_h_4d_medoid_2p5mah"
    assert rep["medoid_dims"] == [7, 8, 9, 10]
    assert rep["medoid_eligible_count"] == 2
    assert rep["medoid_fallback_used"] is False
    assert math.isfinite(rep["selected_medoid_mean_l2_distance"])

    # Tie-break must choose first index (smallest original index).
    tie_draws = np.asarray(
        [
            kin + [0.60, 0.54, 0.72, 0.19],
            kin + [0.60, 0.54, 0.72, 0.19],
        ],
        dtype=np.float64,
    )
    _, tie_idx, _ = select_capacity_anchored(
        tie_draws,
        np.asarray([3.100, 3.100], dtype=np.float64),
        q_query_ah=3.100,
        prior_config=prior_cfg,
        predicted_sigma_ah=np.asarray([0.0005, 0.0005], dtype=np.float64),
        q_42_bounded_ah=np.asarray([-0.0005, -0.0005], dtype=np.float64),
        quantile_crossed_mask=np.zeros(2, dtype=bool),
        medoid_risk_gate_ah=0.0035,
        medoid_dims=(7, 8, 9, 10),
    )
    assert tie_idx == 0


def test_cccv_7db_model_pure_json_gbr_inversion_saturation_and_fit_cli(tmp_path, capsys):
    import math
    import numpy as np
    from sklearn.ensemble import GradientBoostingRegressor
    from identification_7d.cccv_interval_model import (
        ANCHOR_D_SEI_LOG10,
        ANCHOR_GRID_7DB,
        ANCHOR_GRID_7DB_SHA256,
        CCCVInterval7DBModel,
        FEATURE_NAMES,
        MODEL_KIND_7DB,
        STAGE1_GBR_PARAMS,
        dsei_log10_to_u,
        load_cccv_interval_7d_model,
        u_to_dsei_log10,
    )
    from scripts import joule_mj1_cccv_interval as cli

    # Roundtrip normalization between d_sei_log10 and u in [0, 1]
    assert math.isclose(dsei_log10_to_u(ANCHOR_D_SEI_LOG10[0]), 0.0, abs_tol=1e-12)
    assert math.isclose(dsei_log10_to_u(ANCHOR_D_SEI_LOG10[-1]), 1.0, abs_tol=1e-12)
    for d_val in ANCHOR_D_SEI_LOG10:
        assert math.isclose(u_to_dsei_log10(dsei_log10_to_u(d_val)), d_val, abs_tol=1e-12)

    # Synthetic Stage-1 (20 dev cells) and Stage-2 (18 cells x 30 contexts x 4 anchors = 120 runs)
    intervals = (*cli.DEFAULT_P1_6, *cli.DEFAULT_DEV12)
    all_18_cells = sorted({cid for cid, _, _ in intervals})
    assert len(all_18_cells) == 18

    # Build minimal synthetic observations/records.csv + report.json for the 18 cells + 2 extra dev cells
    data_dir = tmp_path / "data"
    obs_dir = data_dir / "LG_MJ1" / "observations"
    obs_dir.mkdir(parents=True)
    split_path = tmp_path / "split.json"
    dev_ids = sorted(set(all_18_cells) | {1, 2})
    split_path.write_text(
        json.dumps({"cell_ids": {"development": dev_ids, "validation": [5, 7], "test": [22, 43, 66]}}),
        encoding="utf-8",
    )
    records_lines = ["cell_id,nominal_checkpoint_cycles,status,report,source_member,quality_notes"]
    for cid in dev_ids:
        hist = "DMHMD" if cid % 2 == 0 else "DDHDM"
        q_cur = 3.20 - 0.0002 * cid
        for rpt in (100, 200, 300, 400, 500):
            rel = f"cell_{cid}/rpt_{rpt}/report.json"
            p = obs_dir / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps({"endpoint_capacity_ah": q_cur}), encoding="utf-8")
            records_lines.append(f"{cid},{rpt},encoded_not_inferred,{rel},{hist}/cell_{cid}.csv,[]")
            q_cur -= 0.045 + 0.005 * (hist[min(rpt // 100, 4)] == "H")
    (obs_dir / "records.csv").write_text("\n".join(records_lines) + "\n", encoding="utf-8")

    # Build synthetic 120-run Stage-2 4-anchor pool with exact known linear-in-u physics (b = -0.050 Ah)
    pool_dir = tmp_path / "pool_120"
    pool_dir.mkdir()
    anchor_us = [dsei_log10_to_u(d) for d in ANCHOR_D_SEI_LOG10]
    for idx, (cid, start, end) in enumerate(intervals):
        proto = ("M", "D", "H")[idx % 3]
        feats = {
            "is_protocol_D": float(proto == "D"),
            "is_protocol_H": float(proto == "H"),
            "start_rpt_cycle": float(start),
            "q_start_norm": 0.88 - 0.0001 * cid,
            "prior_fade_rate": 0.015 + 0.00005 * cid,
            "mean_log10_l_sei_m": -8.0 + 0.001 * (start - 200),
            "accessible_wetted_fraction": 0.97,
        }
        assert tuple(feats) == FEATURE_NAMES
        q_obs_start = 3.10 - 0.0001 * cid
        q_sim_m1 = q_obs_start + 0.0015  # e0 = +1.5 mAh (< 5 mAh)
        q_obs_end = q_obs_start - 0.048
        groups = cli._registered_interval_groups(cid, start, end)
        for a_idx, (anchor_vec, u_val) in enumerate(zip(ANCHOR_GRID_7DB, anchor_us, strict=True)):
            dq_sim = -0.025 - 0.050 * u_val - 0.006 * feats["is_protocol_H"] - 0.003 * feats["is_protocol_D"]
            q_sim_end = q_sim_m1 + dq_sim
            rep = {
                "cell_id": cid,
                "start_rpt_cycle": start,
                "end_rpt_cycle": end,
                "roster_groups": groups,
                "status": "completed",
                "completed_cycles": 100,
                "m1_only": False,
                "m1_gate": {
                    "m1_pass": True,
                    "q_sim_ah": q_sim_m1,
                    "q_obs_ah": q_obs_start,
                    "e0_mAh": (q_sim_m1 - q_obs_start) * 1000.0,
                },
                "start_features": feats,
                "seven_d_log10": list(anchor_vec),
                "terminal_rpt": {
                    "status": "completed",
                    "rpt_cycle": end,
                    "full_rpt_protocol_complete": True,
                    "completed_mode_rates": [0.1, 0.5],
                    "q_obs_end_ah": q_obs_end,
                    "capacity_qv": {"model_capacity_ah": q_sim_end},
                },
            }
            out_p = pool_dir / f"cell_{cid}_rpt_{start}_anc_{a_idx}" / "cccv_interval_report.json"
            out_p.parent.mkdir(parents=True)
            out_p.write_text(json.dumps(rep), encoding="utf-8")

    model_out = tmp_path / "model" / "7D" / "joule_mj1_cccv_interval_model.json"
    report_out = tmp_path / "fit_7db_report.json"
    loo_dir = tmp_path / "loo_7db"
    rc = cli.main([
        "fit-7d",
        "--training-pool", str(pool_dir),
        "--model-out", str(model_out),
        "--report-out", str(report_out),
        "--loo-models-dir", str(loo_dir),
        "--data-dir", str(data_dir),
        "--split", str(split_path),
    ])
    assert rc == 0
    fit_res = json.loads(capsys.readouterr().out)
    assert fit_res["model_family"] == "7db"
    assert fit_res["model_kind"] == MODEL_KIND_7DB
    assert fit_res["stage2_anchor_run_count"] == 120
    assert fit_res["stage2_slope_b_ah"] < 0.0
    assert math.isclose(fit_res["stage2_slope_b_ah"], -0.050, abs_tol=1e-4)
    assert fit_res["stage2_gates_passed"] is True
    assert fit_res["leave_one_cell_out"]["stage2_sim_mae_lt_5mah"] is True
    assert fit_res["leave_one_cell_out"]["all_folds_negative_slope"] is True

    # Verify strict LOO fold excludes held-out cell from BOTH Stage 1 and Stage 2
    fold_60 = load_cccv_interval_7d_model(Path(fit_res["loo_model_paths"]["60"]))
    assert isinstance(fold_60, CCCVInterval7DBModel)
    assert 60 not in fold_60.stage1_training_cell_ids
    assert 60 not in fold_60.stage2_training_cell_ids
    assert len(fold_60.stage2_training_cell_ids) == 17

    # Verify JSON roundtrip + exact sklearn GBR parity + interior & saturation inversion
    loaded = load_cccv_interval_7d_model(model_out)
    assert isinstance(loaded, CCCVInterval7DBModel)
    assert loaded.to_dict()["anchor_grid_sha256"] == ANCHOR_GRID_7DB_SHA256

    # Re-fit sklearn directly to check exact bit-level scalar parity
    from identification_7d.cccv_interval_model import load_development_experimental_fade_dataset
    ds = load_development_experimental_fade_dataset(data_dir, split_path=split_path)
    X_s1 = np.asarray([r["features_5d"] for r in ds["rows"]], dtype=np.float64)
    y_s1 = np.asarray([r["delta_q_obs_ah"] for r in ds["rows"]], dtype=np.float64)
    counts = {}
    for r in ds["rows"]:
        counts[r["cell_id"]] = counts.get(r["cell_id"], 0) + 1
    w_s1 = np.asarray([1.0 / (len(counts) * counts[r["cell_id"]]) for r in ds["rows"]], dtype=np.float64)
    sk_gbr = GradientBoostingRegressor(**STAGE1_GBR_PARAMS).fit(X_s1, y_s1, sample_weight=w_s1)
    for row in ds["rows"][:10]:
        p_json = loaded.predict_stage1_delta_q_obs_ah(row["features_5d"])
        p_sk = float(sk_gbr.predict(np.asarray([row["features_5d"]]))[0])
        assert math.isclose(p_json, p_sk, abs_tol=1e-12)

    q_feat = {
        "is_protocol_D": 0.0, "is_protocol_H": 0.0, "start_rpt_cycle": 200.0,
        "q_start_norm": 0.88, "prior_fade_rate": 0.015,
        "mean_log10_l_sei_m": -8.0, "accessible_wetted_fraction": 0.97,
    }
    pred_mid = loaded.predict(q_feat, m1_e0_ah=0.001)
    assert pred_mid["saturated"] is False
    assert pred_mid["saturation_side"] == "none"
    assert ANCHOR_D_SEI_LOG10[0] <= pred_mid["d_sei_log10"] <= ANCHOR_D_SEI_LOG10[-1]
    assert math.isclose(
        pred_mid["predicted_delta_q_sim_ah"],
        pred_mid["predicted_delta_q_obs_ah"] - 0.001,
        abs_tol=1e-9,
    )
    # Force lower saturation (large negative e0 makes target_delta_q_sim > baseline at u=0)
    pred_lo = loaded.predict(q_feat, m1_e0_ah=-0.20)
    assert pred_lo["saturated"] is True and pred_lo["saturation_side"] == "lower"
    assert math.isclose(pred_lo["d_sei_log10"], ANCHOR_D_SEI_LOG10[0], abs_tol=1e-12)
    # Force upper saturation (large positive e0 makes target_delta_q_sim deeper than u=1)
    pred_hi = loaded.predict(q_feat, m1_e0_ah=0.20)
    assert pred_hi["saturated"] is True and pred_hi["saturation_side"] == "upper"
    assert math.isclose(pred_hi["d_sei_log10"], ANCHOR_D_SEI_LOG10[-1], abs_tol=1e-12)


def test_prepare_post_rpt_state_invokes_post_m1_candidate_resolver_only_on_success(monkeypatch):
    import mscc_simulation.endpoint_initial_state as eis

    called = {"count": 0, "rebind_forward": None}
    base_candidate = SimpleNamespace(seven_d_role="ckpt", parameter_values={})
    resolved_candidate = SimpleNamespace(seven_d_role="resolved_7db", parameter_values={})
    resolved_forward = SimpleNamespace(name="resolved_fwd")

    monkeypatch.setattr(
        eis,
        "build_endpoint_corrected_state",
        lambda *_args, **_kwargs: SimpleNamespace(
            solution="sol0",
            provenance={"rpt_cycle": 200, "source_model_time_s": 0.0, "initialization_semantics": "ok"},
        ),
    )

    def _fake_rebind(boundary, handoff, *, candidate_forward, source_solution):
        called["rebind_forward"] = candidate_forward
        return boundary, handoff, {"rebound": True}

    monkeypatch.setattr(eis, "_rebind_engine_handoff_to_candidate", _fake_rebind)
    monkeypatch.setattr(eis, "_endpoint_qv_diagnostic", lambda *_args, **_kwargs: {"status": "completed", "model_capacity_ah": 3.1})

    def _resolver(rpt):
        called["count"] += 1
        assert rpt["m1_gate"]["m1_pass"] is True
        return {
            "candidate": resolved_candidate,
            "target_candidate_forward_factory": lambda: resolved_forward,
        }

    # Case 1: start RPT fails -> resolver must NOT be called
    monkeypatch.setattr(eis, "run_nominal_rpt", lambda **_kwargs: {"status": "failed", "failure_message": "m1_fail"})
    failed = eis.prepare_post_rpt_state(
        SimpleNamespace(native_context=SimpleNamespace(rpt_cycle=200), observation_qv=None),
        forward=SimpleNamespace(),
        accessible_fraction=0.98,
        reference={},
        rpt_run_kwargs={},
        engine_kwargs={"candidate": base_candidate, "_post_m1_candidate_resolver": _resolver},
    )
    assert failed.status == "rpt_failed"
    assert called["count"] == 0

    # Case 2: start RPT succeeds -> resolver IS called and rebound
    monkeypatch.setattr(
        eis,
        "run_nominal_rpt",
        lambda **_kwargs: {
            "status": "completed",
            "m1_gate": {"m1_pass": True, "q_sim_ah": 3.101, "q_obs_ah": 3.100, "e0_mAh": 1.0},
            "batches": [{"forward": {"step_results": [{"discharge_capacity_ah": [0.0, 3.101]}]}}],
            "completed_model_time_s": 100.0,
            "final_boundary": "b1",
            "final_handoff": "h1",
            "continuation_solution": "sol1",
            "mechanical_lam_increment_mol": 0.0,
            "continuation_state_provenance": {"completed_cycle": 200},
        },
    )
    ok = eis.prepare_post_rpt_state(
        SimpleNamespace(native_context=SimpleNamespace(rpt_cycle=200), observation_qv=None),
        forward=SimpleNamespace(),
        accessible_fraction=0.98,
        reference={},
        rpt_run_kwargs={},
        engine_kwargs={"candidate": base_candidate, "_post_m1_candidate_resolver": _resolver},
    )
    assert ok.status == "completed"
    assert called["count"] == 1
    assert ok.candidate is resolved_candidate
    assert called["rebind_forward"] is resolved_forward
    assert ok.engine_candidate_handoff_rebind == {"rebound": True}


def test_from_nominal_checkpoint_uses_post_m1_resolved_candidate_and_allowed_7d_roles(
    monkeypatch, tmp_path
):
    import identification_7d.fixed_parameters as fp
    import mscc_simulation.cccv_engine as ce
    import mscc_simulation.endpoint_state as es
    import scripts.joule_mj1_cccv_interval as cli

    ckpt_7d = (-17.54, -4.522879, -7.0, -10.0, -17.525828, -8.4, -25.0)
    resolved_7d = (-17.21, -4.522879, -7.0, -10.0, -17.525828, -8.4, -25.0)
    ckpt_candidate = SimpleNamespace(
        seven_d_log10_values=ckpt_7d,
        parameter_values={"Initial SEI thickness [m]": 5e-9},
        seven_d_role="native_checkpoint_preserved",
    )
    resolved_candidate = SimpleNamespace(
        seven_d_log10_values=resolved_7d,
        parameter_values={"Initial SEI thickness [m]": 5e-9},
        seven_d_role="holdout_frozen_prediction_draw",
    )
    ckpt_path = tmp_path / "ckpt.json"
    ckpt_path.write_text(json.dumps({"cell_id": 60, "rpt_cycle": 200}), encoding="utf-8")

    monkeypatch.setattr(ce, "validate_nominal_cccv_checkpoint_provenance", lambda *a, **k: {"status": "accepted"})
    monkeypatch.setattr(ce, "_validate_checkpoint_mechanical_identity", lambda *a, **k: None)
    monkeypatch.setattr(es, "load_endpoint_checkpoint", lambda _p: SimpleNamespace(pending_handoff="h0"))
    monkeypatch.setattr(es.NativeEndpointContext, "from_rpt_checkpoint", classmethod(lambda cls, _c: SimpleNamespace()))

    fake_target = SimpleNamespace(
        request=SimpleNamespace(),
        forward=SimpleNamespace(),
        accessible_fraction=0.98,
        reference={},
        rpt_run_kwargs={},
        engine_kwargs={
            "candidate": ckpt_candidate,
            "solver_factory": lambda: None,
            "var_pts": {"x_n": 10},
            "amount_tolerance_mol": 1e-8,
            "volume_tolerance_m3": 1e-12,
            "ec_partial_molar_volume_m3_mol": 6.66e-5,
        },
        candidate=ckpt_candidate,
    )
    fake_prepared = ce.PostRPTPreparedState(
        status="completed",
        corrected=None,
        rpt={"full_rpt_protocol_complete": True},
        native_state=SimpleNamespace(all_models=[SimpleNamespace()]),
        candidate_engine_state=None,
        boundary=SimpleNamespace(accessible_fraction=0.98),
        pending_handoff=SimpleNamespace(),
        mechanical_lam_increment_mol=0.0,
        zero_anchor_discharge_capacity_ah=3.1,
        baseline_0p1c_discharge_capacity_ah=3.1,
        model_time_s=100.0,
        state_provenance={
            "cell_id": 60,
            "rpt_cycle": 200,
            "completed_cycle": 200,
            "completed_event": "rpt200_two_mode_protocol_complete",
            "full_rpt_protocol_complete": True,
            "next_m_cycle": 201,
            "scope": "conditioned_rpt200_tail",
            "state_kind": "pybamm_solution",
            "protocol_code": "DMMHD",
        },
        qv_diagnostic=None,
        observation_qv=None,
        accepted_handoff=None,
        candidate_projection_delta=None,
        equation_diagnostic=None,
        reservoir_injection=None,
        engine_candidate_handoff_rebind={"status": "completed"},
        candidate=resolved_candidate,
        engine_kwargs={**fake_target.engine_kwargs, "candidate": resolved_candidate},
        engine_diagnostic_kwargs={},
        initialization_semantics="ok",
    )
    monkeypatch.setattr(ce, "prepare_post_rpt_state", lambda *a, **k: fake_prepared)
    monkeypatch.setattr(ce, "AccessibleDomainBoundary", type(fake_prepared.boundary))
    monkeypatch.setattr(ce, "WettedDomainHandoff", type(fake_prepared.pending_handoff))

    engine = ce.JouleMj1CCCVEngine.from_nominal_checkpoint(
        ckpt_path,
        cell_id=60,
        rpt_cycle=200,
        protocol_history="DMMHD",
        target_builder=lambda _ckpt, _ctx: fake_target,
    )
    assert engine.candidate is resolved_candidate
    assert engine.log10_7d_parameters == resolved_7d

    # Ensure every literal seven_d_role string in scripts/joule_mj1_cccv_interval.py is allowed
    import ast
    tree = ast.parse(Path(cli.__file__).read_text(encoding="utf-8"))
    found_roles: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.keyword) and node.arg == "seven_d_role":
            if isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
                found_roles.add(node.value.value)
        if isinstance(node, ast.Dict):
            for k, v in zip(node.keys, node.values):
                if (
                    isinstance(k, ast.Constant) and k.value == "seven_d_role"
                    and isinstance(v, ast.Constant) and isinstance(v.value, str)
                ):
                    found_roles.add(v.value)
    assert found_roles, "expected explicit seven_d_role literals in CLI"
    for role in found_roles:
        assert role in fp._ALLOWED_7D_ROLE, f"disallowed seven_d_role literal in CLI: {role!r}"

    # Ensure every local/top-level import in scripts/joule_mj1_cccv_interval.py resolves cleanly
    import importlib
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            mod = importlib.import_module(node.module)
            for alias in node.names:
                if alias.name != "*":
                    assert hasattr(mod, alias.name), f"missing {alias.name} in {node.module}"
        elif isinstance(node, ast.Import):
            for alias in node.names:
                importlib.import_module(alias.name)
