from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest


def test_cccv_import_uses_cccv_namespace() -> None:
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
            "import sys; from cccv_simulation.cccv_engine import JouleMj1CCCVEngine; "
            "assert JouleMj1CCCVEngine.__module__ == 'cccv_simulation.cccv_engine'; "
            "assert 'mscc_simulation' not in sys.modules",
        ],
        check=True,
        cwd=root,
        env=env,
        capture_output=True,
        text=True,
    )


def test_cccv_checkpoint_resolver_uses_cccv_tree_and_allows_explicit_archive(tmp_path) -> None:
    from cccv_simulation.cccv_checkpoint import resolve_cccv_checkpoint_path

    results = tmp_path / "results"
    mscc_checkpoint = results / "mscc-47013-run/cell_8/rpt_400/endpoint_checkpoint.json"
    mscc_checkpoint.parent.mkdir(parents=True)
    mscc_checkpoint.write_text("{}", encoding="utf-8")
    assert resolve_cccv_checkpoint_path(
        results_dir=results, cell_id=8, rpt_cycle=400, allow_missing=True
    ) is None

    cccv_checkpoint = (
        results / "issue-33-digital-twin/cell_8/rpt_400/endpoint_full_charge/endpoint_checkpoint.json"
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
    from cccv_simulation.dryout_bridge import DryoutBoundary
    from cccv_simulation.wetted_domain import SolidLithiumInventory
    from cccv_simulation.wetted_domain_boundary import AccessibleDomainBoundary
    from cccv_simulation.wetted_domain_forward import WettedDomainHandoff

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
    from cccv_simulation.endpoint_initial_state import PostRPTPreparedState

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
    from cccv_simulation.cccv_engine import JouleMj1CCCVEngine

    return JouleMj1CCCVEngine.from_post_rpt_state(
        _prepared_state(),
        protocol_history="DMMHD",
        forward_factory=forward_factory,
        seven_d_source={"seven_d_source": "test"},
    )


def _nominal_step_results(code="D"):
    from cccv_simulation.cccv_engine import _expected_step_termination
    from cccv_simulation.rpt_protocol import cycle_step_list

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
    from cccv_simulation.cccv_engine import validate_nominal_cccv_checkpoint_provenance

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
    from cccv_simulation.cccv_engine import JouleMj1CCCVEngine
    import cccv_simulation.endpoint_state as endpoint_state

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
    from cccv_simulation.cccv_engine import JouleMj1CCCVEngine
    import cccv_simulation.cccv_engine as cccv
    import cccv_simulation.endpoint_state as endpoint_state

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
    from cccv_simulation.cccv_engine import validate_nominal_cccv_checkpoint_provenance
    from cccv_simulation.rpt_protocol import cycle_step_list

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
    import cccv_simulation.rpt_protocol as rpt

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
    import cccv_simulation.rpt_protocol as rpt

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
    import cccv_simulation.cccv_engine as cccv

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
    import cccv_simulation.cccv_engine as cccv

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
    import cccv_simulation.cccv_engine as cccv
    import cccv_simulation.rpt_protocol as rpt
    from cccv_simulation.cccv_engine import JouleMj1CCCVEngine
    from cccv_simulation.equation_diagnostic import EquationDiagnosticSpec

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
    import cccv_simulation.cccv_engine as cccv
    import cccv_simulation.rpt_protocol as rpt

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
    from cccv_simulation.cccv_engine import validate_nominal_cccv_checkpoint_provenance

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
    import cccv_simulation.rpt_protocol as rpt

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
    from cccv_simulation.cccv_engine import JouleMj1CCCVEngine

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
    from cccv_simulation.cccv_engine import JouleMj1CCCVEngine
    import cccv_simulation.cccv_engine as cccv
    import cccv_simulation.endpoint_state as endpoint_state

    with pytest.raises(ValueError, match="counterfactual_protocol_code"):
        JouleMj1CCCVEngine.from_post_rpt_state(
            _prepared_state(), protocol_history="DMMHD", counterfactual_protocol_code="X"
        )

    path = tmp_path / "endpoint_checkpoint.json"
    path.write_text("{}", encoding="utf-8")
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
    from cccv_simulation.cccv_engine import JouleMj1CCCVEngine
    import cccv_simulation.cccv_engine as cccv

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


def test_continuous_c1_v1_action_keeps_exact_coordinates_and_nominal_equivalents():
    from cccv_simulation.rpt_protocol import (
        ContinuousCCCVAction,
        continuous_action_cycle_step_list,
        cycle_step_list,
    )

    for code, c_rate, voltage_v in (("M", 0.5, 3.8), ("D", 2.0, 3.9), ("H", 2.0, 4.0)):
        action = ContinuousCCCVAction(c_rate, voltage_v, f"{code}_equivalent")
        assert action.nominal_equivalent_code == code
        assert continuous_action_cycle_step_list(action) == cycle_step_list(code)

    candidates = (
        ("A1", 2.0, 3.925), ("A2", 2.0, 3.950), ("A3", 2.0, 3.975),
        ("A4", 1.25, 3.85), ("A5", 1.5, 3.90),
    )
    for action_id, c_rate, voltage_v in candidates:
        action = ContinuousCCCVAction(c_rate, voltage_v, action_id)
        assert action.nominal_equivalent_code is None
        specs = continuous_action_cycle_step_list(action)
        assert specs[0]["c_rate"] == c_rate
        assert specs[0]["until_voltage_v"] == voltage_v
        assert specs[1]["voltage_v"] == voltage_v
        assert action.to_record()["protocol_code"] == "CONTINUOUS"


def test_continuous_action_reaches_existing_dfn_cycle_runner_without_mdh_mapping():
    from cccv_simulation.ageing_forward import JouleMj1SevenDForward
    from cccv_simulation.rpt_protocol import ContinuousCCCVAction, continuous_action_cycle_step_list

    class FakeModel:
        options = {}

    class FakeSolution:
        t = [0.0]
        all_models = [FakeModel()]

    runner = object.__new__(JouleMj1SevenDForward)
    runner.pybamm = SimpleNamespace(Solution=FakeSolution, EmptySolution=type(None))
    runner.model = FakeModel()
    captured = {}
    runner._run = lambda **kwargs: captured.update(kwargs) or kwargs
    action = ContinuousCCCVAction(2.0, 3.925, "A1")
    starting_provenance = {
        "cell_id": 8,
        "completed_cycle": 200,
        "rpt_cycle": 200,
        "completed_event": "rpt200_two_mode_protocol_complete",
        "full_rpt_protocol_complete": True,
        "completed_mode_rates": [0.1, 0.5],
        "next_m_cycle": 201,
        "scope": "counterfactual_simulated",
        "state_kind": "pybamm_solution",
        "protocol_mode": "counterfactual_cccv",
        "is_counterfactual": True,
        "source": "test simulated RPT200",
    }

    runner.run_m_cycle(
        cycle_number=201,
        starting_solution=FakeSolution(),
        starting_state_provenance=starting_provenance,
        cell_id=8,
        protocol_code="CONTINUOUS",
        history_code="DMMHD",
        allow_counterfactual_transition=True,
        continuous_action=action,
    )

    assert captured["protocol_code"] == "CONTINUOUS"
    assert captured["specs"] == continuous_action_cycle_step_list(action)
    assert captured["specs"][0]["c_rate"] == 2.0
    assert captured["specs"][0]["until_voltage_v"] == 3.925
    assert captured["specs"][1]["voltage_v"] == 3.925
    assert captured["completion_provenance"]["protocol_code"] == "CONTINUOUS"
    assert captured["completion_provenance"]["continuous_action"] == action.to_record()


def test_continuous_action_failure_rolls_back_fork_without_touching_nominal_parent():
    from cccv_simulation.rpt_protocol import ContinuousCCCVAction

    calls = []

    class RejectingForward:
        def run_coupled_m_cycle(self, **kwargs):
            calls.append(kwargs)
            return {
                "status": "cycle_boundary_rejected",
                "accepted_for_continuation": False,
                "forward": {"failure_traceback": "continuous action rejected"},
            }

    action = ContinuousCCCVAction(2.0, 3.925, "A1")
    parent = _engine(lambda **_kwargs: RejectingForward())
    parent_before = (
        parent.state,
        parent.state_provenance,
        parent.model_time_s,
        parent.boundary,
        parent._pending_handoff,
        parent.mechanical_lam_increment_mol,
    )
    branch = parent.fork_continuous_actions([action])
    branch_before = branch.state
    result = branch.run_cycle(401, explicit_action=action)

    assert result["status"] == "cycle_boundary_rejected"
    assert result["accepted_for_continuation"] is False
    assert result["protocol_code"] == "CONTINUOUS"
    assert result["nominal_history_matched"] is False
    assert result["continuous_action"]["c1_c_rate"] == 2.0
    assert result["continuous_action"]["v1_cutoff_voltage_v"] == 3.925
    assert calls[0]["protocol_code"] == "CONTINUOUS"
    assert calls[0]["continuous_action"] is action
    assert branch.state is branch_before
    assert branch.last_accepted_cycle == 400
    assert branch._counterfactual_action_history == []
    assert parent.state is parent_before[0]
    assert parent.state_provenance == parent_before[1]
    assert parent.model_time_s == parent_before[2]
    assert parent.boundary is parent_before[3]
    assert parent._pending_handoff is parent_before[4]
    assert parent.mechanical_lam_increment_mol == parent_before[5]


def test_continuous_cycle_can_start_rpt_batch_zero_only_with_explicit_provenance():
    from cccv_simulation.ageing_forward import _rpt_batch_start_provenance
    from cccv_simulation.rpt_protocol import ContinuousCCCVAction

    batch = {"cell_id": 8, "rpt_cycle": 300, "batch_index": 0, "kind": "pulse_point", "mode_c_rate": 0.1}
    provenance = {
        "cell_id": 8, "completed_cycle": 300, "completed_event": "m_cycle_complete",
        "protocol_code": "CONTINUOUS", "state_kind": "pybamm_solution", "source": "test",
        "protocol_mode": "counterfactual_cccv", "is_counterfactual": True,
        "continuous_action": ContinuousCCCVAction(1.5, 3.9, "A5").to_record(),
    }
    assert _rpt_batch_start_provenance(provenance, batch, incoming_protocol_mode="counterfactual_cccv") == provenance
    with pytest.raises(ValueError, match="explicit CCCV"):
        _rpt_batch_start_provenance({**provenance, "continuous_action": None}, batch,
                                    incoming_protocol_mode="counterfactual_cccv")
    with pytest.raises(ValueError, match="nominal RPT batch"):
        _rpt_batch_start_provenance(provenance, batch, incoming_protocol_mode="nominal_cccv")


def test_explicit_continuous_action_cannot_override_fixed_protocol():
    from cccv_simulation.rpt_protocol import ContinuousCCCVAction

    engine = _engine()
    engine.counterfactual_protocol_code = "D"
    with pytest.raises(ValueError, match="conflicts with fixed"):
        engine.run_cycle(401, explicit_action=ContinuousCCCVAction(2.0, 3.95, "A2"))
    assert engine.last_accepted_cycle == 400


def test_full_nominal_rpt_tail_requires_explicit_research_actions():
    from cccv_simulation.cccv_engine import JouleMj1CCCVEngine

    existing = _engine()
    provenance = {**existing.state_provenance, "scope": "full_nominal_rpt",
                  "conditioned_prefix_not_simulated": False, "source_matched": False, "reference_id": "test",
                  "expected_step_count": 144, "completed_step_count": 144,
                  "expected_batch_count": 38, "completed_batch_count": 38}
    keys = ("candidate", "state", "boundary", "mechanical_lam_increment_mol", "model_time_s", "protocol_history",
            "solver_factory", "var_pts", "amount_tolerance_mol", "volume_tolerance_m3", "ec_partial_molar_volume_m3_mol")
    inputs = {key: getattr(existing, key) for key in keys}
    inputs.update(state_provenance=provenance, pending_handoff=existing._pending_handoff)
    with pytest.raises(ValueError, match="conditioned"):
        JouleMj1CCCVEngine(**inputs)
    research = JouleMj1CCCVEngine(**inputs, research_full_nominal_rpt_tail=True)
    assert research.state_provenance["scope"] == "full_nominal_rpt"
    with pytest.raises(ValueError, match="explicit protocol_code"):
        research.run_cycle(401)


def test_terminal_export_gates_and_readonly_telemetry_exception(tmp_path):
    from dataclasses import replace
    from cccv_simulation.cccv_engine import JouleMj1CCCVEngine, _has_non_readonly_equation_overrides
    from cccv_simulation.equation_diagnostic import EquationDiagnosticSpec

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
    from cccv_simulation.cccv_engine import JouleMj1CCCVEngine
    from cccv_simulation.equation_diagnostic import EquationDiagnosticSpec
    import cccv_simulation.cccv_engine as cccv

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
        "cccv_simulation.equation_diagnostic.summarize_stress_lam_cycle",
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
    from cccv_simulation.cccv_engine import _has_non_readonly_equation_overrides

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
    from cccv_simulation.cccv_engine import (
        JouleMj1CCCVEngine,
        _checkpoint_export_diagnostic_allowed,
        _has_non_readonly_equation_overrides,
    )
    from cccv_simulation.composite_anode_mechanics import FROZEN_GR_SIOX_MODE_NAME
    from cccv_simulation.endpoint_continuation import prepare_endpoint_targets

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
    import cccv_simulation.cccv_checkpoint as checkpoint_paths
    import cccv_simulation.cccv_engine as cccv
    import cccv_simulation.config as config
    import cccv_simulation.endpoint_target as endpoint_target
    import cccv_simulation.rpt_protocol as rpt
    from cccv_simulation.equation_diagnostic import SUPPORTED_VOLUME_STRESS_MODES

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


def test_nominal_provenance_rejects_same_code_counterfactual_markers():
    from cccv_simulation.cccv_engine import validate_nominal_cccv_checkpoint_provenance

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


def test_cccv_verify_recomputes_strict_gates_roster_and_test_leakage(tmp_path, capsys):
    from decimal import Decimal
    from identification_7d.cccv_interval_model import MODEL_KIND_7DD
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
            "seven_d_source": {"model_kind": MODEL_KIND_7DD},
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
    import cccv_simulation.cccv_checkpoint as checkpoint_paths
    import cccv_simulation.endpoint_target as runner
    import cccv_simulation.cccv_engine as cccv
    import cccv_simulation.config as config
    import cccv_simulation.rpt_protocol as rpt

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
    import cccv_simulation.endpoint_initial_state as eis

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
    import cccv_simulation.cccv_engine as ce
    import cccv_simulation.endpoint_state as es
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


def test_cccv_7dc_curated23_features_are_causal_and_fail_closed(tmp_path):
    import numpy as np
    from identification_7d.cccv_interval_model import (
        STAGE1_7DC_FEATURE_NAMES,
        extract_cccv_7dc_start_features,
    )

    data_dir = tmp_path / "data"
    observations_dir = data_dir / "LG_MJ1" / "observations"
    retention_dir = data_dir / "LG_MJ1" / "raw" / "retention"
    retention_dir.mkdir(parents=True)
    history = "DMDXX"  # only h[:RPT200//100 + 1] is admissible at this start.
    header = [""] + [str(cell_id) for cell_id in range(1, 82)]
    histories = ["CYC"] + [history if cell_id == 1 else "MMMMM" for cell_id in range(1, 82)]
    lines = [",".join(header), ",".join(histories)]
    for cycle in range(1, 402):
        row = [str(cycle)]
        for cell_id in range(1, 82):
            value = 3.30 - 0.0003 * cycle - 1e-7 * cycle**2
            row.append("FUTURE_SENTINEL" if cell_id == 1 and cycle > 200 else f"{value:.9f}")
        lines.append(",".join(row))
    (retention_dir / "Retention.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")

    for rpt_cycle, capacity in ((100, 3.24), (200, 3.20)):
        rpt_dir = observations_dir / "cell_1" / f"rpt_{rpt_cycle}"
        rpt_dir.mkdir(parents=True)
        q = np.linspace(0.0, capacity, 100, dtype=np.float32)
        v = np.linspace(4.2, 2.6, 100, dtype=np.float32)
        encoded = np.column_stack((q / 3.5, (v - 2.5) / 1.7)).astype(np.float32)
        np.save(rpt_dir / "observation_qv.npy", encoded)
        (rpt_dir / "report.json").write_text(
            json.dumps({
                "cell_id": 1,
                "nominal_checkpoint_cycles": rpt_cycle,
                "status": "encoded_not_inferred",
                "endpoint_capacity_ah": capacity,
            }),
            encoding="utf-8",
        )
    future_rpt_dir = observations_dir / "cell_1" / "rpt_300"
    future_rpt_dir.mkdir(parents=True)
    (future_rpt_dir / "report.json").write_text("not-json", encoding="utf-8")

    features = extract_cccv_7dc_start_features(
        cell_id=1, start_rpt_cycle=200, data_dir=data_dir
    )
    assert tuple(features) == STAGE1_7DC_FEATURE_NAMES
    assert len(features) == 23
    assert all(np.isfinite(value) for value in features.values())
    assert features["is_protocol_D"] == 1.0
    assert features["prev_is_D"] == 0.0 and features["prev_is_H"] == 0.0
    assert features["sev_delta"] == 1.0
    assert features["prior_fade_rate"] == pytest.approx((3.24 - 3.20) / 3.5)
    assert features["r1c_pol_gap_r"] == pytest.approx(
        float(np.float32(3.20 / 3.5) * 3.5)
        - (3.30 - 0.0003 * 200 - 1e-7 * 200**2), abs=1e-7
    )
    with pytest.raises(ValueError, match="RPT100"):
        extract_cccv_7dc_start_features(
            cell_id=1, start_rpt_cycle=100, data_dir=tmp_path / "missing"
        )


def test_cccv_7dc_json_roundtrip_quadratic_inversion_and_legacy_dispatch(tmp_path):
    from identification_7d.cccv_interval_model import (
        CCCVInterval7DCModel,
        CCCVInterval7DModel,
        FEATURE_NAMES,
        STAGE1_7DC_FEATURE_NAMES,
        load_cccv_interval_7d_model,
    )

    selected_params = {
        "criterion": "absolute_error",
        "n_estimators": 200,
        "max_depth": 4,
        "min_samples_leaf": 2,
        "max_features": 1.0,
        "random_state": 0,
        "n_jobs": 1,
    }
    leaf = {
        "children_left": [-1],
        "children_right": [-1],
        "feature": [-2],
        "threshold": [-2.0],
        "value": [-0.01],
    }
    extra_trees = {
        "estimator_kind": "ExtraTreesRegressor",
        "params": selected_params,
        "feature_order": list(STAGE1_7DC_FEATURE_NAMES),
        "trees": [dict(leaf) for _ in range(200)],
    }
    stage1_features = {name: 0.0 for name in STAGE1_7DC_FEATURE_NAMES}
    stage1_features.update({"start_rpt_cycle": 200.0, "prior_fade_rate": 0.01})
    stage2_features = {
        "is_protocol_D": 0.0,
        "is_protocol_H": 0.0,
        "start_rpt_cycle": 200.0,
        "q_start_norm": 0.9,
        "prior_fade_rate": 0.01,
        "mean_log10_l_sei_m": -8.5,
        "accessible_wetted_fraction": 0.85,
    }
    model = CCCVInterval7DCModel(
        stage1_extra_trees=extra_trees,
        stage1_training_cell_ids=(1, 2, 3, 4, 5, 6),
        stage1_training_interval_count=6,
        stage1_skipped_intervals=(),
        stage1_selected_params=selected_params,
        stage1_inner_5fold_scores=({"params": selected_params, "cell_weighted_mae_ah": 0.0},),
        stage2_center=(0.0,) * len(FEATURE_NAMES),
        stage2_scale=(1.0,) * len(FEATURE_NAMES),
        stage2_coefficients_ah=(-0.02, *(0.0 for _ in FEATURE_NAMES), -0.05, 0.0, 0.0, 0.0, 0.004),
        stage2_regularization=0.1,
        stage2_lambda_cv_scores=({"lambda": 0.1, "cell_weighted_sim_mae_ah": 0.0},),
        stage2_training_cell_ids=(1, 2, 3, 4, 5, 6),
        stage2_training_context_count=6,
    )
    assert model.stage1_extra_trees["params"]["n_estimators"] == 200
    assert model.to_dict()["schema_version"] == 3
    assert model.to_dict()["model_kind"] == "joule_mj1_cccv_7dc_curated23_quad_u_v1"

    u_expected = 0.37
    base, slope, quadratic = -0.02, -0.06, 0.004
    recovered = model._invert_strictly_decreasing_quad(
        base + slope * u_expected + quadratic * u_expected**2,
        base=base,
        slope=slope,
        quadratic=quadratic,
    )
    assert recovered[0] == pytest.approx(u_expected, abs=1e-12)
    assert recovered[1] == pytest.approx(u_expected, abs=1e-12)
    assert recovered[2] is False and recovered[3] == "none"

    prediction = model.predict(
        stage1_features,
        stage2_features=stage2_features,
        m1_e0_ah=0.001,
    )
    assert prediction["stage2_derivative_u0_ah"] < 0.0
    assert prediction["stage2_derivative_u1_ah"] < 0.0
    model_path = model.save(tmp_path / "7dc" / "joule_mj1_cccv_interval_model.json")
    loaded = load_cccv_interval_7d_model(model_path)
    assert isinstance(loaded, CCCVInterval7DCModel)
    prediction_loaded = loaded.predict(
        stage1_features,
        stage2_features=stage2_features,
        m1_e0_ah=0.001,
    )
    for key in prediction:
        if isinstance(prediction[key], float):
            assert abs(prediction[key] - prediction_loaded[key]) < 1e-12
        else:
            assert prediction[key] == prediction_loaded[key]

    legacy_v1 = CCCVInterval7DModel(
        center=(0.0,) * 7,
        scale=(1.0,) * 7,
        intercepts_ah=(0.0,) * 23,
        slopes_ah=(0.0,) * 7,
        regularization=1.0,
        lambda_cv_scores=(),
        training_cell_ids=(),
        training_context_count=0,
    )
    legacy_path = legacy_v1.save(tmp_path / "v1" / "joule_mj1_cccv_interval_model.json")
    assert isinstance(load_cccv_interval_7d_model(legacy_path), CCCVInterval7DModel)
    from scripts import joule_mj1_cccv_interval as cli
    fit_args = cli._fit_7d_parser().parse_args([
        "--training-pool", str(tmp_path / "pool"),
        "--report-out", str(tmp_path / "report.json"),
        "--model-family", "7dc",
    ])
    assert fit_args.model_family == "7dc"


def test_cccv_7dd_json_roundtrip_cubic_inversion_and_extended_prior_guard(tmp_path):
    import math

    from identification_7d.cccv_interval_model import (
        CCCVInterval7DDModel,
        FEATURE_NAMES,
        MODEL_KIND_7DD,
        STAGE1_7DC_FEATURE_NAMES,
        EXTENDED_D_SEI_BOUNDS_LOG10,
        REGISTERED_LI2025_D_SEI_UPPER_LOG10,
        extended_dsei_log10_to_u,
        load_cccv_interval_7d_model,
        u_ext_to_dsei_log10,
    )
    from scripts import joule_mj1_cccv_interval as cli

    params = {
        "criterion": "absolute_error",
        "n_estimators": 1,
        "max_depth": 4,
        "min_samples_leaf": 2,
        "max_features": 1.0,
        "random_state": 0,
        "n_jobs": 1,
    }
    stage1_features = {name: 0.0 for name in STAGE1_7DC_FEATURE_NAMES}
    stage1_features.update({"start_rpt_cycle": 200.0, "prior_fade_rate": 0.01})
    stage2_features = {
        "is_protocol_D": 0.0,
        "is_protocol_H": 0.0,
        "start_rpt_cycle": 200.0,
        "q_start_norm": 0.9,
        "prior_fade_rate": 0.01,
        "mean_log10_l_sei_m": -8.5,
        "accessible_wetted_fraction": 0.85,
    }
    assert tuple(stage2_features) == FEATURE_NAMES
    coefficients = [0.0] * 17
    coefficients[0] = -0.02
    coefficients[8] = -0.08
    coefficients[12] = 0.015
    coefficients[16] = -0.004
    u_expected = 0.2
    curve = (
        coefficients[0]
        + coefficients[8] * u_expected
        + coefficients[12] * u_expected**2
        + coefficients[16] * u_expected**3
    )
    prior_fade_ah = stage1_features["prior_fade_rate"] * 3.5
    model = CCCVInterval7DDModel(
        stage1_extra_trees={
            "estimator_kind": "ExtraTreesRegressor",
            "params": params,
            "feature_order": list(STAGE1_7DC_FEATURE_NAMES),
            "trees": [{
                "children_left": [-1],
                "children_right": [-1],
                "feature": [-2],
                "threshold": [-2.0],
                "value": [curve + prior_fade_ah],
            }],
        },
        stage1_training_cell_ids=(1, 2, 3),
        stage1_training_interval_count=9,
        stage1_skipped_intervals=(),
        stage1_selected_params=params,
        stage1_inner_5fold_scores=({"params": params, "cell_weighted_mae_ah": 0.0},),
        stage2_center=(0.0,) * len(FEATURE_NAMES),
        stage2_scale=(1.0,) * len(FEATURE_NAMES),
        stage2_coefficients_ah=tuple(coefficients),
        stage2_regularization=0.1,
        stage2_lambda_cv_scores=({"lambda": 0.1, "cell_weighted_sim_mae_ah": 0.0},),
        stage2_training_cell_ids=(1, 2, 3),
        stage2_training_context_count=6,
    )
    assert model.to_dict()["schema_version"] == 4
    assert model.to_dict()["model_kind"] == MODEL_KIND_7DD
    assert model.to_dict()["extended_d_sei_bounds_log10"] == list(EXTENDED_D_SEI_BOUNDS_LOG10)
    assert model.to_dict()["registered_li2025_d_sei_upper_log10"] == REGISTERED_LI2025_D_SEI_UPPER_LOG10
    assert (
        model.to_dict()["prediction_telemetry"]["outside_registered_li2025_prior"]["expression"]
        == "bool(d_sei_log10 > -17.0)"
    )

    prediction = model.predict(
        stage1_features,
        stage2_features=stage2_features,
        m1_e0_ah=0.0,
    )
    assert abs(prediction["u_ext"] - u_expected) < 1e-12
    assert prediction["outside_registered_li2025_prior"] is False
    assert prediction["parameter_truth_available"] is False
    assert prediction["verdict_emitted"] is False

    # The cubic derivative is negative at both endpoints but positive at its
    # interior vertex, so the analytic guard must reject the curve.
    with pytest.raises(ValueError, match="interior vertex"):
        CCCVInterval7DDModel._invert_strictly_decreasing_cubic(
            -0.1,
            base=-0.02,
            linear=-0.1,
            quadratic=1.0,
            cubic=-1.0,
        )

    # Exercise the opt-in boundary using a valid, strictly decreasing cubic
    # target whose solution lies above the registered -17.0 upper bound.
    target_u = 0.8
    target_delta = (
        coefficients[0]
        + coefficients[8] * target_u
        + coefficients[12] * target_u**2
        + coefficients[16] * target_u**3
    )
    predicted_delta_q_obs = model.predict_stage1_residual_ah(stage1_features) - prior_fade_ah
    out_prediction = model.predict(
        stage1_features,
        stage2_features=stage2_features,
        m1_e0_ah=predicted_delta_q_obs - target_delta,
    )
    assert out_prediction["d_sei_log10"] > REGISTERED_LI2025_D_SEI_UPPER_LOG10
    assert out_prediction["outside_registered_li2025_prior"] is True
    with pytest.raises(ValueError, match="--allow-extended-7d-prior"):
        cli._check_7dd_extended_prior_opt_in(
            out_prediction, allow_extended_7d_prior=False
        )
    assert cli._check_7dd_extended_prior_opt_in(
        out_prediction, allow_extended_7d_prior=True
    ) is True

    path = model.save(tmp_path / "7dd" / "joule_mj1_cccv_interval_model.json")
    loaded = load_cccv_interval_7d_model(path)
    assert isinstance(loaded, CCCVInterval7DDModel)
    loaded_prediction = loaded.predict(
        stage1_features,
        stage2_features=stage2_features,
        m1_e0_ah=0.0,
    )
    assert loaded_prediction == prediction
    for d_value in EXTENDED_D_SEI_BOUNDS_LOG10:
        assert math.isclose(
            u_ext_to_dsei_log10(extended_dsei_log10_to_u(d_value)),
            d_value,
            abs_tol=1e-12,
        )

    assert cli._fit_7d_parser().parse_args([
        "--training-pool", str(tmp_path / "pool"),
        "--report-out", str(tmp_path / "report.json"),
        "--model-family", "7dd",
    ]).model_family == "7dd"
    run_args = cli._parser().parse_args([
        "--cell-id", "8", "--start-rpt", "200", "--end-rpt", "300",
        "--max-cycles", "100", "--output-dir", str(tmp_path / "run"),
    ])
    assert run_args.allow_extended_7d_prior is False
    opted_in_args = cli._parser().parse_args([
        "--cell-id", "8", "--start-rpt", "200", "--end-rpt", "300",
        "--max-cycles", "100", "--output-dir", str(tmp_path / "run_opted_in"),
        "--allow-extended-7d-prior",
    ])
    assert opted_in_args.allow_extended_7d_prior is True


def test_cccv_7dd_pool_reader_accepts_only_180_registered_development_anchors(tmp_path):
    import json
    import shutil

    from identification_7d.cccv_interval_model import (
        ANCHOR_GRID_7DD,
        EXTENDED_ANCHOR_D_SEI_LOG10,
        FEATURE_NAMES,
    )
    from scripts import joule_mj1_cccv_interval as cli

    intervals = (*cli.DEFAULT_P1_6, *cli.DEFAULT_DEV12)
    used_cells = sorted({cell_id for cell_id, _start, _end in intervals})
    development_ids = list(used_cells)
    development_ids.extend(
        cell_id for cell_id in range(1, 100) if cell_id not in set(development_ids)
    )
    development_ids = sorted(development_ids[:57])
    assert set(used_cells).issubset(development_ids)
    split_path = tmp_path / "split.json"
    split_path.write_text(
        json.dumps({"cell_ids": {"development": development_ids, "validation": [90], "test": [91]}}),
        encoding="utf-8",
    )
    pool_dir = tmp_path / "pool_180"
    features = {
        "is_protocol_D": 0.0,
        "is_protocol_H": 0.0,
        "start_rpt_cycle": 200.0,
        "q_start_norm": 0.9,
        "prior_fade_rate": 0.015,
        "mean_log10_l_sei_m": -8.2,
        "accessible_wetted_fraction": 0.95,
    }
    assert tuple(features) == FEATURE_NAMES
    for group, records in (("p1_6", cli.DEFAULT_P1_6), ("dev12", cli.DEFAULT_DEV12)):
        for cell_id, start, end in records:
            q_obs_start, q_sim_m1, q_obs_end = 3.1, 3.101, 3.05
            for anchor_index, anchor_vec in enumerate(ANCHOR_GRID_7DD):
                q_sim_end = q_sim_m1 - 0.02 - 0.04 * anchor_index
                report = {
                    "cell_id": cell_id,
                    "start_rpt_cycle": start,
                    "end_rpt_cycle": end,
                    "roster_groups": [group],
                    "status": "completed",
                    "completed_cycles": 100,
                    "m1_only": False,
                    "m1_gate": {"m1_pass": True, "q_sim_ah": q_sim_m1, "q_obs_ah": q_obs_start},
                    "start_features": {**features, "start_rpt_cycle": float(start)},
                    "seven_d_log10": list(anchor_vec),
                    "terminal_rpt": {
                        "status": "completed",
                        "full_rpt_protocol_complete": True,
                        "completed_mode_rates": [0.1, 0.5],
                        "q_obs_end_ah": q_obs_end,
                        "capacity_qv": {"model_capacity_ah": q_sim_end},
                    },
                }
                directory = pool_dir / f"{group}_cell_{cell_id}_rpt_{start}_anc_{anchor_index}"
                directory.mkdir(parents=True)
                (directory / "cccv_interval_report.json").write_text(
                    json.dumps(report), encoding="utf-8"
                )

    # A malformed validation report would fail if the reader opened it.
    sealed_dir = pool_dir / "val6_cell_90_rpt_200_anc_0"
    sealed_dir.mkdir()
    (sealed_dir / "cccv_interval_report.json").write_text("not-json", encoding="utf-8")

    contexts = cli._fit_7dd_stage2_contexts_from_pool(pool_dir, split_path=split_path)
    assert len(contexts) == 30
    assert len({row["cell_id"] for row in contexts}) == 18
    assert sum(row["roster_groups"] == ["p1_6"] for row in contexts) == 6
    assert sum(row["roster_groups"] == ["dev12"] for row in contexts) == 24
    assert all(len(row["delta_q_sim_ah"]) == len(EXTENDED_ANCHOR_D_SEI_LOG10) for row in contexts)

    # Legacy 7D-B pool aliases must be rejected before their report is opened.
    linked_run = pool_dir / "p1_6_cell_8_rpt_400_anc_0"
    legacy_target = tmp_path / "legacy_7db_run"
    legacy_target.mkdir()
    (legacy_target / "cccv_interval_report.json").write_text("not-json", encoding="utf-8")
    shutil.rmtree(linked_run)
    linked_run.symlink_to(legacy_target, target_is_directory=True)
    with pytest.raises(ValueError, match="must not be a symlink"):
        cli._fit_7dd_stage2_contexts_from_pool(pool_dir, split_path=split_path)


def test_cccv_7dc_extra_trees_serialization_matches_sklearn():
    import numpy as np
    from sklearn.ensemble import ExtraTreesRegressor
    from identification_7d.cccv_interval_model import (
        STAGE1_7DC_FEATURE_NAMES,
        _predict_extra_trees_scalar,
        _serialize_extra_trees,
    )

    rng = np.random.default_rng(12345)
    n_features = len(STAGE1_7DC_FEATURE_NAMES)
    x_train = rng.normal(size=(48, n_features)).astype(np.float64)
    y_train = (
        0.02 * x_train[:, 0]
        - 0.015 * np.maximum(x_train[:, 1], 0.0)
        + 0.005 * x_train[:, 2] * x_train[:, 3]
    )
    params = {
        "criterion": "absolute_error",
        "n_estimators": 25,
        "max_depth": 6,
        "min_samples_leaf": 2,
        "max_features": 0.6,
        "random_state": 0,
        "n_jobs": 1,
    }
    est = ExtraTreesRegressor(**params)
    est.fit(x_train, y_train)
    payload = _serialize_extra_trees(est, params)
    assert any(len(t["feature"]) > 1 for t in payload["trees"])

    x_query = rng.normal(size=(24, n_features)).astype(np.float64)
    # Also include exact split-threshold boundary points from tree 0.
    tree0 = payload["trees"][0]
    for feat_idx, thresh in zip(tree0["feature"], tree0["threshold"]):
        if feat_idx >= 0:
            row = x_query[0].copy()
            row[feat_idx] = thresh
            x_query = np.vstack([x_query, row])
            break
    sklearn_preds = est.predict(x_query)
    json_preds = np.array(
        [_predict_extra_trees_scalar(payload, row) for row in x_query],
        dtype=np.float64,
    )
    assert np.allclose(json_preds, sklearn_preds, rtol=0.0, atol=1e-12)


def test_cccv_7de_causal_k20_and_rpt100_features_do_not_read_future_or_rpt0(tmp_path):
    import json

    import numpy as np

    from identification_7d.cccv_interval_model import (
        STAGE1_7DC_FEATURE_NAMES,
        STAGE1_7DE_ONLINE_FEATURE_NAMES,
        STAGE1_7DE_RPT100_K0_FEATURE_NAMES,
        STAGE1_7DE_RPT100_K20_FEATURE_NAMES,
        extract_cccv_7de_online_k20_features,
        extract_cccv_7de_rpt100_features,
    )

    data_dir = tmp_path / "data"
    observations = data_dir / "LG_MJ1" / "observations"
    retention_dir = data_dir / "LG_MJ1" / "raw" / "retention"
    retention_dir.mkdir(parents=True)
    header = [""] + [str(cell) for cell in range(1, 82)]
    histories = ["CYC"] + ["MDMDM" if cell == 1 else "MMMMM" for cell in range(1, 82)]
    lines = [",".join(header), ",".join(histories)]
    for cycle in range(1, 222):
        row = [str(cycle)]
        for cell in range(1, 82):
            value = "FUTURE_SENTINEL" if cell == 1 and cycle > 220 else f"{3.35 - 0.00025 * cycle - 2e-7 * cycle**2:.10f}"
            row.append(value)
        lines.append(",".join(row))
    (retention_dir / "Retention.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")

    for rpt_cycle, capacity in ((100, 3.24), (200, 3.18)):
        rpt = observations / "cell_1" / f"rpt_{rpt_cycle}"
        rpt.mkdir(parents=True)
        q = np.linspace(0.0, capacity, 100, dtype=np.float32)
        v = np.linspace(4.2, 2.6, 100, dtype=np.float32)
        np.save(rpt / "observation_qv.npy", np.column_stack((q / 3.5, (v - 2.5) / 1.7)).astype(np.float32))
        (rpt / "report.json").write_text(json.dumps({
            "cell_id": 1, "nominal_checkpoint_cycles": rpt_cycle,
            "status": "encoded_not_inferred", "endpoint_capacity_ah": capacity,
        }), encoding="utf-8")

    online = extract_cccv_7de_online_k20_features(
        cell_id=1, start_rpt_cycle=200, data_dir=data_dir, horizon_k=20,
    )
    assert tuple(online) == STAGE1_7DE_ONLINE_FEATURE_NAMES
    assert tuple(name for name in online if name in STAGE1_7DC_FEATURE_NAMES) == STAGE1_7DC_FEATURE_NAMES
    assert len(online) == 35 and np.isfinite(list(online.values())).all()
    assert online["q1c_r_plus_K"] == pytest.approx(3.35 - 0.00025 * 220 - 2e-7 * 220**2)

    rpt100_k0 = extract_cccv_7de_rpt100_features(cell_id=1, data_dir=data_dir, horizon_k=0)
    rpt100_k20 = extract_cccv_7de_rpt100_features(cell_id=1, data_dir=data_dir, horizon_k=20)
    assert tuple(rpt100_k0) == STAGE1_7DE_RPT100_K0_FEATURE_NAMES
    assert tuple(rpt100_k20) == STAGE1_7DE_RPT100_K20_FEATURE_NAMES
    assert len(rpt100_k0) == 23 and len(rpt100_k20) == 35
    assert rpt100_k0["q_start_0p1c"] == pytest.approx(3.24)
    assert not (observations / "cell_1" / "rpt_0").exists()


def _make_test_7de_model(*, predicted_delta_k20_ah=0.0):
    import numpy as np

    from identification_7d.cccv_interval_model import (
        CCCVInterval7DEModel,
        FEATURE_NAMES,
        STAGE1_7DC_FEATURE_NAMES,
        STAGE1_7DE_ONLINE_FEATURE_NAMES,
        STAGE1_7DE_RPT100_K0_FEATURE_NAMES,
        STAGE1_7DE_RPT100_K20_FEATURE_NAMES,
    )

    def leaf_payload(names, value):
        params = {
            "criterion": "absolute_error", "n_estimators": 1, "max_depth": 4,
            "min_samples_leaf": 2, "max_features": 1.0, "random_state": 0, "n_jobs": 1,
        }
        return {
            "estimator_kind": "ExtraTreesRegressor", "params": params,
            "feature_order": list(names), "trees": [{
                "children_left": [-1], "children_right": [-1], "feature": [-2],
                "threshold": [-2.0], "value": [float(value)],
            }],
        }

    ridge = {
        "estimator_kind": "StandardizedRidge", "feature_count": len(STAGE1_7DE_ONLINE_FEATURE_NAMES),
        "center": [0.0] * len(STAGE1_7DE_ONLINE_FEATURE_NAMES),
        "scale": [1.0] * len(STAGE1_7DE_ONLINE_FEATURE_NAMES),
        "coef": [0.0] * len(STAGE1_7DE_ONLINE_FEATURE_NAMES),
        "intercept": float(predicted_delta_k20_ah), "alpha": 1.0,
    }
    coefficients = np.zeros(17, dtype=np.float64)
    coefficients[8] = -0.1
    params = leaf_payload(STAGE1_7DC_FEATURE_NAMES, 0.0)["params"]
    return CCCVInterval7DEModel(
        stage1_k0_extra_trees=leaf_payload(STAGE1_7DC_FEATURE_NAMES, 0.0),
        stage1_k20_ridge=ridge,
        stage1_k20_extra_trees=leaf_payload(STAGE1_7DE_ONLINE_FEATURE_NAMES, 0.0),
        stage1_rpt100_k0_extra_trees=leaf_payload(STAGE1_7DE_RPT100_K0_FEATURE_NAMES, 0.0),
        stage1_rpt100_k20_extra_trees=leaf_payload(STAGE1_7DE_RPT100_K20_FEATURE_NAMES, 0.0),
        stage1_training_cell_ids=(1, 2, 3, 4, 5, 6), stage1_training_interval_count=18,
        stage1_k0_selected_params=params, stage1_k20_selected_params={"ridge": {"alpha": 1.0}},
        stage1_rpt100_training_cell_ids=(1, 2, 3, 4, 5, 6), stage1_rpt100_training_interval_count=6,
        stage1_rpt100_k0_selected_params=params, stage1_rpt100_k20_selected_params=params,
        stage2_center=(0.0,) * len(FEATURE_NAMES), stage2_scale=(1.0,) * len(FEATURE_NAMES),
        stage2_coefficients_ah=tuple(coefficients), stage2_regularization=0.1,
        stage2_lambda_cv_scores=({"lambda": 0.1, "cell_weighted_sim_mae_ah": 0.0},),
        stage2_training_cell_ids=(1, 2, 3, 4, 5, 6), stage2_training_context_count=6,
    )


def test_cccv_7de_json_roundtrip_rpt100_fail_closed_and_b0_ramp(tmp_path):
    import json

    from identification_7d.cccv_interval_model import (
        MODEL_KIND_7DE, STAGE1_7DC_FEATURE_NAMES, STAGE1_7DE_ONLINE_FEATURE_NAMES,
        load_cccv_interval_7d_model, extended_dsei_log10_to_u,
    )
    from scripts.joule_mj1_cccv_interval import _check_7de_extended_prior_opt_in

    model = _make_test_7de_model()
    path = model.save(tmp_path / "7de" / "joule_mj1_cccv_interval_model.json")
    encoded = path.read_text(encoding="utf-8")
    payload = json.loads(encoded)
    assert payload["schema_version"] == 5
    assert payload["model_kind"] == MODEL_KIND_7DE
    assert "pickle" not in encoded.lower()
    loaded = load_cccv_interval_7d_model(path)
    k0_features = {name: 0.0 for name in STAGE1_7DC_FEATURE_NAMES}
    k0_features.update(start_rpt_cycle=200.0, prior_fade_rate=0.0)
    stage2_features = {
        "is_protocol_D": 0.0, "is_protocol_H": 0.0, "start_rpt_cycle": 200.0,
        "q_start_norm": 0.9, "prior_fade_rate": 0.0,
        "mean_log10_l_sei_m": -8.5, "accessible_wetted_fraction": 0.85,
    }
    prediction = loaded.predict(k0_features, stage2_features=stage2_features, m1_e0_ah=0.0)
    assert prediction["model_kind"] == MODEL_KIND_7DE
    assert prediction["d_sei_log10"] == pytest.approx(-17.75, abs=1e-12)
    rpt100_names = loaded.to_dict()["stage1"]["rpt100_k0"]["feature_order"]
    rpt100_features = {name: 0.0 for name in rpt100_names}
    with pytest.raises(ValueError, match="RPT100 Stage-2 is out_of_training_rpt_range"):
        loaded.predict(rpt100_features, stage2_features=stage2_features, m1_e0_ah=0.0)
    stage1_only = loaded.predict_stage1_only(rpt100_features, start_rpt_cycle=100, horizon_k=0)
    assert stage1_only == {
        "status": "stage1_only_out_of_training_rpt_range", "predicted_delta_q_obs_ah": 0.0,
        "start_rpt_cycle": 100, "horizon_k": 0,
    }

    desired_dsei = -17.55
    desired_u = extended_dsei_log10_to_u(desired_dsei)
    target_cubic = -0.1 * desired_u
    q_m1, p0, p20, alpha = 3.0, 3.02, 3.01, 0.7725
    target_delta = (target_cubic - (p0 - q_m1)) * alpha + (p20 - q_m1)
    update_model = _make_test_7de_model(predicted_delta_k20_ah=target_delta)
    online_features = {name: 0.0 for name in STAGE1_7DE_ONLINE_FEATURE_NAMES}
    online_features["start_rpt_cycle"] = 200.0
    result = update_model.predict_online_k20_update(
        stage1_k20_features=online_features, stage2_features=stage2_features,
        m1_e0_ah=0.0, q_m1_ah=q_m1, p0_ah=p0, p20_ah=p20,
        d_sei_k0_log10=-17.0,
    )
    assert result["b0_ah"] == pytest.approx(0.02)
    assert result["dq_sim_0_20_ah"] == pytest.approx(-0.01)
    assert result["target_cubic_rpt_ah"] == pytest.approx(target_cubic)
    assert result["d_sei_k20_log10"] == pytest.approx(desired_dsei, abs=1e-10)
    schedule = result["d_sei_ramp_schedule"]
    assert [cycle for cycle, _ in schedule] == list(range(21, 26))
    assert schedule[-1][1] == pytest.approx(desired_dsei)
    ramp_values = [-17.0, *(value for _, value in schedule)]
    assert all(abs(b - a) <= 0.12 for a, b in zip(ramp_values, ramp_values[1:]))
    assert result["alpha_k20_net"] == alpha
    assert _check_7de_extended_prior_opt_in(result, allow_extended_7d_prior=False) is False

    crossed = dict(result, d_sei_k0_log10=-17.0, d_sei_k20_log10=-16.9,
                   d_sei_ramp_schedule=[[21, -16.9]])
    with pytest.raises(ValueError, match=r"any log10\(D_sei\) > -17.0"):
        _check_7de_extended_prior_opt_in(crossed, allow_extended_7d_prior=False)


def test_cccv_7de_verify_rejects_assimilation_conflation():
    from identification_7d.cccv_interval_model import MODEL_KIND_7DD, MODEL_KIND_7DE
    from scripts.joule_mj1_cccv_interval import _assimilation_report_issues, _verify_parser

    online = {
        "assimilation_mode": "online_causal_cycle_20", "assimilation_cycle_k": 20,
        "start_rpt_cycle": 200, "max_observed_retention_cycle": 220,
        "d_sei_k0_log10": -17.1, "d_sei_k20_log10": -17.4,
        "d_sei_ramp_schedule": [[21, -17.2], [22, -17.3], [23, -17.4]],
        "outside_registered_li2025_prior": False, "allow_extended_7d_prior": False,
        "seven_d_source": {"model_kind": MODEL_KIND_7DE},
    }
    assert _assimilation_report_issues(online, "open_loop")
    assert _assimilation_report_issues(online, "online_causal_cycle_20") == []
    assert _assimilation_report_issues({"seven_d_source": {"model_kind": MODEL_KIND_7DD}}, "open_loop") == []
    assert _assimilation_report_issues({"seven_d_source": {"model_kind": MODEL_KIND_7DE}}, "open_loop")
    assert _verify_parser().parse_args(["--roster", "r.json", "--reports-dir", "reports"]).assimilation_mode == "open_loop"
    assert _verify_parser().parse_args([
        "--roster", "r.json", "--reports-dir", "reports",
        "--assimilation-mode", "online_causal_cycle_20",
    ]).assimilation_mode == "online_causal_cycle_20"


def test_cccv_7de_ridge_extra_trees_json_stack_matches_sklearn():
    import numpy as np
    from sklearn.ensemble import ExtraTreesRegressor
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import GroupKFold

    from identification_7d.cccv_interval_model import (
        DEFAULT_LAMBDAS,
        STAGE1_7DC_EXTRA_TREES_GRID,
        STAGE1_7DE_ONLINE_FEATURE_NAMES,
        _fit_ridge_et_stack_json,
        _predict_extra_trees_json,
        _predict_ridge_json,
    )

    rng = np.random.default_rng(20261207)
    groups = np.repeat(np.arange(1, 11, dtype=np.int64), 2)
    X = rng.normal(size=(len(groups), len(STAGE1_7DE_ONLINE_FEATURE_NAMES)))
    y = 0.012 * X[:, 0] - 0.009 * X[:, 5] + 0.004 * X[:, 17] + rng.normal(0.0, 0.001, len(groups))

    def weights(cell_ids):
        counts = {int(cid): int(np.sum(cell_ids == cid)) for cid in np.unique(cell_ids)}
        return np.asarray([1.0 / (len(counts) * counts[int(cid)]) for cid in cell_ids], dtype=np.float64)

    def folds(cell_ids):
        return list(GroupKFold(n_splits=5).split(np.arange(len(cell_ids)), np.zeros(len(cell_ids)), groups=cell_ids))

    def standardize(x, cell_ids):
        w = weights(cell_ids)
        center = np.sum(x * w[:, None], axis=0)
        variance = np.sum(((x - center) ** 2) * w[:, None], axis=0)
        scale = np.sqrt(variance)
        scale[variance == 0.0] = 1.0
        standardized = (x - center) / scale
        standardized[:, variance == 0.0] = 0.0
        return center, scale, standardized

    def mae(y_true, y_pred, cell_ids):
        by_cell = {}
        for t, p, cid in zip(y_true, y_pred, cell_ids, strict=True):
            by_cell.setdefault(int(cid), []).append(abs(float(p) - float(t)))
        return float(np.mean([np.mean(vals) for vals in by_cell.values()]))

    def fit_ridge(x, target, cell_ids):
        scores = []
        for alpha in (float(v) for v in DEFAULT_LAMBDAS):
            oof = np.full(target.shape, np.nan)
            for tr, va in folds(cell_ids):
                center, scale, xs_tr = standardize(x[tr], cell_ids[tr])
                est = Ridge(alpha=alpha)
                est.fit(xs_tr, target[tr], sample_weight=weights(cell_ids[tr]))
                oof[va] = est.predict((x[va] - center) / scale)
            scores.append({"alpha": alpha, "cell_weighted_mae_ah": mae(target, oof, cell_ids)})
        selected = min(scores, key=lambda row: (row["cell_weighted_mae_ah"], -row["alpha"]))
        center, scale, xs = standardize(x, cell_ids)
        final = Ridge(alpha=selected["alpha"]).fit(xs, target, sample_weight=weights(cell_ids))
        return lambda x_new: final.predict((x_new - center) / scale)

    def fit_extra_trees(x, target, cell_ids):
        scores = []
        for params in STAGE1_7DC_EXTRA_TREES_GRID:
            oof = np.full(target.shape, np.nan)
            for tr, va in folds(cell_ids):
                est = ExtraTreesRegressor(**params).fit(x[tr], target[tr], sample_weight=weights(cell_ids[tr]))
                oof[va] = est.predict(x[va])
            scores.append({"params": dict(params), "cell_weighted_mae_ah": mae(target, oof, cell_ids)})
        selected = min(scores, key=lambda row: row["cell_weighted_mae_ah"])
        final = ExtraTreesRegressor(**{**selected["params"], "n_estimators": 200}).fit(
            x, target, sample_weight=weights(cell_ids)
        )
        return lambda x_new: final.predict(x_new)

    reference_ridge = fit_ridge(X, y, groups)
    oof = np.full(y.shape, np.nan)
    for tr, va in folds(groups):
        oof[va] = fit_ridge(X[tr], y[tr], groups[tr])(X[va])
    reference_tree = fit_extra_trees(X, y - oof, groups)

    payload, _ = _fit_ridge_et_stack_json(X, y, groups, STAGE1_7DE_ONLINE_FEATURE_NAMES)
    expected = reference_ridge(X) + reference_tree(X)
    actual = np.asarray([
        _predict_ridge_json(payload["ridge"], row)
        + _predict_extra_trees_json(payload["residual_extra_trees"], row)
        for row in X
    ])
    assert np.allclose(actual, expected, rtol=0.0, atol=1e-12)


def test_cccv_cycle_parameter_updater_runs_after_probe_and_preserves_native_state():
    from types import MethodType

    from cccv_simulation.cccv_engine import JouleMj1CCCVEngine
    from identification_7d.fixed_parameters import _DRAW_TO_PARAMETER

    def fake_engine():
        engine = object.__new__(JouleMj1CCCVEngine)
        engine._starting_rpt_cycle = 100
        engine._state_provenance = {"completed_cycle": 100, "marker": "native"}
        engine._state = object()
        engine.boundary = object()
        engine._pending_handoff = object()
        engine._model_time_s = 12.0
        engine.mechanical_lam_increment_mol = 0.25
        engine.candidate = object()
        engine.parameter_values = {
            name: float(index + 1)
            for index, name in enumerate(name for names in _DRAW_TO_PARAMETER.values() for name in names)
        }
        engine.parameter_values["Initial SEI thickness [m]"] = 5e-9
        engine.parameter_values["SEI lithium interstitial diffusivity [m2.s-1]"] = 10.0 ** -17.3
        engine.sei_reference_thickness_m = 5e-9
        engine.log10_7d_parameters = (-17.3, -4.5, -7.0, -10.0, -17.5, -8.4, -25.0)
        engine.protocol_history = "MDMDM"
        engine.cell_id = 1
        engine.counterfactual_protocol_code = None
        engine.equation_diagnostic = None
        engine.post_rpt_state = None
        engine._terminal = False
        engine.amount_tolerance_mol = 1e-10
        engine.volume_tolerance_m3 = 1e-10
        engine._trajectory = []
        engine._validate_terminal_export_options = MethodType(lambda self, **kwargs: None, engine)
        engine._aggregate_metrics = MethodType(lambda self, rows: {"fake_metrics": True}, engine)
        engine.observed_parameters = []

        def run_cycle(self, cycle_number):
            self.observed_parameters.append((cycle_number, self.log10_7d_parameters))
            self._state = object()
            self._state_provenance = {"completed_cycle": cycle_number, "marker": "native"}
            self._model_time_s += 1.0
            return {
                "cycle_number": cycle_number, "protocol_code": "M", "status": "completed",
                "accepted_for_continuation": True,
            }

        def probe_capacity(self, *, cycle_index, probe_rate_c=0.1):
            return {
                "cycle_index": cycle_index, "status": "completed", "capacity_ah": 3.0 - cycle_index * 1e-4,
                "main_state_isolated": True, "branch_state_isolated": True,
            }

        engine.run_cycle = MethodType(run_cycle, engine)
        engine.probe_capacity = MethodType(probe_capacity, engine)
        return engine

    engine = fake_engine()
    initial_native = (engine.boundary, engine._pending_handoff, engine.candidate,
                      engine.sei_reference_thickness_m, engine.mechanical_lam_increment_mol)
    eleven_d_before = {name: engine.parameter_values[name]
                       for names in _DRAW_TO_PARAMETER.values() for name in names}
    callback_seen = []

    def updater(live_engine, cycle_index, probe, probes):
        callback_seen.append((cycle_index, probe["cycle_index"], [item["cycle_index"] for item in probes]))
        if cycle_index == 20:
            assert probes[0]["cycle_index"] == 0
            new_pv = dict(live_engine.parameter_values)
            new_pv["SEI lithium interstitial diffusivity [m2.s-1]"] = 10.0 ** -17.4
            live_engine.parameter_values = new_pv
            live_engine.log10_7d_parameters = (-17.4, *live_engine.log10_7d_parameters[1:])
        return {"cycle_index": cycle_index}

    report = engine.run_cycles(
        max_cycles=21, end_rpt_cycle=200, probe_every=5,
        probe_at_start=True, cycle_parameter_updater=updater,
    )
    assert callback_seen[19][0:2] == (20, 20)
    assert callback_seen[19][2][0] == 0 and callback_seen[19][2][-1] == 20
    assert engine.observed_parameters[20][1][0] == pytest.approx(-17.4)
    assert (engine.boundary, engine._pending_handoff, engine.candidate,
            engine.sei_reference_thickness_m, engine.mechanical_lam_increment_mol) == initial_native
    assert all(engine.parameter_values[name] == value for name, value in eleven_d_before.items())
    assert engine.parameter_values["Initial SEI thickness [m]"] == 5e-9
    assert engine.parameter_values["SEI lithium interstitial diffusivity [m2.s-1]"] == pytest.approx(10.0 ** -17.4)
    assert report["status"] == "completed"

    no_hook = fake_engine()
    default_report = no_hook.run_cycles(
        max_cycles=21, end_rpt_cycle=200, probe_every=5, probe_at_start=True,
    )
    assert [probe["cycle_index"] for probe in default_report["capacity_probes"]] == [0, 5, 10, 15, 20, 21]


@pytest.mark.parametrize(("start_rpt", "assimilate_at_cycle"), ((100, None), (100, 20), (400, 20)))
def test_cccv_7de_online_k20_cli_serializes_completed_report_and_manifest(
    tmp_path, monkeypatch, start_rpt, assimilate_at_cycle,
):
    import numpy as np
    from scripts import joule_mj1_cccv_interval as cli
    import cccv_simulation.cccv_checkpoint as checkpoint_paths
    import cccv_simulation.cccv_engine as cccv
    import cccv_simulation.config as config
    import cccv_simulation.endpoint_target as runner
    import cccv_simulation.rpt_protocol as rpt
    import identification_7d.cccv_interval_model as m7d
    import identification_7d.fixed_parameters as fp_mod
    import identification_7d.prior as prior_mod

    data_dir = tmp_path / "data"
    results_dir = tmp_path / "results"
    model_dir = tmp_path / "model_7de"
    data_dir.mkdir()
    results_dir.mkdir()
    model_dir.mkdir()
    (model_dir / m7d.MODEL_FILENAME).write_text(
        json.dumps({"model_kind": m7d.MODEL_KIND_7DE, "schema_version": 6, "rpt100_stage2": {}}),
        encoding="utf-8",
    )

    for rpt_cycle, cap in ((100, 3.191), (200, 3.132), (300, 3.08), (400, 3.04), (500, 3.004)):
        obs_path = data_dir / f"LG_MJ1/observations/cell_8/rpt_{rpt_cycle}/report.json"
        obs_path.parent.mkdir(parents=True)
        obs_path.write_text(json.dumps({"endpoint_capacity_ah": cap}), encoding="utf-8")
    checkpoint = results_dir / "checkpoint.json"
    checkpoint.write_text(json.dumps({"provenance": {
        "protocol_code": "DMMHD", "scope": "conditioned_rpt100_tail",
        "sampling_coordinates_11d": [0.0] * 11,
        "rpt100_capacity_bisection_residual_ah": -0.0005,
    }}), encoding="utf-8")

    class Fake7DEModel(m7d.CCCVInterval7DEModel):
        def __init__(self):
            object.__setattr__(self, "rpt100_stage2_coefficients_ah", (0.0,) * 11)
            object.__setattr__(self, "alpha_k20_net_rpt100", 0.685867)

        def to_dict(self):
            return {
                "model_kind": m7d.MODEL_KIND_7DE, "schema_version": 6,
                "anchor_grid_sha256": "0" * 64,
            }

        def predict(self, *_args, **_kwargs):
            return {
                "model_kind": m7d.MODEL_KIND_7DE,
                "seven_d_log10": [-17.16, -4.522879, -7.0, -10.0, -17.525828, -8.4, -25.0],
                "d_sei_log10": -17.16,
                "outside_registered_li2025_prior": False,
                "parameter_truth_available": False,
                "verdict_emitted": False,
            }

        def predict_online_k20_update(self, **_kwargs):
            return {
                "model_kind": m7d.MODEL_KIND_7DE,
                "d_sei_k0_log10": -17.16,
                "d_sei_k20_log10": -16.88,
                "d_sei_ramp_schedule": [[21, -16.88]],
                "b0_ah": -0.011,
                "dq_sim_0_20_ah": -0.008,
                "predicted_delta_q_obs_k20_ah": -0.04,
                "saturated": False,
                "saturation_side": "none",
                "outside_registered_li2025_prior": True,
                "parameter_truth_available": False,
                "verdict_emitted": False,
            }

        def predict_rpt100_k0(self, **_kwargs):
            return {
                "model_kind": m7d.MODEL_KIND_7DE,
                "seven_d_log10": [-17.16, -4.522879, -7.0, -10.0, -17.525828, -8.4, -25.0],
                "d_sei_log10": -17.16,
                "saturated": False,
                "boundary_saturated": False,
                "parameter_truth_available": False,
                "verdict_emitted": False,
            }

        def predict_rpt100_online_k20_update(self, **_kwargs):
            return {
                "model_kind": m7d.MODEL_KIND_7DE,
                "d_sei_k0_log10": -17.16,
                "d_sei_k20_log10": -17.28,
                "d_sei_ramp_schedule": [[21, -17.28]],
                "b0_ah": -0.011,
                "predicted_delta_q_obs_k20_ah": -0.04,
                "alpha_k20_net_rpt100": 0.685867,
                "saturated": False,
                "boundary_saturated": False,
                "saturation_side": "none",
                "parameter_truth_available": False,
                "verdict_emitted": False,
            }

    monkeypatch.setattr(m7d, "load_cccv_interval_7d_model", lambda *_a, **_k: Fake7DEModel())
    monkeypatch.setattr(m7d, "extract_cccv_7d_start_features", lambda **_k: {"q_start_ah": 3.04})
    monkeypatch.setattr(m7d, "extract_cccv_7dc_start_features", lambda **_k: {"q_start_ah": 3.04})
    monkeypatch.setattr(m7d, "extract_cccv_7de_online_k20_features", lambda **_k: {"q_start_ah": 3.04})
    monkeypatch.setattr(m7d, "extract_cccv_7de_rpt100_features", lambda **_k: {"q_start_0p1c": 3.191})
    monkeypatch.setattr(prior_mod, "apply_li2025_7d_parameters", lambda pv, vec, **_k: dict(pv, d_sei=vec[0]))
    monkeypatch.setattr(
        fp_mod,
        "build_endpoint_fixed_parameter_candidate",
        lambda *_a, seven_d_log10_values=None, **_k: SimpleNamespace(
            parameter_values={"Initial SEI thickness [m]": 5e-9},
            log10_7d_parameters=tuple(seven_d_log10_values or (-17.16, -4.522879, -7.0, -10.0, -17.525828, -8.4, -25.0)),
        ),
    )
    monkeypatch.setattr(checkpoint_paths, "resolve_cccv_checkpoint_path", lambda **_k: checkpoint)
    monkeypatch.setattr(
        cccv, "validate_nominal_cccv_checkpoint_provenance",
        lambda _metadata, **kwargs: (
            {"status": "accepted", "scope": "conditioned_rpt100_tail",
             "rpt100_capacity_bisection_residual_ah": -0.0005}
            if kwargs["rpt_cycle"] == 100 else {"status": "accepted"}
        ),
    )
    monkeypatch.setattr(runner, "load_observation_qv", lambda **_k: np.zeros((100, 2), dtype=np.float32))
    monkeypatch.setattr(runner, "_resolve_rpt_reference", lambda **_k: {"protocol_code": "DMMHD"})
    monkeypatch.setattr(
        config,
        "load_p2d_runtime_config",
        lambda *_a, **_k: (
            {
                "source_contracts": {"method_contract": "method.json"},
                "solver": {
                    "rtol": 1e-6, "atol": 1e-6,
                    "registered_algebraic_root_tol": 1e-9,
                    "registered_algebraic_root_step_tol": 1e-9,
                },
            },
            None,
            {
                "amount_tolerance_mol": 1e-10,
                "volume_tolerance_m3": 1e-10,
            },
            tmp_path / "simulation.json",
        ),
    )
    monkeypatch.setattr(rpt, "load_nominal_rpt_method_contract", lambda *_a, **_k: {})
    monkeypatch.setattr(cli, "replace", lambda target, **kw: SimpleNamespace(**{**vars(target), **kw}))
    def fake_target_assembler(**kwargs):
        vector = kwargs["seven_d_info"].get("seven_d_log10") or (
            -17.3, -4.522879, -7.0, -10.0, -17.525828, -8.4, -25.0
        )
        fake_candidate = SimpleNamespace(
            parameter_values={"Initial SEI thickness [m]": 5e-9},
            log10_7d_parameters=tuple(vector),
            seven_d_log10_values=tuple(vector),
            sampling_coordinates_11d=np.zeros(11, dtype=np.float64),
            sei_reference_thickness_m=5e-9,
        )
        return (
            lambda _ckpt, _ctx: SimpleNamespace(
                reference={"protocol_code": "DMMHD"},
                rpt_run_kwargs={},
                engine_kwargs={"candidate": fake_candidate},
                request=SimpleNamespace(
                    sampling_parameter_names=(), physical_parameters_by_name={},
                    observation_qv=np.asarray([[0.0, 1.0], [3.191 / 3.5, 0.0]], dtype=np.float32),
                ),
            ),
            {"draw_start_11d": kwargs.get("eleven_d_info")},
        )

    monkeypatch.setattr(runner, "_build_default_target_assembler", fake_target_assembler)

    class FakeEngine:
        def __init__(self, post_rpt_res, *, tail=False, start=400):
            candidate = post_rpt_res["candidate"]
            self.log10_7d_parameters = tuple(candidate.log10_7d_parameters)
            self.parameter_values = {"Initial SEI thickness [m]": 5e-9}
            if tail:
                gate = {
                    "m1_pass": True, "q_sim_ah": 3.1905, "q_obs_ah": 3.191,
                    "e0_ah": -0.0005, "e0_mAh": -0.5, "threshold_mAh": 5.0,
                    "m1_source": "rpt100_capacity_bisection_residual_ah",
                    "rpt100_start_mode": "p1_capacity_bisected_tail",
                }
                rpt_counts = (20, 74)
                qstart = 3.1905
            else:
                gate = {"m1_pass": True, "q_sim_ah": 3.0395, "q_obs_ah": 3.0400, "e0_mAh": -0.5, "threshold_mAh": 5.0}
                rpt_counts = (38, 144)
                qstart = 3.0395
            self.post_rpt_state = SimpleNamespace(
                status="completed",
                rpt={
                    "accepted_batch_count": rpt_counts[0],
                    "completed_step_count": rpt_counts[1],
                    "full_rpt_protocol_complete": True,
                    "m1_gate": gate,
                },
                qv_diagnostic=None if tail else {"model_capacity_ah": qstart},
                observation_qv=np.asarray([[0.0, 1.0], [qstart / 3.5, 0.0]], dtype=np.float32),
                zero_anchor_discharge_capacity_ah=qstart,
                candidate_projection_delta={},
                engine_candidate_handoff_rebind={},
                equation_diagnostic=None,
                initialization_semantics=(
                    {"mode": "p1_capacity_bisected_tail"} if tail else None
                ),
            )
            self._start = start

        def run_terminal_rpt(self, **_kwargs):
            return (
                {
                    "status": "completed",
                    "full_rpt_protocol_complete": True,
                    "q_pred_end_ah": 3.005,
                    "q_obs_end_ah": 3.004,
                    "end_error_mah": 1.0,
                },
                None,
            )

        def run_cycles(self, *, cycle_parameter_updater=None, **_kwargs):
            p0 = {"cycle_index": 0, "status": "completed", "capacity_ah": 3.029, "main_state_isolated": True, "branch_state_isolated": True}
            p20 = {"cycle_index": 20, "status": "completed", "capacity_ah": 3.020, "main_state_isolated": True, "branch_state_isolated": True}
            probes = [p0, *[
                {"cycle_index": i, "status": "completed", "capacity_ah": 3.029 - i * 1e-4,
                 "main_state_isolated": True, "branch_state_isolated": True}
                for i in range(1, 101)
            ]]
            if cycle_parameter_updater is not None:
                p20 = probes[20]
                upd = cycle_parameter_updater(self, 20, p20, probes[:21])
                assert upd is not None and upd["parameter_update_applies_at_cycle"] == 21
                self.log10_7d_parameters = (float(upd["log10_d_sei"]), *self.log10_7d_parameters[1:])
            return {
                "status": "completed",
                "completed_cycles": 100,
                "cycle_records": [{"cycle_number": self._start + 1, "status": "completed", "accepted_for_continuation": True}],
                "capacity_probes": probes,
                "continuous_conservation_checks_passed": True,
            }

    def fake_from_checkpoint(_path, *, target_builder, rpt_cycle, **_kwargs):
        fake_ctx = SimpleNamespace(
            native_solution={"Negative SEI thickness [m]": SimpleNamespace(entries=np.asarray([1e-8]))},
            accessible_domain_fraction=0.96,
            seven_d_log10_values=(-17.3, -4.522879, -7.0, -10.0, -17.525828, -8.4, -25.0),
            effective_wetted_fraction=1.0,
            boundary=SimpleNamespace(
                accessible_fraction=0.96,
                local=SimpleNamespace(effective_wetted_fraction=1.0),
            ),
        )
        target = target_builder(None, fake_ctx)
        if rpt_cycle == 100:
            return FakeEngine({"candidate": target.engine_kwargs["candidate"]}, tail=True, start=rpt_cycle)
        post_rpt_res = target.engine_kwargs["_post_m1_candidate_resolver"](
            {"m1_gate": {"m1_pass": True, "q_sim_ah": 3.0395, "q_obs_ah": 3.0400, "e0_mAh": -0.5, "threshold_mAh": 5.0}}
        )
        return FakeEngine(post_rpt_res, start=rpt_cycle)

    monkeypatch.setattr(cccv.JouleMj1CCCVEngine, "from_nominal_checkpoint", staticmethod(fake_from_checkpoint))

    out_dir = results_dir / f"rpt{start_rpt}_k{assimilate_at_cycle or 0}"
    argv = [
        "--cell-id", "8", "--start-rpt", str(start_rpt), "--end-rpt", str(start_rpt + 100), "--max-cycles", "100",
        "--collect-m2-probes", "--full-two-mode-rpt",
        "--seven-d-mode", "cccv_model", "--seven-d-model-dir", str(model_dir),
        "--eleven-d-mode", "explicit", "--eleven-d-values", *("0" for _ in range(11)),
        "--data-dir", str(data_dir), "--results-dir", str(results_dir),
        "--output-dir", str(out_dir),
    ]
    if assimilate_at_cycle is not None:
        argv.extend(["--assimilate-at-cycle", str(assimilate_at_cycle)])
    if start_rpt == 400:
        argv.append("--allow-extended-7d-prior")
    args = cli._parser().parse_args(argv)
    out = cli.run(args)
    assert out["status"] == "completed", out.get("failure_message")
    expected_mode = "online_causal_cycle_20" if assimilate_at_cycle == 20 else "open_loop_k0"
    assert out["assimilation_mode"] == expected_mode
    assert out["assimilation_cycle_k"] == (20 if assimilate_at_cycle == 20 else 0)
    assert out["parameter_truth_available"] is False
    assert out["verdict_emitted"] is False
    assert out["outside_registered_li2025_prior"] is (start_rpt == 400)
    expected_dsei = -16.88 if start_rpt == 400 else (-17.28 if assimilate_at_cycle == 20 else -17.16)
    assert out["final_seven_d_log10"][0] == pytest.approx(expected_dsei)
    assert (out_dir / f"m_cycle_{start_rpt + 1}.json").is_file()
    saved_report = json.loads((out_dir / "cccv_interval_report.json").read_text(encoding="utf-8"))
    saved_manifest = json.loads((out_dir / "run_manifest.json").read_text(encoding="utf-8"))
    assert saved_report["status"] == "completed"
    assert saved_manifest["status"] == "completed"
    verify_mode = "online_causal_cycle_20" if assimilate_at_cycle == 20 else "open_loop"
    other_verify_mode = "open_loop" if verify_mode == "online_causal_cycle_20" else "online_causal_cycle_20"
    assert cli._assimilation_report_issues(saved_report, verify_mode) == []
    assert cli._assimilation_report_issues(saved_report, other_verify_mode)
    if start_rpt == 100:
        assert saved_report["rpt100_start_mode"] == "p1_capacity_bisected_tail"
        assert saved_manifest["rpt100_start_mode"] == "p1_capacity_bisected_tail"


def test_cccv_7de_schema_v6_rpt100_stage2_roundtrip_and_v5_fail_closed(tmp_path):
    from dataclasses import replace

    from identification_7d.cccv_interval_model import (
        RPT100_ANCHOR_D_SEI_LOG10,
        RPT100_STAGE2_FEATURE_NAMES,
        STAGE1_7DE_RPT100_K0_FEATURE_NAMES,
        CCCVInterval7DEModel,
        load_cccv_interval_7d_model,
    )

    model = _make_test_7de_model()
    k0_tree = dict(model.stage1_rpt100_k0_extra_trees)
    k0_tree["trees"] = [dict(model.stage1_rpt100_k0_extra_trees["trees"][0], value=[-0.037])]
    coefficients = (0.0, 0.0, 0.0, 0.0, -0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    model = replace(
        model,
        stage1_rpt100_k0_extra_trees=k0_tree,
        rpt100_stage2_coefficients_ah=coefficients,
        alpha_k20_net_rpt100=0.685867,
        rpt100_stage2_training_cell_ids=(8, 21, 33, 47, 60, 77),
        rpt100_stage2_anchor_pool_sha256="a" * 64,
    )
    model_path = model.save(tmp_path / "v6" / "joule_mj1_cccv_interval_model.json")
    payload = json.loads(model_path.read_text(encoding="utf-8"))
    assert payload["schema_version"] == 6
    assert payload["rpt100_stage2"]["feature_order"] == list(RPT100_STAGE2_FEATURE_NAMES)
    assert payload["rpt100_stage2"]["anchor_d_sei_log10"] == list(RPT100_ANCHOR_D_SEI_LOG10)
    assert payload["rpt100_stage2"]["coefficients_ah"] == list(coefficients)
    assert payload["rpt100_stage2"]["lambda"] == 1e-8
    assert payload["rpt100_stage2"]["alpha_k20_net_rpt100"] == pytest.approx(0.685867)
    assert payload["rpt100_stage2"]["training_cell_ids"] == [8, 21, 33, 47, 60, 77]
    assert payload["rpt100_stage2"]["anchor_pool_sha256"] == "a" * 64
    loaded = load_cccv_interval_7d_model(model_path)
    assert isinstance(loaded, CCCVInterval7DEModel)
    features = {name: 0.0 for name in STAGE1_7DE_RPT100_K0_FEATURE_NAMES}
    prediction = loaded.predict_rpt100_k0(
        rpt100_stage1_features=features,
        protocol_code="M",
        q_rpt100_sim_ah=3.19,
        m1_e0_ah=0.0,
    )
    assert prediction["u"] == pytest.approx(0.37, abs=1e-12)
    assert prediction["d_sei_log10"] == pytest.approx(-17.7875, abs=1e-12)
    assert prediction["boundary_saturated"] is False

    v5 = dict(payload, schema_version=5)
    v5.pop("rpt100_stage2")
    old_model = CCCVInterval7DEModel.from_dict(v5)
    with pytest.raises(ValueError, match="RPT100 Stage-2 is out_of_training_rpt_range"):
        old_model.predict_rpt100_k0(
            rpt100_stage1_features=features,
            protocol_code="M",
            q_rpt100_sim_ah=3.19,
            m1_e0_ah=0.0,
        )
    from scripts import joule_mj1_cccv_interval as cli

    old_model_dir = tmp_path / "old_v5"
    old_model_dir.mkdir()
    (old_model_dir / "joule_mj1_cccv_interval_model.json").write_text(
        json.dumps(v5), encoding="utf-8"
    )
    data_dir, results_dir = tmp_path / "data", tmp_path / "results"
    data_dir.mkdir()
    results_dir.mkdir()
    args = cli._parser().parse_args([
        "--cell-id", "8", "--start-rpt", "100", "--end-rpt", "200", "--max-cycles", "100",
        "--seven-d-mode", "cccv_model", "--seven-d-model-dir", str(old_model_dir),
        "--eleven-d-mode", "explicit", "--eleven-d-values", *("0" for _ in range(11)),
        "--data-dir", str(data_dir), "--results-dir", str(results_dir),
        "--output-dir", str(tmp_path / "v5_run"),
    ])
    with pytest.raises(ValueError, match="schema-v6 or schema-v7 7D-E model"):
        cli._validate_cli_args(args)
    saturated = loaded.predict_rpt100_k0(
        rpt100_stage1_features=features,
        protocol_code="M",
        q_rpt100_sim_ah=3.19,
        m1_e0_ah=-1.0,
    )
    assert saturated["boundary_saturated"] is True
    assert saturated["saturation_side"] == "lower"

    invalid = replace(loaded, rpt100_stage2_coefficients_ah=(0, 0, 0, 0, 0.1, 0, 0, 0, 0, 0, 0))
    with pytest.raises(ValueError, match="strictly decreasing"):
        invalid.predict_rpt100_k0(
            rpt100_stage1_features=features,
            protocol_code="M",
            q_rpt100_sim_ah=3.19,
            m1_e0_ah=0.0,
        )


def test_cccv_7de_rpt100_k20_bridge_and_downward_ramp():
    from dataclasses import replace

    from identification_7d.cccv_interval_model import (
        RPT100_ANCHOR_D_SEI_LOG10,
        STAGE1_7DE_RPT100_K20_FEATURE_NAMES,
    )

    model = _make_test_7de_model()
    alpha = 0.685867
    q_m1, p0, p20 = 3.0, 3.02, 3.01
    u_expected = 0.52
    target_expected = -0.1 * u_expected
    predicted_delta = (p20 - q_m1) + alpha * (target_expected - (p0 - q_m1))
    rpt100_tree = dict(model.stage1_rpt100_k20_extra_trees)
    rpt100_tree["trees"] = [dict(model.stage1_rpt100_k20_extra_trees["trees"][0], value=[predicted_delta])]
    model = replace(
        model,
        stage1_rpt100_k20_extra_trees=rpt100_tree,
        rpt100_stage2_coefficients_ah=(0.0, 0.0, 0.0, 0.0, -0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        alpha_k20_net_rpt100=alpha,
        rpt100_stage2_training_cell_ids=(8, 21, 33, 47, 60, 77),
        rpt100_stage2_anchor_pool_sha256="b" * 64,
    )
    features = {name: 0.0 for name in STAGE1_7DE_RPT100_K20_FEATURE_NAMES}
    update = model.predict_rpt100_online_k20_update(
        rpt100_stage1_k20_features=features,
        protocol_code="M",
        q_rpt100_sim_ah=q_m1,
        m1_e0_ah=0.0,
        q_m1_ah=q_m1,
        p0_ah=p0,
        p20_ah=p20,
        d_sei_k0_log10=-17.0,
    )
    assert update["b0_ah"] == pytest.approx(0.02)
    assert update["target_cubic_rpt_ah"] == pytest.approx(target_expected)
    assert update["alpha_k20_net_rpt100"] == pytest.approx(alpha)
    assert update["d_sei_k20_log10"] == pytest.approx(
        RPT100_ANCHOR_D_SEI_LOG10[0] + u_expected * 1.25, abs=1e-12
    )
    schedule = update["d_sei_ramp_schedule"]
    assert [cycle for cycle, _ in schedule] == list(range(21, 21 + len(schedule)))
    assert len(schedule) >= __import__("math").ceil(
        (-17.0 - update["d_sei_k20_log10"]) / 0.12
    )
    assert schedule[-1][1] == pytest.approx(update["d_sei_k20_log10"])
    assert all(
        abs(right - left) <= 0.12 + 1e-12
        for left, right in zip([-17.0, *(value for _, value in schedule)],
                               [value for _, value in schedule])
    )


def test_cccv_7de_rpt100_5b2_anchor_loo_and_same_parameter_inversion(tmp_path):
    from dataclasses import replace
    import numpy as np

    from identification_7d.cccv_interval_model import (
        RPT100_ANCHOR_D_SEI_LOG10,
        RPT100_STAGE2_FEATURE_NAMES,
        STAGE1_7DE_RPT100_K0_FEATURE_NAMES,
        _fit_rpt100_stage2_coefficients,
        _rpt100_cubic_design_row,
    )
    from scripts.joule_mj1_cccv_interval import _fit_7de_rpt100_stage2_anchor_pool

    expected_cells = [8, 21, 33, 47, 60, 77]
    protocols = {8: "M", 21: "M", 33: "D", 47: "D", 60: "H", 77: "H"}
    tasks = []
    for cell_id in expected_cells:
        q_start = 3.0 + 0.01 * cell_id
        for anchor_index, d_sei in enumerate(RPT100_ANCHOR_D_SEI_LOG10):
            output_dir = tmp_path / f"cell_{cell_id}" / f"anchor_{anchor_index}"
            output_dir.mkdir(parents=True)
            u = (d_sei - RPT100_ANCHOR_D_SEI_LOG10[0]) / 1.25
            summary = {
                "status": "completed", "cell_id": cell_id,
                "start_rpt_cycle": 100, "end_rpt_cycle": 200,
                "anchor_index": anchor_index, "d_sei_log10": d_sei,
                "dev_cells_only": True, "validation_cells_read": 0, "test_cells_read": 0,
                "continuous_conservation_checks_passed": True, "m2": {"pass": True},
                "protocol_code": protocols[cell_id], "q_rpt100_sim_ah": q_start,
                "delta_q_sim_ah": -0.1 * u, "alpha_20_net": 0.6859,
            }
            (output_dir / "rpt100_anchor_summary.json").write_text(json.dumps(summary), encoding="utf-8")
            tasks.append({
                "cell_id": cell_id, "anchor_index": anchor_index,
                "start_rpt": 100, "end_rpt": 200, "d_sei_log10": d_sei,
                "output_dir": str(output_dir),
            })
    manifest = tmp_path / "rpt100_anchor_pool_manifest.json"
    manifest.write_text(json.dumps({
        "purpose": "Wave 5 Scheme 5B pure-dev 6x4 RPT100->200 Stage-2 domain-anchor calibration pool (registered Li2025 prior [-18.25, -17.00])",
        "anchor_d_sei_log10": list(RPT100_ANCHOR_D_SEI_LOG10),
        "development_cells": expected_cells, "dev_cells_only": True,
        "validation_cells_read": 0, "test_cells_read": 0, "tasks": tasks,
    }), encoding="utf-8")

    rows, pool_sha256, cells = _fit_7de_rpt100_stage2_anchor_pool(
        manifest,
        split_path=Path(__file__).resolve().parents[1] / "configs/internal/sbi_0p1c_real_split.json",
    )
    assert len(rows) == 24
    assert cells == expected_cells
    assert len(pool_sha256) == 64
    errors = []
    for heldout in cells:
        coefficients_loo, _alpha_loo, train_cells = _fit_rpt100_stage2_coefficients(
            [row for row in rows if int(row["cell_id"]) != heldout]
        )
        assert heldout not in train_cells
        for row in rows:
            if int(row["cell_id"]) != heldout:
                continue
            u = (float(row["d_sei_log10"]) - RPT100_ANCHOR_D_SEI_LOG10[0]) / 1.25
            design = _rpt100_cubic_design_row(u, str(row["protocol_code"]), float(row["q_rpt100_sim_ah"]))
            errors.append(abs(float(np.dot(coefficients_loo, design)) - float(row["delta_q_sim_ah"])) * 1000)
    assert len(errors) == 24
    assert float(np.mean(errors)) < 0.05

    coefficients, alpha, training_cells = _fit_rpt100_stage2_coefficients(rows)
    chosen = next(row for row in rows if int(row["cell_id"]) == 8 and float(row["d_sei_log10"]) == -17.85)
    u_chosen = (float(chosen["d_sei_log10"]) - RPT100_ANCHOR_D_SEI_LOG10[0]) / 1.25
    target = float(np.dot(coefficients, _rpt100_cubic_design_row(
        u_chosen, str(chosen["protocol_code"]), float(chosen["q_rpt100_sim_ah"])
    )))
    model = _make_test_7de_model()
    k0_tree = dict(model.stage1_rpt100_k0_extra_trees)
    k0_tree["trees"] = [dict(model.stage1_rpt100_k0_extra_trees["trees"][0], value=[target])]
    model = replace(
        model,
        stage1_rpt100_k0_extra_trees=k0_tree,
        rpt100_stage2_coefficients_ah=coefficients,
        alpha_k20_net_rpt100=alpha,
        rpt100_stage2_training_cell_ids=training_cells,
        rpt100_stage2_anchor_pool_sha256=pool_sha256,
    )
    prediction = model.predict_rpt100_k0(
        rpt100_stage1_features={name: 0.0 for name in STAGE1_7DE_RPT100_K0_FEATURE_NAMES},
        protocol_code=str(chosen["protocol_code"]),
        q_rpt100_sim_ah=float(chosen["q_rpt100_sim_ah"]),
        m1_e0_ah=0.0,
    )
    assert prediction["d_sei_log10"] == pytest.approx(-17.85, abs=1e-9)
    assert model.to_dict()["rpt100_stage2"]["feature_order"] == list(RPT100_STAGE2_FEATURE_NAMES)


def _valid_conditioned_rpt100_tail_checkpoint():
    from cccv_simulation.cccv_engine import _frozen_composite_mechanics_identity

    history = "DMMHD"
    return {
        "cell_id": 8,
        "rpt_cycle": 100,
        "batch": {
            "cell_id": 8, "rpt_cycle": 100, "history_code": history,
            "batch_index": 19, "mode_c_rate": 0.5, "kind": "full_discharge",
            "conditioned_prefix_not_simulated": True,
        },
        "provenance": {
            "cell_id": 8, "rpt_cycle": 100, "completed_cycle": 100,
            "completed_event": "rpt100_two_mode_protocol_complete",
            "full_rpt_protocol_complete": True,
            "completed_mode_rates": [0.1, 0.5], "next_m_cycle": 101,
            "state_kind": "pybamm_solution", "protocol_code": history,
            "expected_step_count": 74, "completed_step_count": 74,
            "expected_batch_count": 20, "completed_batch_count": 20,
            "conditioned_prefix_not_simulated": True,
            "scope": "conditioned_rpt100_tail",
            "source": "joule_mj1_rpt.run_nominal_rpt",
            "mechanical_model_identity": _frozen_composite_mechanics_identity(),
            "sampling_coordinates_11d": [0.0] * 11,
            "rpt100_capacity_bisection_residual_ah": 0.001,
        },
        "seven_d_log10_values": [-17.54, -4.522879, -7.0, -10.0, -17.525828, -8.4, -25.0],
        "mechanical_lam_increment_mol": 1e-8,
        "model_time_s": 1000.0,
        "sei_reference_thickness_m": 5e-9,
    }


def test_conditioned_rpt100_tail_provenance_validation_and_rejections():
    from cccv_simulation.cccv_engine import validate_nominal_cccv_checkpoint_provenance

    checkpoint = _valid_conditioned_rpt100_tail_checkpoint()
    accepted = validate_nominal_cccv_checkpoint_provenance(
        checkpoint, cell_id=8, rpt_cycle=100, protocol_history="DMMHD",
    )
    assert accepted["status"] == "accepted"
    assert accepted["scope"] == "conditioned_rpt100_tail"
    assert accepted["completed_step_count"] == 74
    assert accepted["completed_batch_count"] == 20

    bad_steps = json.loads(json.dumps(checkpoint))
    bad_steps["provenance"]["completed_step_count"] = 73
    with pytest.raises(ValueError, match="completed two-mode contract"):
        validate_nominal_cccv_checkpoint_provenance(
            bad_steps, cell_id=8, rpt_cycle=100, protocol_history="DMMHD",
        )
    bad_protocol = json.loads(json.dumps(checkpoint))
    bad_protocol["provenance"]["protocol_code"] = "MMMMM"
    bad_protocol["batch"]["history_code"] = "MMMMM"
    with pytest.raises(ValueError, match="cell/protocol identity"):
        validate_nominal_cccv_checkpoint_provenance(
            bad_protocol, cell_id=8, rpt_cycle=100, protocol_history="DMMHD",
        )
    bad_mechanics = json.loads(json.dumps(checkpoint))
    bad_mechanics["provenance"]["mechanical_model_identity"]["lam_mode"] = "wrong"
    with pytest.raises(ValueError, match="unsupported composite mechanics identity"):
        validate_nominal_cccv_checkpoint_provenance(
            bad_mechanics, cell_id=8, rpt_cycle=100, protocol_history="DMMHD",
        )


def test_from_nominal_checkpoint_directly_continues_conditioned_rpt100_tail(tmp_path, monkeypatch):
    from cccv_simulation.cccv_engine import JouleMj1CCCVEngine
    import cccv_simulation.endpoint_state as endpoint_state
    import cccv_simulation.endpoint_initial_state as endpoint_initial

    metadata = _valid_conditioned_rpt100_tail_checkpoint()
    checkpoint_path = tmp_path / "endpoint_checkpoint.json"
    checkpoint_path.write_text(json.dumps(metadata), encoding="utf-8")
    boundary, handoff = _boundary_pair()
    native_solution = object()
    fake_checkpoint = SimpleNamespace(
        native_solution=native_solution,
        boundary=boundary,
        pending_handoff=handoff,
        mechanical_lam_increment_mol=2.5e-8,
        model_time_s=9876.5,
        seven_d_log10_values=tuple(metadata["seven_d_log10_values"]),
        sei_reference_thickness_m=5e-9,
        provenance=metadata["provenance"],
    )
    context = SimpleNamespace(
        native_solution=native_solution,
        boundary=boundary,
        seven_d_log10_values=tuple(metadata["seven_d_log10_values"]),
        sei_reference_thickness_m=5e-9,
    )
    monkeypatch.setattr(endpoint_state, "load_endpoint_checkpoint", lambda _path: fake_checkpoint)
    monkeypatch.setattr(
        endpoint_state.NativeEndpointContext,
        "from_rpt_checkpoint",
        classmethod(lambda _cls, _checkpoint: context),
    )
    monkeypatch.setattr(endpoint_initial, "prepare_post_rpt_state", lambda *_a, **_k: pytest.fail("must not replay RPT"))
    monkeypatch.setattr(
        "cccv_simulation.cccv_engine._validate_checkpoint_mechanical_identity",
        lambda *_a, **_k: None,
    )
    candidate = SimpleNamespace(
        parameter_values={"Initial SEI thickness [m]": 5e-9},
        seven_d_log10_values=(-17.8, -4.522879, -7.0, -10.0, -17.525828, -8.4, -25.0),
        seven_d_role="holdout_frozen_prediction_draw",
    )
    target = SimpleNamespace(
        request=SimpleNamespace(observation_qv=None),
        forward=object(),
        accessible_fraction=1.0,
        reference={"protocol_code": "DMMHD"},
        rpt_run_kwargs={"m1_reference_capacity_ah": 3.191},
        engine_kwargs={
            "candidate": candidate,
            "solver_factory": lambda: object(),
            "var_pts": {"x_n": 5},
            "amount_tolerance_mol": 1e-10,
            "volume_tolerance_m3": 1e-10,
            "ec_partial_molar_volume_m3_mol": 6.667e-5,
        },
        candidate=candidate,
    )
    engine = JouleMj1CCCVEngine.from_nominal_checkpoint(
        checkpoint_path,
        cell_id=8,
        rpt_cycle=100,
        protocol_history="DMMHD",
        target_builder=lambda _checkpoint, _context: target,
    )
    assert engine.state is native_solution
    assert engine.boundary is boundary
    assert engine._pending_handoff is handoff
    assert engine.mechanical_lam_increment_mol == pytest.approx(2.5e-8)
    assert engine.model_time_s == pytest.approx(9876.5)
    assert engine.sei_reference_thickness_m == pytest.approx(5e-9)
    assert engine.post_rpt_state.rpt["accepted_batch_count"] == 20
    assert engine.post_rpt_state.rpt["completed_step_count"] == 74
    assert engine.post_rpt_state.rpt["m1_gate"]["e0_mAh"] == pytest.approx(1.0)
    assert engine.post_rpt_state.rpt["m1_gate"]["rpt100_capacity_bisection_residual_ah"] == pytest.approx(0.001)
    assert engine.post_rpt_state.rpt["m1_gate"]["m1_pass"] is True
    assert engine.post_rpt_state.initialization_semantics["mode"] == "p1_capacity_bisected_tail"

    failed_metadata = _valid_conditioned_rpt100_tail_checkpoint()
    failed_metadata["provenance"]["rpt100_capacity_bisection_residual_ah"] = 0.005
    failed_path = tmp_path / "endpoint_checkpoint_at_m1_limit.json"
    failed_path.write_text(json.dumps(failed_metadata), encoding="utf-8")
    fake_checkpoint.provenance = failed_metadata["provenance"]
    failed_engine = JouleMj1CCCVEngine.from_nominal_checkpoint(
        failed_path,
        cell_id=8,
        rpt_cycle=100,
        protocol_history="DMMHD",
        target_builder=lambda _checkpoint, _context: target,
    )
    assert failed_engine.post_rpt_state.rpt["m1_gate"]["m1_pass"] is False


def _make_test_7de_v7_model(*, predicted_delta_k50_ah=0.0):
    from dataclasses import replace

    from identification_7d.cccv_interval_model import STAGE1_7DE_ONLINE_K50_FEATURE_NAMES

    base = _make_test_7de_model()
    params = {
        "criterion": "absolute_error", "n_estimators": 1, "max_depth": 4,
        "min_samples_leaf": 2, "max_features": 1.0, "random_state": 0, "n_jobs": 1,
    }
    ridge50 = {
        "estimator_kind": "StandardizedRidge",
        "feature_count": len(STAGE1_7DE_ONLINE_K50_FEATURE_NAMES),
        "center": [0.0] * len(STAGE1_7DE_ONLINE_K50_FEATURE_NAMES),
        "scale": [1.0] * len(STAGE1_7DE_ONLINE_K50_FEATURE_NAMES),
        "coef": [0.0] * len(STAGE1_7DE_ONLINE_K50_FEATURE_NAMES),
        "intercept": float(predicted_delta_k50_ah), "alpha": 1.0,
    }
    et50 = {
        "estimator_kind": "ExtraTreesRegressor", "params": params,
        "feature_order": list(STAGE1_7DE_ONLINE_K50_FEATURE_NAMES),
        "trees": [{
            "children_left": [-1], "children_right": [-1], "feature": [-2],
            "threshold": [-2.0], "value": [0.0],
        }],
    }
    return replace(
        base,
        stage1_k50_ridge=ridge50,
        stage1_k50_extra_trees=et50,
        stage1_k50_selected_params={"ridge": {"alpha": 1.0}, "residual_extra_trees": params},
    )


def test_cccv_7de_parabolic_sei_math_is_first_principles_and_roundtrips():
    import math

    from identification_7d.cccv_interval_model import (
        PARABOLIC_SEI_Q0_AH_7DE,
        parabolic_sei_forward_remaining_fade_ah,
        parabolic_sei_required_static_fade_ah,
    )

    q0 = PARABOLIC_SEI_Q0_AH_7DE
    assert q0 == pytest.approx(0.100)

    dq_0_k = 28.678900893309045 / 1000.0
    dq_stat = 34.84012339785936 / 1000.0
    fraction = (100.0 - 50.0) / 100.0
    expected_remaining = (
        math.sqrt(max((q0 + dq_0_k) ** 2 + fraction * ((q0 + dq_stat) ** 2 - q0 ** 2), 0.0))
        - (q0 + dq_0_k)
    )
    assert parabolic_sei_forward_remaining_fade_ah(
        dq_0_k_mag_ah=dq_0_k, static_total_fade_mag_ah=dq_stat, horizon_k=50
    ) == pytest.approx(expected_remaining, abs=1e-15)

    # When the target is already reached, no static fade is required.
    assert parabolic_sei_required_static_fade_ah(
        dq_0_k_mag_ah=dq_0_k, target_total_fade_mag_ah=dq_0_k, horizon_k=50
    ) == 0.0

    # Inversion then forward recovers the requested total fade.
    target = dq_stat
    req_static = parabolic_sei_required_static_fade_ah(
        dq_0_k_mag_ah=dq_0_k, target_total_fade_mag_ah=target, horizon_k=50
    )
    remaining = parabolic_sei_forward_remaining_fade_ah(
        dq_0_k_mag_ah=dq_0_k, static_total_fade_mag_ah=req_static, horizon_k=50
    )
    assert dq_0_k + remaining == pytest.approx(target, abs=1e-9)

    with pytest.raises(ValueError):
        parabolic_sei_required_static_fade_ah(
            dq_0_k_mag_ah=0.0, target_total_fade_mag_ah=0.01, horizon_k=0
        )
    with pytest.raises(ValueError):
        parabolic_sei_required_static_fade_ah(
            dq_0_k_mag_ah=-0.1, target_total_fade_mag_ah=0.01, horizon_k=20
        )


def test_cccv_7de_schema_v7_roundtrip_and_v5_v6_fail_closed(tmp_path):
    from identification_7d.cccv_interval_model import (
        MODEL_KIND_7DE,
        STAGE1_7DE_ONLINE_K50_FEATURE_NAMES,
        CCCVInterval7DEModel,
        load_cccv_interval_7d_model,
    )

    model = _make_test_7de_v7_model(predicted_delta_k50_ah=-0.02)
    path = model.save(tmp_path / "v7" / "joule_mj1_cccv_interval_model.json")
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["schema_version"] == 7
    assert payload["model_kind"] == MODEL_KIND_7DE
    assert payload["parabolic_sei_q0_ah"] == pytest.approx(0.100)
    assert payload["stage1"]["k50"]["feature_order"] == list(STAGE1_7DE_ONLINE_K50_FEATURE_NAMES)
    # v5/v6 sections remain byte-for-byte present alongside the new k50 stage.
    assert set(payload["stage1"]) == {"k0", "k20", "rpt100_k0", "rpt100_k20", "k50"}

    loaded = load_cccv_interval_7d_model(path)
    assert isinstance(loaded, CCCVInterval7DEModel)
    assert loaded.stage1_k50_ridge is not None
    k50_features = {name: 0.0 for name in STAGE1_7DE_ONLINE_K50_FEATURE_NAMES}
    pred50 = loaded.predict_stage1_delta_q_obs_ah(k50_features, horizon_k=50)
    assert pred50 == pytest.approx(-0.02)

    # v5 model (no K50) fails closed on horizon_k=50.
    v5_model = _make_test_7de_model()
    v5_path = v5_model.save(tmp_path / "v5" / "joule_mj1_cccv_interval_model.json")
    v5_payload = json.loads(v5_path.read_text(encoding="utf-8"))
    assert v5_payload["schema_version"] == 5
    v5_loaded = CCCVInterval7DEModel.from_dict(v5_payload)
    with pytest.raises(ValueError, match="K=50"):
        v5_loaded.predict_stage1_delta_q_obs_ah(k50_features, horizon_k=50)

    # v5/v6 payloads must not declare a schema-v7 k50 stage.
    import copy

    v5_with_k50 = copy.deepcopy(payload)
    v5_with_k50["schema_version"] = 5
    with pytest.raises(ValueError, match="must not declare"):
        CCCVInterval7DEModel.from_dict(v5_with_k50)

    v6_with_k50 = copy.deepcopy(payload)
    v6_with_k50["schema_version"] = 6
    with pytest.raises(ValueError):
        CCCVInterval7DEModel.from_dict(v6_with_k50)


def test_cccv_7de_update_at_checkpoint_parabolic_and_ramp(tmp_path):
    from identification_7d.cccv_interval_model import (
        STAGE1_7DE_ONLINE_K50_FEATURE_NAMES,
        parabolic_sei_required_static_fade_ah,
        u_ext_to_dsei_log10,
    )

    predicted_delta = -0.0405
    model = _make_test_7de_v7_model(predicted_delta_k50_ah=predicted_delta)
    k50_features = {name: 0.0 for name in STAGE1_7DE_ONLINE_K50_FEATURE_NAMES}
    stage2_features = {
        "is_protocol_D": 0.0, "is_protocol_H": 0.0, "start_rpt_cycle": 200.0,
        "q_start_norm": 0.9, "prior_fade_rate": 0.0,
        "mean_log10_l_sei_m": -8.5, "accessible_wetted_fraction": 0.85,
    }
    e0 = -0.0005
    q_m1 = 3.012
    q_probe_0 = 3.0
    q_probe_k = 2.99
    d_prev = -17.0
    update = model.update_at_checkpoint(
        stage1_features=k50_features,
        stage2_features=stage2_features,
        m1_e0_ah=e0,
        q_m1_ah=q_m1,
        q_probe_0_ah=q_probe_0,
        q_probe_k_ah=q_probe_k,
        d_sei_prev_log10=d_prev,
        horizon_k=50,
        inversion_law="parabolic_sei",
        q0_ah=0.100,
    )
    assert update["horizon_k"] == 50
    assert update["inversion_law"] == "parabolic_sei"
    b0 = q_probe_0 - q_m1
    assert update["b0_ah"] == pytest.approx(b0)
    assert update["dq_0_k_mag_ah"] == pytest.approx(0.01)
    target_total = predicted_delta - e0
    assert update["target_total_ah"] == pytest.approx(target_total)
    target_probe_fade_mag = max(0.0, b0 - target_total)
    assert update["target_probe_fade_mag_ah"] == pytest.approx(target_probe_fade_mag)
    expected_req = parabolic_sei_required_static_fade_ah(
        dq_0_k_mag_ah=0.01, target_total_fade_mag_ah=target_probe_fade_mag, horizon_k=50, q0_ah=0.100
    )
    assert update["req_static_probe_fade_mag_ah"] == pytest.approx(expected_req)
    assert update["target_delta_q_sim_ah"] == pytest.approx(b0 - expected_req)
    # stage2 cubic is delta_q_sim = -0.1*u, so u = -10 * target_delta_q_sim.
    assert update["u_ext"] == pytest.approx(-10.0 * (b0 - expected_req), abs=1e-12)
    assert update["d_sei_k_log10"] == pytest.approx(u_ext_to_dsei_log10(-10.0 * (b0 - expected_req)))
    assert update["parameter_truth_available"] is False
    assert update["verdict_emitted"] is False

    schedule = update["d_sei_ramp_schedule"]
    assert isinstance(schedule, list) and schedule
    assert schedule[-1][1] == pytest.approx(update["d_sei_k_log10"])
    assert all(abs(b[1] - a[1]) <= 0.12 + 1e-12 for a, b in zip(schedule, schedule[1:]))
    assert schedule[0][0] == 51

    # A deep downward update must produce a multi-step ramp bounded by 0.12 dex/cycle.
    deep_update = model.update_at_checkpoint(
        stage1_features=k50_features,
        stage2_features=stage2_features,
        m1_e0_ah=e0,
        q_m1_ah=q_m1,
        q_probe_0_ah=q_probe_0,
        q_probe_k_ah=q_probe_0 - 0.001,
        d_sei_prev_log10=-16.9,
        horizon_k=50,
        inversion_law="parabolic_sei",
        q0_ah=0.100,
    )
    # Verify the upward/single-step path stays a single next-cycle step.
    up_schedule = deep_update["d_sei_ramp_schedule"]
    assert up_schedule[0][0] == 51

    with pytest.raises(ValueError):
        model.update_at_checkpoint(
            stage1_features=k50_features, stage2_features=stage2_features,
            m1_e0_ah=e0, q_m1_ah=q_m1, q_probe_0_ah=q_probe_0, q_probe_k_ah=q_probe_k,
            d_sei_prev_log10=d_prev, horizon_k=50, inversion_law="linear_7725",
        )


def test_cccv_7de_update_at_checkpoint_b0_zero_shift_fixed_point():
    import math

    from identification_7d.cccv_interval_model import (
        STAGE1_7DE_ONLINE_K50_FEATURE_NAMES,
        extended_dsei_log10_to_u,
    )

    model = _make_test_7de_v7_model(predicted_delta_k50_ah=0.0)
    stage2_features = {
        "is_protocol_D": 0.0, "is_protocol_H": 0.0, "start_rpt_cycle": 200.0,
        "q_start_norm": 0.9, "prior_fade_rate": 0.0,
        "mean_log10_l_sei_m": -8.5, "accessible_wetted_fraction": 0.85,
    }
    b0 = -0.012
    d_0 = -16.8
    q0_ah = 0.100
    u0 = extended_dsei_log10_to_u(d_0)
    # stage2 cubic is delta_q_sim = -0.1*u, so cubic(u0) = b0 - dq_stat yields the
    # static 0..100 fade that D_0 must reproduce: dq_stat = b0 + 0.1*u0.
    dq_stat = b0 + 0.1 * u0
    assert dq_stat > 0.0
    e0 = dq_stat - b0  # predicted_delta == 0, so target_total == b0 - dq_stat
    q_probe_0 = 3.0
    q_m1 = q_probe_0 - b0
    for horizon_k in (20, 50):
        # Exact parabolic forward fade over [0..K] from the static D_0 fade.
        fraction = horizon_k / 100.0
        dq_0_k = math.sqrt(
            max(q0_ah ** 2 + fraction * ((q0_ah + dq_stat) ** 2 - q0_ah ** 2), 0.0)
        ) - q0_ah
        features = {name: 0.0 for name in STAGE1_7DE_ONLINE_K50_FEATURE_NAMES}
        update = model.update_at_checkpoint(
            stage1_features=features,
            stage2_features=stage2_features,
            m1_e0_ah=e0,
            q_m1_ah=q_m1,
            q_probe_0_ah=q_probe_0,
            q_probe_k_ah=q_probe_0 - dq_0_k,
            d_sei_prev_log10=d_0,
            horizon_k=horizon_k,
            inversion_law="parabolic_sei",
            q0_ah=q0_ah,
        )
        assert update["d_sei_k_log10"] == pytest.approx(d_0, abs=1e-9)


def test_cccv_7de_dual_verify_three_way_mutual_exclusion():
    from identification_7d.cccv_interval_model import MODEL_KIND_7DE
    from scripts.joule_mj1_cccv_interval import (
        _assimilation_report_issues,
        _verify_parser,
    )

    dual = {
        "assimilation_mode": "online_causal_dual_k20_k50",
        "online_assimilation_regime": "online_causal_dual_k20_k50",
        "online_assimilation_schedule": [20, 50],
        "inversion_law": "parabolic_sei",
        "parabolic_sei_q0_ah": 0.100,
        "start_rpt_cycle": 200,
        "max_cycle_read": 250,
        "max_observed_retention_cycle": 250,
        "d_sei_k0_log10": -17.2,
        "d_sei_k20_log10": -17.3,
        "d_sei_k50_log10": -17.5,
        "d_sei_ramp_schedule": [[51, -17.4], [52, -17.5]],
        "assimilation_events": [
            {"checkpoint_k": 20, "d_sei_ramp_schedule": [[21, -17.3]]},
            {"checkpoint_k": 50, "d_sei_ramp_schedule": [[51, -17.4], [52, -17.5]]},
        ],
        "outside_registered_li2025_prior": False,
        "allow_extended_7d_prior": False,
        "seven_d_source": {"model_kind": MODEL_KIND_7DE, "schema_version": 7},
    }
    assert _assimilation_report_issues(dual, "online_causal_dual_k20_k50") == []
    assert _assimilation_report_issues(dual, "open_loop")
    assert _assimilation_report_issues(dual, "online_causal_cycle_20")

    single = {
        "assimilation_mode": "online_causal_cycle_20", "assimilation_cycle_k": 20,
        "start_rpt_cycle": 200, "max_observed_retention_cycle": 220,
        "d_sei_k0_log10": -17.1, "d_sei_k20_log10": -17.4,
        "d_sei_ramp_schedule": [[21, -17.2], [22, -17.3], [23, -17.4]],
        "outside_registered_li2025_prior": False, "allow_extended_7d_prior": False,
        "seven_d_source": {"model_kind": MODEL_KIND_7DE},
    }
    assert _assimilation_report_issues(single, "online_causal_dual_k20_k50")

    parser = _verify_parser()
    args = parser.parse_args([
        "--roster", "r.json", "--reports-dir", "reports",
        "--assimilation-mode", "online_causal_dual_k20_k50",
    ])
    assert args.assimilation_mode == "online_causal_dual_k20_k50"


def test_cccv_7de_dual_cli_serializes_reserved_keys_and_regime(tmp_path, monkeypatch):
    import numpy as np
    from scripts import joule_mj1_cccv_interval as cli
    import cccv_simulation.cccv_checkpoint as checkpoint_paths
    import cccv_simulation.cccv_engine as cccv
    import cccv_simulation.config as config
    import cccv_simulation.endpoint_target as runner
    import cccv_simulation.rpt_protocol as rpt
    import identification_7d.cccv_interval_model as m7d
    import identification_7d.fixed_parameters as fp_mod
    import identification_7d.prior as prior_mod

    data_dir = tmp_path / "data"
    results_dir = tmp_path / "results"
    model_dir = tmp_path / "model_7de"
    data_dir.mkdir(); results_dir.mkdir(); model_dir.mkdir()
    (model_dir / m7d.MODEL_FILENAME).write_text(
        json.dumps({"model_kind": m7d.MODEL_KIND_7DE, "schema_version": 7, "rpt100_stage2": {}}),
        encoding="utf-8",
    )
    for rpt_cycle, cap in ((100, 3.191), (200, 3.132), (300, 3.08)):
        obs_path = data_dir / f"LG_MJ1/observations/cell_8/rpt_{rpt_cycle}/report.json"
        obs_path.parent.mkdir(parents=True)
        obs_path.write_text(json.dumps({"endpoint_capacity_ah": cap}), encoding="utf-8")
    checkpoint = results_dir / "checkpoint.json"
    checkpoint.write_text(json.dumps({"provenance": {
        "protocol_code": "DMMHD", "scope": "conditioned_rpt100_tail",
        "sampling_coordinates_11d": [0.0] * 11,
        "rpt100_capacity_bisection_residual_ah": -0.0005,
    }}), encoding="utf-8")

    class Fake7DEModel(m7d.CCCVInterval7DEModel):
        def __init__(self):
            object.__setattr__(self, "parabolic_sei_q0_ah", 0.100)

        def to_dict(self):
            return {"model_kind": m7d.MODEL_KIND_7DE, "schema_version": 7, "anchor_grid_sha256": "0" * 64}

        def predict(self, *_args, **_kwargs):
            return {
                "model_kind": m7d.MODEL_KIND_7DE,
                "seven_d_log10": [-17.16, -4.522879, -7.0, -10.0, -17.525828, -8.4, -25.0],
                "d_sei_log10": -17.16,
                "outside_registered_li2025_prior": False,
                "parameter_truth_available": False, "verdict_emitted": False,
            }

        def update_at_checkpoint(self, *, horizon_k, d_sei_prev_log10, **_kwargs):
            import math

            d_k = -17.28 if horizon_k == 20 else -17.5
            if d_k < d_sei_prev_log10 - 0.12:
                n_steps = math.ceil((d_sei_prev_log10 - d_k) / 0.12)
                schedule = [
                    [horizon_k + 1 + index, d_sei_prev_log10 + (d_k - d_sei_prev_log10) * (index + 1) / n_steps]
                    for index in range(n_steps)
                ]
                schedule[-1][1] = d_k
            else:
                schedule = [[horizon_k + 1, d_k]]
            return {
                "model_kind": m7d.MODEL_KIND_7DE,
                "horizon_k": horizon_k, "inversion_law": "parabolic_sei",
                "parabolic_sei_q0_ah": 0.100,
                "predicted_delta_q_obs_k_ah": -0.04,
                "dq_0_k_mag_ah": 0.01, "b0_ah": -0.011,
                "target_total_ah": -0.04, "target_probe_fade_mag_ah": 0.029,
                "req_static_probe_fade_mag_ah": 0.018, "target_delta_q_sim_ah": -0.029,
                "d_sei_prev_log10": d_sei_prev_log10, "d_sei_k_log10": d_k,
                "d_sei_ramp_schedule": schedule,
                "saturated": False, "saturation_side": "none",
                "outside_registered_li2025_prior": False,
                "parameter_truth_available": False, "verdict_emitted": False,
            }

    monkeypatch.setattr(m7d, "load_cccv_interval_7d_model", lambda *_a, **_k: Fake7DEModel())
    monkeypatch.setattr(m7d, "extract_cccv_7d_start_features", lambda **_k: {"q_start_ah": 3.04})
    monkeypatch.setattr(m7d, "extract_cccv_7dc_start_features", lambda **_k: {"q_start_ah": 3.04})
    monkeypatch.setattr(m7d, "extract_cccv_7de_online_features", lambda **_k: {"q_start_ah": 3.04})
    monkeypatch.setattr(m7d, "extract_cccv_7de_online_k20_features", lambda **_k: {"q_start_ah": 3.04})
    monkeypatch.setattr(m7d, "extract_cccv_7de_rpt100_features", lambda **_k: {"q_start_0p1c": 3.191})
    monkeypatch.setattr(prior_mod, "apply_li2025_7d_parameters", lambda pv, vec, **_k: dict(pv, d_sei=vec[0]))
    monkeypatch.setattr(
        fp_mod, "build_endpoint_fixed_parameter_candidate",
        lambda *_a, seven_d_log10_values=None, **_k: SimpleNamespace(
            parameter_values={"Initial SEI thickness [m]": 5e-9},
            log10_7d_parameters=tuple(seven_d_log10_values or (-17.16, -4.522879, -7.0, -10.0, -17.525828, -8.4, -25.0)),
        ),
    )
    monkeypatch.setattr(checkpoint_paths, "resolve_cccv_checkpoint_path", lambda **_k: checkpoint)
    monkeypatch.setattr(
        cccv, "validate_nominal_cccv_checkpoint_provenance",
        lambda _metadata, **kwargs: (
            {"status": "accepted", "scope": "conditioned_rpt100_tail",
             "rpt100_capacity_bisection_residual_ah": -0.0005}
            if kwargs["rpt_cycle"] == 100 else {"status": "accepted"}
        ),
    )
    monkeypatch.setattr(runner, "load_observation_qv", lambda **_k: np.zeros((100, 2), dtype=np.float32))
    monkeypatch.setattr(runner, "_resolve_rpt_reference", lambda **_k: {"protocol_code": "DMMHD"})
    monkeypatch.setattr(
        config, "load_p2d_runtime_config",
        lambda *_a, **_k: (
            {"source_contracts": {"method_contract": "method.json"},
             "solver": {"rtol": 1e-6, "atol": 1e-6, "registered_algebraic_root_tol": 1e-9, "registered_algebraic_root_step_tol": 1e-9}},
            None,
            {"amount_tolerance_mol": 1e-10, "volume_tolerance_m3": 1e-10},
            tmp_path / "simulation.json",
        ),
    )
    monkeypatch.setattr(rpt, "load_nominal_rpt_method_contract", lambda *_a, **_k: {})
    monkeypatch.setattr(cli, "replace", lambda target, **kw: SimpleNamespace(**{**vars(target), **kw}))

    def fake_target_assembler(**kwargs):
        vector = kwargs["seven_d_info"].get("seven_d_log10") or (
            -17.3, -4.522879, -7.0, -10.0, -17.525828, -8.4, -25.0
        )
        fake_candidate = SimpleNamespace(
            parameter_values={"Initial SEI thickness [m]": 5e-9},
            log10_7d_parameters=tuple(vector),
            seven_d_log10_values=tuple(vector),
            sampling_coordinates_11d=np.zeros(11, dtype=np.float64),
            sei_reference_thickness_m=5e-9,
        )
        return (
            lambda _ckpt, _ctx: SimpleNamespace(
                reference={"protocol_code": "DMMHD"},
                rpt_run_kwargs={},
                engine_kwargs={"candidate": fake_candidate},
                request=SimpleNamespace(
                    sampling_parameter_names=(), physical_parameters_by_name={},
                    observation_qv=np.asarray([[0.0, 1.0], [3.04 / 3.5, 0.0]], dtype=np.float32),
                ),
            ),
            {"draw_start_11d": kwargs.get("eleven_d_info")},
        )

    monkeypatch.setattr(runner, "_build_default_target_assembler", fake_target_assembler)

    class FakeEngine:
        def __init__(self, post_rpt_res, *, tail=False, start=200):
            candidate = post_rpt_res["candidate"]
            self.log10_7d_parameters = tuple(candidate.log10_7d_parameters)
            self.parameter_values = {"Initial SEI thickness [m]": 5e-9}
            gate = {"m1_pass": True, "q_sim_ah": 3.04, "q_obs_ah": 3.04, "e0_mAh": 0.0, "threshold_mAh": 5.0}
            self.post_rpt_state = SimpleNamespace(
                status="completed",
                rpt={"accepted_batch_count": 38, "completed_step_count": 144,
                     "full_rpt_protocol_complete": True, "m1_gate": gate},
                qv_diagnostic={"model_capacity_ah": 3.04},
                observation_qv=np.asarray([[0.0, 1.0], [3.04 / 3.5, 0.0]], dtype=np.float32),
                zero_anchor_discharge_capacity_ah=3.04,
                candidate_projection_delta={}, engine_candidate_handoff_rebind={},
                equation_diagnostic=None, initialization_semantics=None,
            )
            self._start = start

        def run_terminal_rpt(self, **_kwargs):
            return ({"status": "completed", "full_rpt_protocol_complete": True,
                     "q_pred_end_ah": 3.0, "q_obs_end_ah": 3.0, "end_error_mah": 0.0}, None)

        def run_cycles(self, *, cycle_parameter_updater=None, **_kwargs):
            p0 = {"cycle_index": 0, "status": "completed", "capacity_ah": 3.029, "main_state_isolated": True, "branch_state_isolated": True}
            probes = [p0] + [
                {"cycle_index": i, "status": "completed", "capacity_ah": 3.029 - i * 1e-4,
                 "main_state_isolated": True, "branch_state_isolated": True}
                for i in range(1, 101)
            ]
            if cycle_parameter_updater is not None:
                for k in range(1, 101):
                    upd = cycle_parameter_updater(self, k, probes[k], probes[: k + 1])
                    if upd is not None:
                        self.log10_7d_parameters = (float(upd["log10_d_sei"]), *self.log10_7d_parameters[1:])
            return {
                "status": "completed", "completed_cycles": 100,
                "cycle_records": [{"cycle_number": self._start + 1, "status": "completed", "accepted_for_continuation": True}],
                "capacity_probes": probes,
                "continuous_conservation_checks_passed": True,
            }

    def fake_from_checkpoint(_path, *, target_builder, rpt_cycle, **_kwargs):
        fake_ctx = SimpleNamespace(
            native_solution={"Negative SEI thickness [m]": SimpleNamespace(entries=np.asarray([1e-8]))},
            accessible_domain_fraction=0.96,
            seven_d_log10_values=(-17.3, -4.522879, -7.0, -10.0, -17.525828, -8.4, -25.0),
            effective_wetted_fraction=1.0,
            boundary=SimpleNamespace(accessible_fraction=0.96, local=SimpleNamespace(effective_wetted_fraction=1.0)),
        )
        target = target_builder(None, fake_ctx)
        post_rpt_res = target.engine_kwargs["_post_m1_candidate_resolver"](
            {"m1_gate": {"m1_pass": True, "q_sim_ah": 3.04, "q_obs_ah": 3.04, "e0_mAh": 0.0, "threshold_mAh": 5.0}}
        )
        return FakeEngine(post_rpt_res, start=rpt_cycle)

    monkeypatch.setattr(cccv.JouleMj1CCCVEngine, "from_nominal_checkpoint", staticmethod(fake_from_checkpoint))

    out_dir = results_dir / "rpt200_dual"
    argv = [
        "--cell-id", "8", "--start-rpt", "200", "--end-rpt", "300", "--max-cycles", "100",
        "--collect-m2-probes", "--full-two-mode-rpt",
        "--seven-d-mode", "cccv_model", "--seven-d-model-dir", str(model_dir),
        "--eleven-d-mode", "explicit", "--eleven-d-values", *("0" for _ in range(11)),
        "--online-assimilation-schedule", "20,50",
        "--data-dir", str(data_dir), "--results-dir", str(results_dir),
        "--output-dir", str(out_dir),
    ]
    args = cli._parser().parse_args(argv)
    out = cli.run(args)
    assert out["status"] == "completed", out.get("failure_message")
    assert out["assimilation_mode"] == "online_causal_dual_k20_k50"
    assert out["online_assimilation_regime"] == "online_causal_dual_k20_k50"
    assert out["online_assimilation_schedule"] == [20, 50]
    assert out["inversion_law"] == "parabolic_sei"
    assert out["parabolic_sei_q0_ah"] == pytest.approx(0.100)
    assert out["max_cycle_read"] == 250
    assert out["parameter_truth_available"] is False
    assert out["verdict_emitted"] is False
    events = out.get("assimilation_events")
    assert isinstance(events, list) and [e["checkpoint_k"] for e in events] == [20, 50]
    assert out.get("d_sei_k20_log10") == pytest.approx(-17.28)
    assert out.get("d_sei_k50_log10") == pytest.approx(-17.5)
    assert out["final_seven_d_log10"][0] == pytest.approx(-17.5)

    saved_report = json.loads((out_dir / "cccv_interval_report.json").read_text(encoding="utf-8"))
    assert cli._assimilation_report_issues(saved_report, "online_causal_dual_k20_k50") == []
    assert cli._assimilation_report_issues(saved_report, "open_loop")
    assert cli._assimilation_report_issues(saved_report, "online_causal_cycle_20")

    # Lead A negative eligibility guards: v5/v6/null schema, RPT100 start, and null assimilation_events.
    for bad_schema in (5, 6, None):
        mutated = json.loads(json.dumps(saved_report))
        mutated["seven_d_source"]["schema_version"] = bad_schema
        issues = cli._assimilation_report_issues(mutated, "online_causal_dual_k20_k50")
        assert any("schema-v7" in item for item in issues)
    mutated_rpt100 = json.loads(json.dumps(saved_report))
    mutated_rpt100["start_rpt_cycle"] = 100
    mutated_rpt100["max_cycle_read"] = 150
    mutated_rpt100["max_observed_retention_cycle"] = 150
    issues_rpt100 = cli._assimilation_report_issues(mutated_rpt100, "online_causal_dual_k20_k50")
    assert any("start_rpt_cycle in {200, 300, 400}" in item for item in issues_rpt100)
    mutated_null = json.loads(json.dumps(saved_report))
    mutated_null["assimilation_events"] = None
    issues_null = cli._assimilation_report_issues(mutated_null, "online_causal_dual_k20_k50")
    assert any("assimilation_events" in item for item in issues_null)


def test_cccv_7de_schema_v7_rpt100_k0_allowed_and_fail_closed(tmp_path):
    from dataclasses import replace

    from identification_7d.cccv_interval_model import (
        MODEL_FILENAME,
        MODEL_KIND_7DE,
    )
    from scripts import joule_mj1_cccv_interval as cli

    # schema-v7 model (stage1.k50 present) *with* a calibrated rpt100_stage2 section.
    coefficients = (0.0, 0.0, 0.0, 0.0, -0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    v7 = replace(
        _make_test_7de_v7_model(predicted_delta_k50_ah=-0.02),
        rpt100_stage2_coefficients_ah=coefficients,
        alpha_k20_net_rpt100=0.685867,
        rpt100_stage2_training_cell_ids=(8, 21, 33, 47, 60, 77),
        rpt100_stage2_anchor_pool_sha256="a" * 64,
    )
    model_dir = tmp_path / "v7_rpt100"
    model_path = v7.save(model_dir / MODEL_FILENAME)
    payload = json.loads(model_path.read_text(encoding="utf-8"))
    assert payload["schema_version"] == 7
    assert payload["model_kind"] == MODEL_KIND_7DE
    assert isinstance(payload["rpt100_stage2"], dict)

    data_dir, results_dir = tmp_path / "data", tmp_path / "results"
    data_dir.mkdir()
    results_dir.mkdir()

    def rpt100_args(seven_d_model_dir):
        return cli._parser().parse_args([
            "--cell-id", "8", "--start-rpt", "100", "--end-rpt", "200", "--max-cycles", "100",
            "--seven-d-mode", "cccv_model", "--seven-d-model-dir", str(seven_d_model_dir),
            "--eleven-d-mode", "explicit", "--eleven-d-values", *("0" for _ in range(11)),
            "--data-dir", str(data_dir), "--results-dir", str(results_dir),
            "--output-dir", str(results_dir / "run"),
        ])

    # schema-v7 with rpt100_stage2 is accepted for RPT100 K=0.
    cli._validate_cli_args(rpt100_args(model_dir))

    # schema-v7 without rpt100_stage2 stays fail-closed (independent of schema number).
    no_rpt100_dir = tmp_path / "v7_no_rpt100"
    _make_test_7de_v7_model(predicted_delta_k50_ah=-0.02).save(no_rpt100_dir / MODEL_FILENAME)
    no_rpt100_payload = json.loads((no_rpt100_dir / MODEL_FILENAME).read_text(encoding="utf-8"))
    assert no_rpt100_payload["schema_version"] == 7
    assert "rpt100_stage2" not in no_rpt100_payload
    with pytest.raises(ValueError, match="calibrated rpt100_stage2"):
        cli._validate_cli_args(rpt100_args(no_rpt100_dir))

    # dual K=20->50 remains fail-closed for RPT100 even with a schema-v7 model.
    dual_args = rpt100_args(model_dir)
    dual_args.online_assimilation_schedule = "20,50"
    with pytest.raises(ValueError, match="not supported for RPT100"):
        cli._validate_cli_args(dual_args)


def test_cccv_verify_cohort_scoring_and_data_access_separation(tmp_path):
    from scripts import joule_mj1_cccv_interval as cli

    roster_path = tmp_path / "roster.json"
    roster = cli.build_interval_roster(
        data_dir=cli.PROJECT_ROOT / "data",
        output_path=roster_path,
    )
    reports_dir = tmp_path / "intervals"
    reports_dir.mkdir()

    # Default mode (no cohort) keeps the legacy shape and adds separated policy/scoring.
    summary, status = cli.verify_interval_reports(roster_path=roster_path, reports_dir=reports_dir)
    assert status == 1  # no reports -> cohorts cannot pass
    assert summary["status"] == "failed"
    assert set(summary["groups"]) == {"p1_6", "val6"}
    assert summary["data_access_policy"]["mode"] == "strict_dev_val_only"
    assert summary["data_access_policy"]["cohort_declared"] == ["p1_6", "val6"]
    assert summary["data_access_policy"]["test_split_sealed"] is True
    assert summary["data_access_policy"]["data_access_ok"] is True
    assert summary["scoring"]["cohort"] == ["p1_6", "val6"]
    assert summary["scoring"]["expected_denominator"] == 324
    assert summary["scoring"]["interval_count"] == 12
    assert summary["scoring"]["joint_pass_count"] == 0
    assert set(summary["scoring"]["error_distribution"]) == {"m1_e0_mAh", "m3_e100_mAh"}
    assert len(summary["scoring"]["per_cell_summary"]) == 12
    assert all(entry["joint_pass_count"] == 0 for entry in summary["scoring"]["per_cell_summary"].values())

    # --cohort restricts both scoring and the per-group summary.
    val_summary, _ = cli.verify_interval_reports(roster_path=roster_path, reports_dir=reports_dir, cohort="val6")
    assert val_summary["scoring"]["cohort"] == ["val6"]
    assert val_summary["scoring"]["interval_count"] == 6
    assert set(val_summary["groups"]) == {"val6"}

    # Comma-separated cohort names form a union.
    union, _ = cli.verify_interval_reports(roster_path=roster_path, reports_dir=reports_dir, cohort="p1_6,val6")
    assert union["scoring"]["interval_count"] == 12
    assert set(union["groups"]) == {"p1_6", "val6"}

    # Fixed-denominator override participates in the scoring gate.
    denom, denom_status = cli.verify_interval_reports(
        roster_path=roster_path, reports_dir=reports_dir, cohort="val6", expected_denominator=7
    )
    assert denom["scoring"]["expected_denominator"] == 7
    assert denom_status == 1

    # Test cohort under strict mode is a data-access violation; allow_test_cohort permits it.
    strict_test, strict_status = cli.verify_interval_reports(
        roster_path=roster_path, reports_dir=reports_dir, cohort="test"
    )
    assert strict_test["data_access_policy"]["cohort_requests_sealed_test"] is True
    assert strict_test["data_access_policy"]["data_access_ok"] is False
    assert strict_status == 1

    allow_test, allow_status = cli.verify_interval_reports(
        roster_path=roster_path, reports_dir=reports_dir,
        cohort="test", data_access_mode="allow_test_cohort",
    )
    assert allow_test["data_access_policy"]["data_access_ok"] is True
    assert allow_test["scoring"]["cohort"] == ["test"]
    assert allow_test["scoring"]["interval_count"] == 48
    assert allow_status == 1  # no reports -> no joint pass

    # A stray test report is disclosed honestly and never re-labeled as zero-leak.
    leak = reports_dir / "test_leak" / "cccv_interval_report.json"
    leak.parent.mkdir()
    leak.write_text(json.dumps({"cell_id": 22, "start_rpt_cycle": 200, "end_rpt_cycle": 300}))
    leaked, _ = cli.verify_interval_reports(roster_path=roster_path, reports_dir=reports_dir)
    assert leaked["data_access_policy"]["test_reports_present"] is True
    assert leaked["data_access_policy"]["test_split_sealed"] is False
    assert leaked["test_split"]["zero_forward_reports"] is False
    assert leaked["data_access_policy"]["data_access_ok"] is False  # strict mode still fails closed

    with pytest.raises(ValueError, match="data_access_mode"):
        cli.verify_interval_reports(roster_path=roster_path, reports_dir=reports_dir, data_access_mode="bogus")
    with pytest.raises(ValueError, match="expected_denominator"):
        cli.verify_interval_reports(roster_path=roster_path, reports_dir=reports_dir, expected_denominator=0)
    with pytest.raises(ValueError, match="cohort"):
        cli.verify_interval_reports(roster_path=roster_path, reports_dir=reports_dir, cohort="   ")


def test_cccv_7de_b0_e0_coordinate_definitions_and_nonzero_e0():
    """Lock the Wave 4/5 linear-law coordinate definitions.

    Audit note (see Issue #33 Track E): the CLI sets ``e0 = q_sim_m1 - q_obs_m1``
    and passes ``q_m1 = q_obs_m1`` (the *observed* M1 capacity) into the model.
    Consequently ``b0 = p0 - q_m1 = p0 - q_obs_m1``, which equals ``e0`` when the
    cycle-0 probe ``p0`` equals the simulated M1 capacity ``q_sim_m1``. This test
    asserts the exact current formulas; it does not modify any frozen expression.
    """
    from identification_7d.cccv_interval_model import (
        ALPHA_K20_NET_7DE,
        FEATURE_NAMES,
        STAGE1_7DE_ONLINE_FEATURE_NAMES,
        u_ext_to_dsei_log10,
    )

    predicted_delta = -0.0405
    model = _make_test_7de_model(predicted_delta_k20_ah=predicted_delta)
    assert model.alpha_k20_net == pytest.approx(ALPHA_K20_NET_7DE)
    # Stage-2 cubic of _make_test_7de_model is f(u) = -0.1 * u (base=0, linear=-0.1).
    alpha = model.alpha_k20_net

    stage1 = {name: 0.0 for name in STAGE1_7DE_ONLINE_FEATURE_NAMES}
    stage2 = {name: 0.0 for name in FEATURE_NAMES}

    q_obs_m1 = 3.012
    e0 = 0.004  # q_sim_m1 = 3.016
    p0 = 3.016   # simulated cycle-0 probe == q_sim_m1
    p20 = 3.012  # simulated cycle-20 probe

    update = model.predict_online_k20_update(
        stage1_k20_features=stage1, stage2_features=stage2,
        m1_e0_ah=e0, q_m1_ah=q_obs_m1, p0_ah=p0, p20_ah=p20,
        d_sei_k0_log10=-17.0,
    )

    b0 = p0 - q_obs_m1  # b0 = p0 - q_obs_m1, NOT p0 - q_sim_m1
    assert update["b0_ah"] == pytest.approx(b0)
    assert b0 == pytest.approx(e0)  # because p0 == q_sim_m1
    target_total = predicted_delta - e0
    assert update["target_total_k20_ah"] == pytest.approx(target_total)
    target_rem = target_total - (p20 - q_obs_m1)
    assert update["target_rem_20_to_term_ah"] == pytest.approx(target_rem)
    target_cubic = b0 + target_rem / alpha
    assert update["target_cubic_rpt_ah"] == pytest.approx(target_cubic)

    # d_sei_k20 is the Stage-2 inversion of f(u) = -0.1*u at target_cubic.
    u_raw = -target_cubic / 0.1
    u_clamped = min(1.0, max(0.0, u_raw))
    assert update["d_sei_k20_log10"] == pytest.approx(u_ext_to_dsei_log10(u_clamped))

    # e0 shifts the target linearly (single count, no double-count) for a fixed
    # predicted_delta: changing e0 by +delta changes target_total by -delta.
    for delta in (0.0, 0.004, -0.004):
        shifted = model.predict_online_k20_update(
            stage1_k20_features=stage1, stage2_features=stage2,
            m1_e0_ah=e0 + delta, q_m1_ah=q_obs_m1, p0_ah=p0, p20_ah=p20,
            d_sei_k0_log10=-17.0,
        )
        assert shifted["target_total_k20_ah"] == pytest.approx(target_total - delta)


def test_cccv_7de_online_k20_no_change_fixed_point_and_e0_mixing():
    """Document the K=20 linear-law fixed-point departure from the K=0 target.

    With no online change (p0 == p20 == q_sim_m1) the cycle-20 update target is
    ``target_cubic = e0 + (predicted_delta - 2*e0) / alpha`` while the K=0 target is
    ``target_0 = predicted_delta - e0``. They differ by
    ``(1 - alpha) * (predicted_delta - 2*e0) / alpha``, so the K=20 update only
    reproduces ``d_sei_k0`` when ``alpha == 1`` or ``e0 == predicted_delta / 2``. This is
    the frozen signed ``alpha_k20_net = 0.7725`` linear law (Wave 4/5); asserted here
    to lock current behavior, not to change it.
    """
    from identification_7d.cccv_interval_model import FEATURE_NAMES, STAGE1_7DE_ONLINE_FEATURE_NAMES

    predicted_delta = -0.0405
    model = _make_test_7de_model(predicted_delta_k20_ah=predicted_delta)
    alpha = model.alpha_k20_net
    stage1 = {name: 0.0 for name in STAGE1_7DE_ONLINE_FEATURE_NAMES}
    stage2 = {name: 0.0 for name in FEATURE_NAMES}

    q_obs_m1 = 3.012
    e0 = 0.004
    q_sim_m1 = q_obs_m1 + e0

    update = model.predict_online_k20_update(
        stage1_k20_features=stage1, stage2_features=stage2,
        m1_e0_ah=e0, q_m1_ah=q_obs_m1, p0_ah=q_sim_m1, p20_ah=q_sim_m1,
        d_sei_k0_log10=-17.0,
    )
    target_0 = predicted_delta - e0
    expected_cubic = e0 + (predicted_delta - 2.0 * e0) / alpha
    assert update["target_cubic_rpt_ah"] == pytest.approx(expected_cubic)
    assert update["b0_ah"] == pytest.approx(e0)
    # The linear law does NOT return the K=0 target for alpha != 1.
    assert expected_cubic != pytest.approx(target_0)
    assert expected_cubic - target_0 == pytest.approx(
        (1.0 - alpha) * (predicted_delta - 2.0 * e0) / alpha
    )


def test_cccv_7de_update_at_checkpoint_b0_e0_coordinates():
    """Lock the parabolic-SEI checkpoint-inversion coordinate definitions."""
    from identification_7d.cccv_interval_model import (
        FEATURE_NAMES,
        PARABOLIC_SEI_Q0_AH_7DE,
        STAGE1_7DE_ONLINE_K50_FEATURE_NAMES,
        parabolic_sei_required_static_fade_ah,
    )

    predicted_delta = -0.0405
    model = _make_test_7de_v7_model(predicted_delta_k50_ah=predicted_delta)
    stage1 = {name: 0.0 for name in STAGE1_7DE_ONLINE_K50_FEATURE_NAMES}
    stage2 = {name: 0.0 for name in FEATURE_NAMES}

    q_obs_m1 = 3.012
    e0 = -0.0005
    q0_probe = 3.0
    qk_probe = 2.99

    update = model.update_at_checkpoint(
        stage1_features=stage1, stage2_features=stage2,
        m1_e0_ah=e0, q_m1_ah=q_obs_m1,
        q_probe_0_ah=q0_probe, q_probe_k_ah=qk_probe,
        d_sei_prev_log10=-17.0, horizon_k=50,
        inversion_law="parabolic_sei", q0_ah=PARABOLIC_SEI_Q0_AH_7DE,
    )

    b0 = q0_probe - q_obs_m1  # q_m1 == q_obs_m1
    assert update["b0_ah"] == pytest.approx(b0)
    dq_0_k = max(0.0, q0_probe - qk_probe)
    assert update["dq_0_k_mag_ah"] == pytest.approx(dq_0_k)
    target_total = predicted_delta - e0
    assert update["target_total_ah"] == pytest.approx(target_total)
    target_probe_fade = max(0.0, b0 - target_total)
    assert update["target_probe_fade_mag_ah"] == pytest.approx(target_probe_fade)
    req_static = parabolic_sei_required_static_fade_ah(
        dq_0_k_mag_ah=dq_0_k, target_total_fade_mag_ah=target_probe_fade,
        horizon_k=50, q0_ah=PARABOLIC_SEI_Q0_AH_7DE,
    )
    assert update["req_static_probe_fade_mag_ah"] == pytest.approx(req_static)
    assert update["target_delta_q_sim_ah"] == pytest.approx(b0 - req_static)


def test_cccv_7de_predict_k0_target_counts_e0_once():
    """The K=0 ``predict()`` target is ``predicted_delta_q_obs - e0`` (single count)."""
    from identification_7d.cccv_interval_model import (
        FEATURE_NAMES,
        STAGE1_7DC_FEATURE_NAMES,
        u_ext_to_dsei_log10,
    )

    model = _make_test_7de_model()  # stage1_k0 tree value 0.0 -> predicted_delta 0.0
    stage1 = {name: 0.0 for name in STAGE1_7DC_FEATURE_NAMES}
    stage1["start_rpt_cycle"] = 200.0
    stage1["prior_fade_rate"] = 0.0
    stage2 = {name: 0.0 for name in FEATURE_NAMES}

    for e0 in (0.0, 0.004, -0.004):
        pred = model.predict(stage1, stage2_features=stage2, m1_e0_ah=e0)
        # predicted_delta_q_obs = 0.0 (all-zero Stage-1 K=0 tree), so target = -e0.
        assert pred["target_delta_q_sim_ah"] == pytest.approx(0.0 - e0)
        assert pred["m1_e0_ah"] == pytest.approx(e0)
        # f(u) = -0.1*u => u = -target/0.1 = e0/0.1.
        u_raw = -pred["target_delta_q_sim_ah"] / 0.1
        u_clamped = min(1.0, max(0.0, u_raw))
        assert pred["d_sei_log10"] == pytest.approx(u_ext_to_dsei_log10(u_clamped))


def test_verify_strict_mode_blocks_test_cohort_before_scoring(tmp_path, monkeypatch):
    from scripts import joule_mj1_cccv_interval as cli

    split_path = Path(__file__).resolve().parents[1] / "configs/internal/sbi_0p1c_real_split.json"
    roster_path = tmp_path / "roster.json"
    roster_path.write_text("{}", encoding="utf-8")
    row = {"roster_groups": ["test"]}
    monkeypatch.setattr(cli, "_roster_rows", lambda *args: ({(22, 200, 300): row}, {22}, []))
    monkeypatch.setattr(cli, "_raw_m1", lambda *args: pytest.fail("sealed cohort reached scoring"))
    monkeypatch.setattr(
        cli, "_assimilation_report_issues", lambda *args: pytest.fail("sealed cohort reached assimilation checks"),
    )
    reports_dir = tmp_path / "reports"
    reports_dir.mkdir()
    (reports_dir / "cccv_interval_report.json").write_text(json.dumps({
        "cell_id": 22, "start_rpt_cycle": 200, "end_rpt_cycle": 300, "status": "completed",
        "completed_cycles": 100, "last_accepted_cycle": 300,
        "m1_gate": {"m1_pass": True, "q_sim_ah": 3.10, "q_obs_ah": 3.10},
    }), encoding="utf-8")
    summary, code = cli.verify_interval_reports(
        roster_path=roster_path, reports_dir=reports_dir, split_path=split_path,
        cohort="test", data_access_mode="strict_dev_val_only",
    )
    assert code == 1
    assert summary["status"] == "failed"
    assert summary["data_access_policy"]["data_access_ok"] is False
    assert summary["scoring"]["blocked_by_data_access_policy"] is True
    assert summary["scoring"]["reported_interval_count"] == 0
    assert summary["scoring"]["intervals"] == []
    assert summary["groups"]["test"]["intervals"] == []
    assert summary["test_split"]["forward_report_count"] == 1
