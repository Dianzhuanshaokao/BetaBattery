"""Fake-only regression tests for the real RPT200 0.1C endpoint SBI runner.

No PyBaMM model is built, discretised or solved. The corrected-state audit and
the coupled batch result are fakes; the protocol plan, checkpoint boundary and
handoff dataclasses are the real pure-data contracts.
"""

from __future__ import annotations

from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
import pytest

from identification_11d.endpoint_dataset import (
    EndpointForwardFailure,
    EndpointRPTRunnerRequest,
    EndpointSbiCandidate,
)
from identification_11d.endpoint_runner import run_endpoint_rpt200_0p1c_batch
from cccv_simulation.dryout_bridge import DryoutBoundary
from cccv_simulation.endpoint_state import (
    EndpointStateMappingRequest,
    NativeEndpointContext,
)
from cccv_simulation.wetted_domain import SolidLithiumInventory
from cccv_simulation.wetted_domain_boundary import AccessibleDomainBoundary
from cccv_simulation.wetted_domain_forward import WettedDomainHandoff


SEVEN_D = (-17.84878198814392, -4.417028759479523, -6.632404381275177,
           -9.869258611679077, -14.198035718917847, -9.753960348129272,
           -22.991705774307253)
SEI_REFERENCE_M = 4.867e-9
VAR_PTS = {"x_n": 20, "x_p": 20, "r_n": 20, "r_p": 20, "x_s": 10}
AMOUNT_TOLERANCE_MOL = 2e-9
VOLUME_TOLERANCE_M3 = 1e-11
EC_PARTIAL_MOLAR_VOLUME = 6.667e-05


def _reference() -> dict:
    return {
        "cell_id": 1,
        "protocol_code": "DMMMM",
        "reference_id": "cell_1_fresh_first_logged_voltage",
        "source_matched": False,
        "controller_stop_event_verified": False,
        "source": {
            "relative_path": "raw/relaxation data/F/RAW CSV/F_1.csv",
            "row_zero_based": 0,
            "columns_zero_based_by_mode": {
                "0.1C": list(range(1, 18)),
                "0.5C": list(range(18, 35)),
            },
        },
        "nominal_soc_targets_pct": [40.0 + 2.5 * index for index in range(17)],
        "charge_c_rates": [0.1, 0.5],
        "reference_voltage_v": [
            list(np.linspace(3.0, 4.0, 17)),
            list(np.linspace(3.0, 4.0, 17)),
        ],
    }


def _solid(negative=0.10, positive=0.20) -> SolidLithiumInventory:
    return SolidLithiumInventory(
        negative_particles_mol=negative,
        positive_particles_mol=positive,
        planar_sei_mol=0.01,
        crack_sei_mol=0.002,
        plated_mol=0.003,
        dead_mol=0.004,
    )


def _checkpoint_boundary(*, pore=1.0e-6, liquid=1.0) -> AccessibleDomainBoundary:
    return AccessibleDomainBoundary(
        accessible_fraction=1.0,
        dry_pore_volume_m3=0.0,
        local=DryoutBoundary(
            pore_volume_m3=pore,
            jelly_roll_liquid_volume_m3=pore,
            reservoir_volume_m3=0.0,
            jelly_roll_lithium_mol=liquid,
            jelly_roll_ec_mol=0.0,
            reservoir_lithium_mol=0.0,
            reservoir_ec_mol=0.0,
            effective_wetted_fraction=1.0,
        ),
        dry_solid_increment=SolidLithiumInventory(0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    )


def _checkpoint_handoff(boundary) -> WettedDomainHandoff:
    return WettedDomainHandoff(
        source_fraction=1.0,
        target_fraction=1.0,
        source_liquid_lithium_mol=boundary.local.jelly_roll_lithium_mol,
        target_liquid_lithium_mol=boundary.local.jelly_roll_lithium_mol,
        target_pore_volume_m3=boundary.local.pore_volume_m3,
        target_solid_lithium=_solid(),
    )


def _context(boundary, handoff) -> NativeEndpointContext:
    return NativeEndpointContext(
        cell_id=1,
        rpt_cycle=200,
        source_phase="rpt200_full_charge_after_soc_pulses",
        source_status="accepted_native_terminal_state",
        source_member="DM/DM_1.csv",
        native_solution=object(),
        boundary=boundary,
        mechanical_lam_increment_mol=0.0,
        pending_handoff=handoff,
        soc_zero_anchor_discharge_capacity_ah=None,
        model_time_s=66985.89685096098,
        seven_d_log10_values=SEVEN_D,
        sei_reference_thickness_m=SEI_REFERENCE_M,
        source_state_provenance={
            "cell_id": 1,
            "rpt_cycle": 200,
            "completed_event": "rpt200_full_charge_after_soc_pulses",
            "state_kind": "accepted_native_terminal_state",
            "material_volume_porosity_candidate": True,
            "positive_current_candidate": True,
        },
        source_input_metadata={"source_member": "DM/DM_1.csv"},
    )


def _mapping_request(context) -> EndpointStateMappingRequest:
    names = tuple(f"parameter_{index}" for index in range(11))
    return EndpointStateMappingRequest(
        native_context=context,
        observation_qv=np.zeros((100, 2), dtype=np.float32),
        sampling_parameter_names=names,
        sampling_coordinates_11d=tuple(float(index) for index in range(11)),
        physical_parameters_by_name={name: 1.0 for name in names},
    )


def _corrected_state() -> SimpleNamespace:
    return SimpleNamespace(
        solution=object(),
        provenance={
            "source": "joule_mj1_endpoint_initial_state.build_endpoint_corrected_state",
            "cell_id": 1,
            "rpt_cycle": 200,
            "completed_event": "rpt200_full_charge_after_soc_pulses",
            "state_kind": "explicit_endpoint_state_correction",
            "initialization_semantics": "accepted_handoff_then_particle_projection",
            "material_volume_porosity_candidate": True,
            "positive_current_candidate": True,
            "source_model_time_s": 66985.89685096098,
        },
    )


def _step_results() -> list[dict]:
    return [
        {
            "phase": "RPT_discharge_CC",
            "control": "CC",
            "direction": "discharge",
            "expected_termination": "2.5 V",
            "actual_termination": "2.5 V",
            "event_completed": True,
            "time_s": np.linspace(0.0, 900.0, 40),
            "discharge_capacity_ah": np.linspace(0.0, 1.5, 40),
            "terminal_voltage_v": np.linspace(4.1, 2.5, 40),
            "current_a": np.full(40, 0.35),
        },
        {
            "phase": "RPT_discharge_CV",
            "control": "CV",
            "direction": "discharge",
            "expected_termination": "0.175 A",
            "actual_termination": "0.175 A",
            "event_completed": True,
            "time_s": np.linspace(900.0, 1200.0, 40),
            "discharge_capacity_ah": np.linspace(1.5, 3.0, 40),
            "terminal_voltage_v": np.linspace(3.0, 2.5, 40),
            "current_a": np.linspace(0.35, 0.175, 40),
        },
    ]


class _FakeForward:
    """Records the single coupled batch call; no DFN is constructed or solved."""

    def __init__(self, handoff, *, coupled=None):
        self.model = object()
        self.parameter_values = object()
        self.solver = object()
        self.var_pts = dict(VAR_PTS)
        self.max_step_duration = "48 hours"
        self.amount_tolerance_mol = AMOUNT_TOLERANCE_MOL
        self.volume_tolerance_m3 = VOLUME_TOLERANCE_M3
        self.positive_current_candidate = True
        self.material_volume_porosity_candidate = True
        self.negative_jtot_atol_a_m2 = 1e-10
        self.negative_jtot_atol_allow_cv = True
        self.handoff = handoff
        self.calls: list[dict] = []
        self._coupled = coupled if coupled is not None else _completed_coupled()

    def run_coupled_rpt_batch(self, **kwargs):
        self.calls.append(kwargs)
        return self._coupled


def _completed_coupled(*, status="completed", accepted=True, residual=1.0e-12,
                       physical_state_valid=True, step_results=None):
    return {
        "status": status,
        "accepted_for_continuation": accepted,
        "boundary_update": SimpleNamespace(accepted=accepted),
        "dryout_observables": {
            "physical_state_valid": physical_state_valid,
            "loss_increments_mol": {
                "negative_lam_lithium_loss_mol": 0.0,
                "positive_lam_lithium_loss_mol": 0.0,
                "sei_lithium_loss_mol": 1.0e-9,
                "plating_lithium_loss_mol": 0.0,
            },
            "pore_volume_m3": (2.0e-6, 2.0e-6),
        },
        "whole_cell_lithium_balance_residual_mol": residual,
        "forward": {
            "status": "completed",
            "completed_event_count": 2,
            "cycle_number": 200,
            "phase": "rpt_protocol_batch",
            "step_results": _step_results() if step_results is None else step_results,
        },
    }


def _request(*, boundary=None, handoff=None, corrected=None, forward=None):
    boundary = _checkpoint_boundary() if boundary is None else boundary
    handoff = _checkpoint_handoff(boundary) if handoff is None else handoff
    context = _context(boundary, handoff)
    corrected = _corrected_state() if corrected is None else corrected
    forward = _FakeForward(handoff) if forward is None else forward
    candidate = EndpointSbiCandidate(
        candidate_id=0,
        sampling_coordinates_11d=tuple(float(index) for index in range(11)),
        physical_parameters_by_name={
            f"parameter_{index}": 1.0 for index in range(11)
        },
    )
    return EndpointRPTRunnerRequest(
        mapping_request=_mapping_request(context),
        corrected_state=corrected,
        forward=forward,
        candidate=candidate,
        accessible_fraction=float(boundary.accessible_fraction),
        rpt_cycle=200,
        seven_d_log10_values=SEVEN_D,
    )


@pytest.fixture
def fake_audit(monkeypatch):
    import identification_11d.endpoint_runner as runner_module

    calls = []

    def audit(model, parameter_values, solver, var_pts, *, fraction, **runtime_kwargs):
        assert runtime_kwargs.get("runtime_cache") is not None and runtime_kwargs.get("runtime_context_key")
        calls.append((model, parameter_values, solver, var_pts, fraction))
        return {
            "solid_lithium_mol": {
                "negative_particles_mol": 0.11,
                "positive_particles_mol": 0.21,
                "planar_sei_mol": 0.01,
                "crack_sei_mol": 0.002,
                "plated_mol": 0.003,
                "dead_mol": 0.004,
            },
            "electrolyte_lithium_mol": 1.2,
            "accessible_pore_volume_m3": 2.0e-6,
        }

    monkeypatch.setattr(runner_module, "evaluate_wetted_initial_state", audit)
    monkeypatch.setattr(runner_module, "corrected_spatial_averages", nullcontext)
    return calls


def _run(request, **overrides):
    kwargs = {
        "reference": _reference(),
        "solver_factory": lambda: SimpleNamespace(step=lambda: None),
        "amount_tolerance_mol": AMOUNT_TOLERANCE_MOL,
        "volume_tolerance_m3": VOLUME_TOLERANCE_M3,
        "ec_partial_molar_volume_m3_mol": EC_PARTIAL_MOLAR_VOLUME,
        "max_step_duration": "48 hours",
        "var_pts": dict(VAR_PTS),
        "mechanical_lam_increment_mol": 0.0,
    }
    kwargs.update(overrides)
    return run_endpoint_rpt200_0p1c_batch(request, **kwargs)


def test_corrected_wetted_state_audits_the_same_frozen_mechanics_model(monkeypatch):
    import identification_11d.endpoint_runner as runner_module
    from scripts.joule_mj1_endpoint_pool_shard import _frozen_composite_mechanics_spec

    request = _request()
    equation_diagnostic = _frozen_composite_mechanics_spec()
    model = SimpleNamespace(equation_diagnostic=equation_diagnostic)
    request.forward.model = model
    request.forward.equation_diagnostic = equation_diagnostic
    captured = {}
    audit_result = {"inventory": "audited"}
    mapped_result = ("handoff", "boundary", {"delta": 0.0}, {"accepted": True})

    def audit(actual_model, actual_parameter_values, actual_solver, actual_var_pts, **_kwargs):
        captured["model"] = actual_model
        captured["parameter_values"] = actual_parameter_values
        captured["solver"] = actual_solver
        captured["var_pts"] = actual_var_pts
        assert actual_model.equation_diagnostic is equation_diagnostic
        return audit_result

    def rebuild(_boundary, _handoff, *, audit, **_kwargs):
        captured["audit"] = audit
        return mapped_result

    monkeypatch.setattr(runner_module, "evaluate_wetted_initial_state", audit)
    monkeypatch.setattr(
        runner_module, "rebuild_endpoint_candidate_target_state", rebuild
    )
    monkeypatch.setattr(runner_module, "corrected_spatial_averages", nullcontext)

    result = runner_module._corrected_wetted_state(
        request,
        solver_factory=lambda: pytest.fail("frozen mechanics audit must reuse the forward solver"),
        var_pts=VAR_PTS,
    )

    assert result is mapped_result
    assert captured["model"] is request.forward.model
    assert captured["parameter_values"] is request.forward.parameter_values
    assert captured["solver"] is request.forward.solver
    assert captured["var_pts"] is request.forward.var_pts
    assert captured["audit"] is audit_result
    assert request.forward.equation_diagnostic is equation_diagnostic


def test_runner_runs_only_the_batch_zero_0p1c_full_discharge(fake_audit):
    request = _request()
    forward = request.forward

    result = _run(request)

    assert result["status"] == "completed"
    assert result["step_results"] is forward._coupled["forward"]["step_results"]
    assert len(forward.calls) == 1, "the 0.5C mode and the 74-step tail must not run"
    call = forward.calls[0]
    batch = call["batch"]
    assert batch["batch_index"] == 0
    assert batch["kind"] == "full_discharge"
    assert batch["mode_c_rate"] == pytest.approx(0.1)
    assert len(batch["steps"]) == 2
    assert batch["steps"][0]["control"] == "CC"
    assert batch["steps"][0]["direction"] == "discharge"
    assert batch["steps"][1]["control"] == "CV"
    assert batch["steps"][1]["direction"] == "discharge"
    event_summary = result["diagnostics"]["step_event_summary"]
    assert len(event_summary) == 2
    assert event_summary[0]["expected"]["until_voltage_v"] == pytest.approx(2.5)
    assert event_summary[0]["step_result"]["phase"] == "RPT_discharge_CC"
    assert event_summary[0]["step_result"]["actual_termination"] == "2.5 V"
    assert event_summary[0]["step_result"]["event_completed"] is True
    assert event_summary[0]["step_result"]["last_point"]["terminal_voltage_v"] == pytest.approx(2.5)
    assert event_summary[0]["step_result"]["last_point"]["current_a"] == pytest.approx(0.35)
    assert event_summary[1]["expected"]["nominal_cutoff_current_a"] == pytest.approx(0.175)
    assert event_summary[1]["step_result"]["actual_termination"] == "0.175 A"
    assert event_summary[1]["step_result"]["event_completed"] is True
    assert event_summary[1]["step_result"]["last_point"]["current_a"] == pytest.approx(0.175)
    assert call["starting_solution"] is request.corrected_state.solution
    assert call["starting_state_provenance"] is request.corrected_state.provenance
    assert call["mechanical_lam_increment_mol"] == pytest.approx(0.0)
    assert call["ec_partial_molar_volume_m3_mol"] == pytest.approx(EC_PARTIAL_MOLAR_VOLUME)


def test_runner_rebuilds_handoff_and_boundary_from_the_corrected_state(fake_audit):
    from cccv_simulation.dryout_bridge import DryoutBoundary

    boundary = AccessibleDomainBoundary(
        0.8,
        3e-8,
        DryoutBoundary(1e-6, 1e-6, 2e-8, 1.1, 0.75, 0.2, 0.3, 1.0),
        SolidLithiumInventory(0.01, 0.02, 0.001, 0.0002, 0.0003, 0.0004),
    )
    accepted_handoff = WettedDomainHandoff(
        source_fraction=0.9,
        target_fraction=0.8,
        source_liquid_lithium_mol=1.0,
        target_liquid_lithium_mol=1.1,
        target_pore_volume_m3=1e-6,
        target_solid_lithium=_solid(),
    )
    request = _request(boundary=boundary, handoff=accepted_handoff)
    forward = request.forward

    result = _run(request)

    call = forward.calls[0]
    boundary = call["boundary"]
    assert boundary.local.pore_volume_m3 == pytest.approx(2.0e-6)
    assert boundary.local.jelly_roll_liquid_volume_m3 == pytest.approx(2.0e-6)
    assert boundary.local.jelly_roll_lithium_mol == pytest.approx(1.2)
    handoff = forward.handoff
    assert handoff.source_fraction == pytest.approx(0.8)
    assert handoff.target_fraction == pytest.approx(0.8)
    assert handoff.target_solid_lithium.negative_particles_mol == pytest.approx(0.11)
    assert handoff.target_solid_lithium.positive_particles_mol == pytest.approx(0.21)
    assert handoff.target_solid_lithium.planar_sei_mol == pytest.approx(0.01)
    assert handoff.target_solid_lithium.crack_sei_mol == pytest.approx(0.002)
    assert handoff.target_solid_lithium.plated_mol == pytest.approx(0.003)
    assert handoff.target_solid_lithium.dead_mol == pytest.approx(0.004)
    assert handoff.source_liquid_lithium_mol == pytest.approx(1.2)
    assert handoff.target_liquid_lithium_mol == pytest.approx(1.2)
    assert handoff.target_pore_volume_m3 == pytest.approx(2.0e-6)
    delta = result["corrected_handoff_delta"]
    assert delta["negative_particles_mol"] == pytest.approx(0.01)
    assert delta["positive_particles_mol"] == pytest.approx(0.01)
    assert delta["electrolyte_lithium_mol"] == pytest.approx(0.1)
    assert delta["pore_volume_m3"] == pytest.approx(1.0e-6)
    assert result["accepted_handoff"]["source_fraction"] == pytest.approx(0.9)
    assert result["accepted_handoff"]["target_fraction"] == pytest.approx(0.8)
    assert result["accepted_handoff"]["source_liquid_lithium_mol"] == pytest.approx(1.0)
    assert result["accepted_handoff"]["target_liquid_lithium_mol"] == pytest.approx(1.1)
    assert result["candidate_projection_delta"] == delta
    assert result["initialization_semantics"] == "accepted_handoff_then_particle_projection"
    assert boundary.local.jelly_roll_ec_mol == pytest.approx(0.75)
    assert call["boundary"].local.jelly_roll_ec_mol == pytest.approx(0.75)
    assert call["boundary"].local.reservoir_lithium_mol == pytest.approx(0.2)
    assert call["boundary"].local.reservoir_ec_mol == pytest.approx(0.3)
    assert call["boundary"].dry_solid_increment == boundary.dry_solid_increment
    assert fake_audit[0][4] == pytest.approx(0.8)


def test_runner_retains_accepted_observable_and_lithium_evidence(fake_audit):
    request = _request()

    result = _run(request)

    diagnostics = result["diagnostics"]
    assert diagnostics["initialization_semantics"] == "accepted_handoff_then_particle_projection"
    assert diagnostics["accepted_for_continuation"] is True
    assert diagnostics["boundary_update_accepted"] is True
    assert diagnostics["physical_state_valid"] is True
    assert diagnostics["whole_cell_lithium_balance_residual_mol"] == pytest.approx(1.0e-12)
    assert diagnostics["candidate_projection_delta"] == result["candidate_projection_delta"]
    assert diagnostics["step_count"] == 2
    assert diagnostics["mode_c_rate"] == pytest.approx(0.1)
    assert diagnostics["source_matched"] is False
    assert diagnostics["full_rpt_protocol_complete"] is False
    assert diagnostics["scope"] == "single_rpt_batch"
    assert diagnostics["observables"]["loss_increments_mol"]["sei_lithium_loss_mol"] == pytest.approx(1.0e-9)


def test_runner_raises_endpoint_forward_failure_for_non_completed_batch(fake_audit):
    coupled = _completed_coupled(
        status="cycle_solver_failed", accepted=False, step_results=_step_results()[:1]
    )
    coupled["boundary_update"] = {
        "accepted": False,
        "rejection_reasons": ["whole_cell_lithium_balance_failed"],
        "source_dfn_end_liquid_lithium_mol": 0.9,
        "target_mixed_liquid_lithium_mol": 0.8,
        "diagnostics": {"volume_residual_m3": 2e-12, "liquid_residual_mol": 3e-9},
        "external_batch": {
            "jelly_roll_lithium_after_reaction_before_mixing_mol": 0.9,
            "pore_volume_after_m3": 1.1e-6,
        },
        "external_update": {
            "accepted": False,
            "rejection_reasons": ["whole_cell_lithium_balance_failed"],
            "diagnostics": {"post_reservoir_lithium_candidate_residual_mol": 3e-9},
            "state": {"jelly_roll_lithium_mol": 0.8, "jelly_roll_ec_mol": 0.7},
        },
        "solid_transfer": None,
    }
    coupled["dryout_observables"] = {
        "physical_state_valid": False,
        "physical_state_rejection_reasons": ["negative_concentration"],
        "pore_volume_m3": [1.2e-6, 1.1e-6],
        "loss_increments_mol": {"sei_lithium_loss_mol": 1e-7},
        "endpoint_values": {"electrolyte_lithium_mol": [0.9, 0.8]},
    }
    request = _request(forward=_FakeForward(_checkpoint_handoff(_checkpoint_boundary()), coupled=coupled))

    with pytest.raises(EndpointForwardFailure, match="did not complete") as error:
        _run(request)

    message = str(error.value)
    assert "cycle_solver_failed" in message
    assert "step_event_summary" in message
    assert "RPT_discharge_CC" in message
    assert "actual_termination': None" in message
    detail = error.value.failure_detail
    assert detail["boundary_update"]["rejection_reasons"] == [
        "whole_cell_lithium_balance_failed"
    ]
    assert detail["boundary_update"]["diagnostics"]["volume_residual_m3"] == pytest.approx(2e-12)
    assert detail["boundary_update"]["external_batch"][
        "jelly_roll_lithium_after_reaction_before_mixing_mol"
    ] == pytest.approx(0.9)
    assert detail["boundary_update"]["external_update"]["state"][
        "jelly_roll_lithium_mol"
    ] == pytest.approx(0.8)
    assert detail["dryout_observables"]["physical_state_rejection_reasons"] == [
        "negative_concentration"
    ]
    assert detail["step_event_summary"][1]["step_result"]["actual_termination"] is None
    assert len(request.forward.calls) == 1, "a failed batch must not be retried"


def test_runner_rejects_lithium_residual_above_tolerance(fake_audit):
    coupled = _completed_coupled(residual=1.0e-6)
    request = _request(forward=_FakeForward(_checkpoint_handoff(_checkpoint_boundary()), coupled=coupled))

    with pytest.raises(EndpointForwardFailure, match="lithium"):
        _run(request)


def test_runner_rejects_physically_invalid_observables(fake_audit):
    coupled = _completed_coupled(physical_state_valid=False)
    request = _request(forward=_FakeForward(_checkpoint_handoff(_checkpoint_boundary()), coupled=coupled))

    with pytest.raises(EndpointForwardFailure, match="physically"):
        _run(request)


def test_runner_requires_batch_zero_to_be_the_two_step_0p1c_discharge(monkeypatch, fake_audit):
    import identification_11d.endpoint_runner as runner_module

    monkeypatch.setattr(
        runner_module,
        "nominal_rpt_batch_plan",
        lambda *args, **kwargs: {
            "anchor_at_0p1c_discharge": True,
            "batches": [
                {
                    "batch_index": 0,
                    "kind": "full_discharge",
                    "mode_c_rate": 0.5,
                    "steps": [{"control": "CC"}, {"control": "CV"}],
                }
            ],
        },
    )
    request = _request()

    with pytest.raises(ValueError, match="0.1C full_discharge"):
        _run(request)
    assert request.forward.calls == []


def test_runner_rejects_forward_candidate_identity_mismatch(fake_audit):
    request = _request()
    request.forward.positive_current_candidate = False

    with pytest.raises(ValueError, match="positive_current_candidate"):
        _run(request)
    assert request.forward.calls == []
