from __future__ import annotations

import json
import math

import numpy as np
import pytest

from cccv_simulation.anode_overhang import (
    AnodeOverhangParameters,
    AnodeOverhangProjectionInfeasible,
    AnodeOverhangState,
    _linear_input_update,
    integrate_overhang_trajectory,
    project_negative_concentration,
)


def _parameters(*, capacity_fraction=0.05, tau_s=10.0):
    return AnodeOverhangParameters(
        capacity_fraction=capacity_fraction,
        tau_s=tau_s,
        reference_active_volume_m3=2e-6,
        c_n_max_mol_m3=30000.0,
    )


def test_exact_piecewise_linear_exponential_integration_constant_and_ramp():
    params = _parameters(tau_s=10.0)
    initial = AnodeOverhangState.from_stoichiometry(0.2, params)
    constant, constant_metrics = integrate_overhang_trajectory(
        [0.0, 10.0], [0.8, 0.8], parameters=params, initial_state=initial
    )
    assert constant.stoichiometry == pytest.approx(0.8 + (0.2 - 0.8) * math.exp(-1.0))
    assert constant_metrics["theta_n_mean"] == pytest.approx(0.8)

    ramp, ramp_metrics = integrate_overhang_trajectory(
        [0.0, 10.0], [0.0, 1.0],
        parameters=params,
        initial_state=AnodeOverhangState.from_stoichiometry(0.0, params),
    )
    assert ramp.stoichiometry == pytest.approx(math.exp(-1.0), rel=1e-14, abs=1e-15)
    assert ramp_metrics["theta_n_mean"] == pytest.approx(0.5)
    assert ramp_metrics["theta_eff"] == pytest.approx(
        math.exp(-1.0) / (1.0 - math.exp(-1.0))
    )


def test_small_dt_over_tau_uses_stable_series():
    actual = _linear_input_update(0.0, 0.25, 0.75, 1e-9, 1.0)
    expected = 5e-10 - (0.25 / 2.0 + 0.5 / 6.0) * 1e-18
    assert actual == pytest.approx(expected, rel=1e-15, abs=0.0)


def test_long_dt_over_tau_saturates_to_constant_input():
    actual = _linear_input_update(0.1, 0.9, 0.9, 1000.0, 10.0)
    assert actual == pytest.approx(0.9, rel=0.0, abs=1e-15)


@pytest.mark.parametrize(
    ("concentration", "delta"),
    [
        (np.array([100.0, 200.0]), -5.0),
        (np.array([100.0, 29900.0]), 1.0),
    ],
)
def test_projection_rejects_out_of_bounds_without_clipping(concentration, delta):
    with pytest.raises(AnodeOverhangProjectionInfeasible):
        project_negative_concentration(
            concentration,
            delta_overhang_lithium_mol=delta,
            accessible_solid_volume_m3=1e-4,
            c_n_max_mol_m3=30000.0,
        )
    assert np.array_equal(concentration, np.array(concentration, copy=True))


def test_conservative_uniform_shift_has_sub_picomole_residual():
    volume = 2.5e-4
    concentration = np.array([[12000.0, 13000.0], [14000.0, 16000.0]])
    delta = 3.7e-4
    projected, shift = project_negative_concentration(
        concentration,
        delta_overhang_lithium_mol=delta,
        accessible_solid_volume_m3=volume,
        c_n_max_mol_m3=30000.0,
    )
    before = volume * float(np.mean(concentration))
    after = volume * float(np.mean(projected))
    assert shift == pytest.approx(-delta / volume)
    assert abs(after - before + delta) < 1e-12


def test_state_capacity_invariant_is_checked_against_parameters():
    params = _parameters()
    invalid = AnodeOverhangState(
        stoichiometry=0.2,
        lithium_mol=params.capacity_mol * 0.2 + 2e-15,
    )
    with pytest.raises(ValueError, match="does not match"):
        invalid.validate(params)


def _checkpoint_payload(overhang=None):
    payload = {
        "cell_id": 8,
        "rpt_cycle": 400,
        "batch": {"kind": "full_charge", "cell_id": 8},
        "provenance": {"completed_event": "rpt400_two_mode_protocol_complete"},
        "solution": {"native": "solution"},
        "boundary": {"native": "boundary"},
        "handoff": {"native": "handoff"},
        "mechanical_lam_increment_mol": 0.0,
        "model_time_s": 12.0,
        "seven_d_log10_values": [0.0] * 7,
        "sei_reference_thickness_m": 5e-9,
    }
    if overhang is not None:
        payload["anode_overhang"] = overhang
    return payload


def test_endpoint_checkpoint_omits_none_and_round_trips_overhang(tmp_path):
    from cccv_simulation.endpoint_state import load_endpoint_checkpoint, save_endpoint_checkpoint

    plain_dir = tmp_path / "plain"
    plain_path = save_endpoint_checkpoint(plain_dir, _checkpoint_payload())
    plain_json = json.loads(plain_path.read_text(encoding="utf-8"))
    assert "anode_overhang" not in plain_json
    assert load_endpoint_checkpoint(plain_path).anode_overhang is None

    params = _parameters()
    state = AnodeOverhangState.from_stoichiometry(0.37, params)
    enabled_dir = tmp_path / "enabled"
    enabled_path = save_endpoint_checkpoint(
        enabled_dir,
        _checkpoint_payload(state),
    )
    enabled_json = json.loads(enabled_path.read_text(encoding="utf-8"))
    assert enabled_json["anode_overhang"] == state.to_dict()
    restored = load_endpoint_checkpoint(enabled_path).anode_overhang
    assert restored == state
    restored.validate(params)


def _bare_engine(state):
    from cccv_simulation.cccv_engine import JouleMj1CCCVEngine

    engine = object.__new__(JouleMj1CCCVEngine)
    engine._state = object()
    engine._state_provenance = {
        "cell_id": 8,
        "completed_cycle": 400,
        "rpt_cycle": 400,
        "completed_event": "rpt400_two_mode_protocol_complete",
        "full_rpt_protocol_complete": True,
        "next_m_cycle": 401,
        "state_kind": "pybamm_solution",
        "scope": "counterfactual_simulated",
        "protocol_mode": "counterfactual_cccv",
        "is_counterfactual": True,
    }
    engine._trajectory = []
    engine.seven_d_source = {}
    engine._counterfactual_action_history = []
    engine._counterfactual_planned_actions = []
    engine.counterfactual_protocol_code = None
    engine._terminal = False
    engine._starting_rpt_cycle = 400
    engine._model_time_s = 12.0
    engine.boundary = object()
    engine._pending_handoff = object()
    engine.mechanical_lam_increment_mol = 1e-8
    engine.anode_overhang_params = _parameters()
    engine.anode_overhang_state = state
    engine.protocol_history = "DMMHD"
    return engine


def test_counterfactual_fork_and_failed_cycle_rollback_isolate_overhang_state():
    state = AnodeOverhangState.from_stoichiometry(0.2, _parameters())
    engine = _bare_engine(state)
    branch = engine.fork_counterfactual(protocol_code="D")
    assert branch.anode_overhang_state == state
    branch.anode_overhang_state = AnodeOverhangState.from_stoichiometry(0.4, _parameters())
    assert engine.anode_overhang_state == state

    class FailedForward:
        def run_coupled_m_cycle(self, **_kwargs):
            raise RuntimeError("synthetic solver failure")

    engine._make_forward = lambda: FailedForward()
    result = engine.run_cycle(401, explicit_protocol_code="D")
    assert result["accepted_for_continuation"] is False
    assert engine.anode_overhang_state == state
    assert engine.anode_overhang_params == _parameters()
    assert engine._snapshot().anode_overhang_state == state
