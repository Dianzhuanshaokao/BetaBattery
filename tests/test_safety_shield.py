import time
import numpy as np
import pytest

from control.safety import SafetyShield, ConstraintReport
from transition_model.model import ProbabilisticTransitionModel


@pytest.fixture
def sample_config():
    return {
        "c_rate_min": [0.5, 0.5, 0.5, 0.4],
        "c_rate_max": [3.0, 2.5, 2.0, 1.5],
        "i_cut_fixed_a": 0.15,
        "soc_intervals": [0.2, 0.2, 0.2, 0.2],
        "tau_ref_hours": 0.9,
        "tau_epsilon_hours": 0.08,
        "temperature_limit_k": 318.15,
        "voltage_limit_v": 4.25,
        "plating_risk_limit": 0.20,
        "voltage_proxy_nominal_v": 4.2,
    }


class MockPhysicsTransitionModel:
    """Mock physics transition model for safety shield contract tests."""

    def __init__(self, soc_intervals=(0.2, 0.2, 0.2, 0.2)):
        self.soc_intervals = np.asarray(soc_intervals, dtype=float)

    def step(self, state, action, context=None):
        from transition_model.model import TransitionOutput
        c = np.asarray(action, dtype=float)
        charging_time = float(np.sum(self.soc_intervals / np.maximum(c, 1e-4)))
        t_k = float(state.get("temperature_k", 298.15) + 0.3 * np.sum(c**2))
        plating_risk = float(np.clip(0.06 * np.max(c), 0.0, 1.0))
        return TransitionOutput(
            next_state=dict(state),
            diagnostics={"charging_time": charging_time, "temperature_k": t_k, "voltage_proxy_v": 4.15},
            risks={"life_damage": 0.01, "plating_risk": plating_risk, "thermal_risk": 0.0},
            uncertainty={},
            priv_obs={
                "eta_plating": -0.05,
                "delta_l_sei": 1e-9,
                "cs_surf_ne": 12000.0,
                "cs_surf_pe": 22000.0,
                "delta_phi_e": 0.05,
                "delta_temp_core_surf": 0.0,
            },
        )


@pytest.fixture
def transition_model():
    return MockPhysicsTransitionModel()


def test_safety_shield_box_clipping(sample_config):
    shield = SafetyShield(sample_config)
    action = np.array([0.1, 4.5, -1.0, 2.0])
    clipped = shield.project_action(action)
    assert np.allclose(clipped, [0.5, 2.5, 0.5, 1.5])


def test_stage_1_time_deadline_alignment(sample_config, transition_model):
    shield = SafetyShield(sample_config)
    state = {"soh": 98.0, "resistance_ohm": 0.03, "temperature_k": 298.15, "throughput_ah": 50.0}
    context = {"soh": 98.0}

    # Low rates -> charging time too long (> 0.98h)
    slow_action = np.array([0.6, 0.6, 0.6, 0.5])
    aligned_action, report = shield.enforce(slow_action, transition_model, state, context)
    
    # Check that aligned action increased current to shorten charging time
    assert np.all(aligned_action >= slow_action)
    # Check time violation is reduced
    assert report.time_violation <= 0.05


def test_stage_2_bisection_safety_contraction(sample_config, transition_model):
    shield = SafetyShield(sample_config)
    # Extremely hot cell + high current -> severe temperature violation
    hot_state = {"soh": 90.0, "resistance_ohm": 0.05, "temperature_k": 317.0, "throughput_ah": 200.0}
    context = {"soh": 90.0}

    aggressive_action = np.array([3.0, 2.5, 2.0, 1.5])
    safe_action, report = shield.enforce(aggressive_action, transition_model, hot_state, context)

    # Action must be contracted downwards to prevent thermal runaway
    assert np.all(safe_action <= aggressive_action)
    assert report.temperature_violation <= 0.05
    assert report.plating_violation <= 0.05


def test_safety_shield_latency(sample_config, transition_model):
    shield = SafetyShield(sample_config)
    state = {"soh": 95.0, "resistance_ohm": 0.035, "temperature_k": 305.0, "throughput_ah": 100.0}
    context = {"soh": 95.0}
    action = np.array([2.5, 2.0, 1.5, 1.0])

    # Warmup
    shield.enforce(action, transition_model, state, context)

    start_time = time.perf_counter()
    n_iters = 50
    for _ in range(n_iters):
        shield.enforce(action, transition_model, state, context)
    elapsed = time.perf_counter() - start_time
    avg_latency_ms = (elapsed / n_iters) * 1000.0

    print(f"Average SafetyShield projection latency: {avg_latency_ms:.3f} ms")
    assert avg_latency_ms < 5.0, f"Latency {avg_latency_ms} ms exceeded 5 ms limit"
