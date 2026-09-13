from pathlib import Path
import numpy as np
import pytest

from lifecycle.contracts import LifecycleAction, LifecycleState
from transition_model.model import ProbabilisticTransitionModel


def test_transition_model_raises_error_when_unfitted():
    model = ProbabilisticTransitionModel(
        {
            "backend": "analytical",
            "soc_intervals": [0.2, 0.2, 0.2, 0.2],
        }
    )
    state = {
        "soh": 100.0,
        "resistance_ohm": 0.03,
        "temperature_k": 298.15,
        "throughput_ah": 0.0,
    }
    action = np.array([1.0, 0.8, 0.5, 0.4], dtype=float)

    with pytest.raises(RuntimeError, match="Analytical empirical fallback has been completely removed"):
        model.step(state=state, action=action)


def test_transition_model_outputs_next_state_risk_and_priv_obs():
    physics_npz = Path("results/transition_data/oxford_transitions_physics.npz")
    raw = np.load(physics_npz)
    data_arrays = {k: raw[k][:30] for k in raw.files}

    model = ProbabilisticTransitionModel(
        {
            "backend": "surrogate",
            "soc_intervals": [0.2, 0.2, 0.2, 0.2],
            "base_uncertainty": {"soh": 0.2},
        }
    )
    model.fit(data_arrays)
    assert model.is_fitted is True

    state = {
        "soh": 100.0,
        "resistance_ohm": 0.03,
        "temperature_k": 298.15,
        "throughput_ah": 0.0,
        "lli_pct": 0.0,
        "lam_ne_pct": 0.0,
        "lam_pe_pct": 0.0,
    }
    action = np.array([2.0, 1.8, 1.5, 1.0], dtype=float)

    out = model.step(state=state, action=action, context={"soh": 99.5})

    assert out.next_state["soh"] <= 100.0
    assert 0.0 <= out.risks["plating_risk"] <= 1.0
    assert "soh" in out.uncertainty
    assert out.priv_obs is not None
    assert "eta_plating" in out.priv_obs
    assert "delta_l_sei" in out.priv_obs


def test_transition_model_step_contract():
    physics_npz = Path("results/transition_data/oxford_transitions_physics.npz")
    raw = np.load(physics_npz)
    data_arrays = {k: raw[k][:30] for k in raw.files}

    model = ProbabilisticTransitionModel(
        {
            "backend": "surrogate",
            "soc_intervals": [0.2, 0.2, 0.2, 0.2],
            "base_uncertainty": {"soh": 0.2},
        }
    )
    model.fit(data_arrays)

    state = LifecycleState(soh=95.0, resistance_ohm=0.035, temperature_k=300.0, throughput_ah=100.0)
    action = LifecycleAction(c_rate_1=2.0, c_rate_2=1.8, c_rate_3=1.5, c_rate_4=1.0)

    out = model.step_contract(state=state, action=action)
    assert out.next_state["soh"] <= 95.5
    assert out.diagnostics["i_cut_a"] == 0.15
    assert "life_damage" in out.risks
    assert out.priv_obs is not None
    assert len(out.priv_obs) == 6
