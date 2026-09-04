import numpy as np

from transition_model.model import ProbabilisticTransitionModel


def test_transition_model_outputs_next_state_risk_uncertainty():
    model = ProbabilisticTransitionModel(
        {
            "soc_intervals": [0.4, 0.3, 0.3],
            "base_uncertainty": {"soh": 0.2},
        }
    )
    state = {
        "soh": 100.0,
        "resistance_ohm": 0.03,
        "temperature_k": 298.15,
        "throughput_ah": 0.0,
        "lli_pct": 0.0,
        "lam_ne_pct": 0.0,
        "lam_pe_pct": 0.0,
    }
    action = np.array([1.0, 0.8, 0.5, 0.05], dtype=float)

    out = model.step(state=state, action=action, context={"soh": 99.5})

    assert out.next_state["soh"] < 100.0
    assert 0.0 <= out.risks["plating_risk"] <= 1.0
    assert "soh" in out.uncertainty
