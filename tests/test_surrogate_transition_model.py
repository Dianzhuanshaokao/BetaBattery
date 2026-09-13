import tempfile
from pathlib import Path
import numpy as np
import pytest

from degradation.data_factory import TransitionDatasetFactory
from lifecycle.contracts import LifecycleAction, LifecycleState
from transition_model.model import ProbabilisticTransitionModel


def test_surrogate_transition_model_fit_save_load_predict():
    # 1. Load real physics transition data slice
    physics_npz = Path(__file__).resolve().parents[1] / "results/transition_data/oxford_transitions_physics.npz"
    raw = np.load(physics_npz)
    data_arrays = {k: raw[k][:25] for k in raw.files}

    # 2. Instantiate model with surrogate backend
    model = ProbabilisticTransitionModel(
        config={
            "backend": "surrogate",
            "soc_intervals": [0.2, 0.2, 0.2, 0.2],
            "base_uncertainty": {"soh": 0.15},
        }
    )

    # 3. Fit model on dataset
    model.fit(data_arrays)
    assert model.is_fitted is True

    # 4. Predict single step
    state = LifecycleState(soh=95.0, resistance_ohm=0.035, temperature_k=300.0, throughput_ah=100.0)
    action = LifecycleAction(c_rate_1=1.5, c_rate_2=1.0, c_rate_3=0.5, c_rate_4=0.4)

    out = model.step_contract(state=state, action=action)
    assert isinstance(out.next_state["soh"], float)
    assert out.next_state["soh"] < 95.5
    assert "life_damage" in out.risks
    assert "charging_time" in out.diagnostics
    assert "soh" in out.uncertainty

    # 5. Save and reload weights
    with tempfile.TemporaryDirectory() as tmpdir:
        weights_path = Path(tmpdir) / "transition_surrogate.npz"
        model.save_weights(weights_path)
        assert weights_path.exists()

        new_model = ProbabilisticTransitionModel(
            config={
                "backend": "surrogate",
                "weights_path": str(weights_path),
            }
        )
        assert new_model.is_fitted is True

        new_out = new_model.step_contract(state=state, action=action)
        assert np.isclose(new_out.next_state["soh"], out.next_state["soh"], atol=1e-3)
