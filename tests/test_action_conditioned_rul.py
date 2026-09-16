from pathlib import Path
import numpy as np
import pytest
import torch

from rul_prediction.models import ActionConditionedRULPredictor, NeuralRULPredictorHead


def test_action_conditioned_rul_predictor_legacy_fit_predict():
    rng = np.random.default_rng(0)
    state = rng.normal(size=(64, 10))
    action = rng.uniform(low=[0.5, 0.5, 0.5, 0.4], high=[2.0, 1.5, 1.0, 0.8], size=(64, 4))
    y = 600 - 40 * action[:, 0] - 20 * action[:, 1] + 10 * state[:, 0]

    predictor = ActionConditionedRULPredictor(n_estimators=120, random_state=0)
    predictor.fit(state, action, y)

    mean, std = predictor.predict(state[:4], action[:4])
    assert mean.shape == (4,)
    assert std.shape == (4,)
    assert np.all(std > 0)
    assert np.all(mean > 0)


def test_action_conditioned_rul_predictor_actor_mode_14dim(tmp_path: Path):
    """Test 14-dim Actor input mode: 10 macro states + 4 actions."""
    rng = np.random.default_rng(42)
    n_samples = 100
    state_10 = rng.uniform(low=[80.0, 0.02, 295.0, 0.0, 0.0, 0.0, 0.0, -0.1, 0.0, 0.0],
                           high=[100.0, 0.08, 315.0, 500.0, 15.0, 10.0, 10.0, 0.0, 0.01, 0.2],
                           size=(n_samples, 10))
    action_3 = rng.uniform(low=[0.5, 0.5, 0.5, 0.4], high=[2.5, 2.0, 1.5, 1.0], size=(n_samples, 4))

    # Realistic lifetime: higher C-rate and higher degradation reduces RUL
    y_cycles = 1500.0 - 200.0 * action_3[:, 0] - 150.0 * action_3[:, 1] - 8.0 * (100.0 - state_10[:, 0])
    y_cycles = np.maximum(y_cycles, 50.0)

    predictor = ActionConditionedRULPredictor(
        n_estimators=80,
        random_state=42,
        target_transform="log10",
        input_dim=14,
    )
    predictor.fit(state_10, action_3, y_cycles)

    # Test prediction
    test_s = state_10[:5]
    test_a = action_3[:5]
    mean, std = predictor.predict(test_s, test_a)
    assert mean.shape == (5,)
    assert std.shape == (5,)
    assert np.all(mean > 0)
    assert np.all(std > 0)

    # Test serialization
    save_path = tmp_path / "rul_actor_model.joblib"
    predictor.save(save_path)
    loaded = ActionConditionedRULPredictor.load(save_path)
    loaded_mean, loaded_std = loaded.predict(test_s, test_a)
    np.testing.assert_allclose(mean, loaded_mean, rtol=1e-5)
    np.testing.assert_allclose(std, loaded_std, rtol=1e-5)


def test_action_conditioned_rul_predictor_critic_mode_20dim():
    """Test 20-dim Critic privileged input mode: 10 macro states + 6 privileged observations + 4 actions."""
    rng = np.random.default_rng(123)
    n_samples = 120
    state_10 = rng.uniform(low=80.0, high=100.0, size=(n_samples, 10))
    priv_6 = rng.uniform(low=-0.05, high=0.1, size=(n_samples, 6))
    action_3 = rng.uniform(low=0.5, high=2.5, size=(n_samples, 4))

    y_cycles = 1200.0 - 150.0 * action_3[:, 0] + 500.0 * np.minimum(0.0, priv_6[:, 0])  # plating penalty
    y_cycles = np.maximum(y_cycles, 20.0)

    predictor = ActionConditionedRULPredictor(
        n_estimators=80,
        random_state=123,
        target_transform="log10",
        input_dim=20,
    )
    predictor.fit(state_10, action_3, y_cycles, priv_obs_features=priv_6)

    mean, std = predictor.predict(state_10[:3], action_3[:3], priv_obs_features=priv_6[:3])
    assert mean.shape == (3,)
    assert std.shape == (3,)
    assert np.all(mean > 0)
    assert np.all(std > 0)


def test_neural_rul_predictor_head_forward_and_loss():
    # Test 14-dim neural head
    head_actor = NeuralRULPredictorHead(input_dim=14, hidden_dim=64, target_transform="log10")
    x = torch.randn(16, 14)
    y = torch.randint(100, 1500, (16, 1)).float()

    mean, std = head_actor(x)
    assert mean.shape == (16, 1)
    assert std.shape == (16, 1)
    assert torch.all(std > 0)

    loss = head_actor.compute_nll_loss(x, y)
    assert loss.dim() == 0
    assert not torch.isnan(loss)

    cycles_mean, cycles_std = head_actor.predict_cycles(x)
    assert torch.all(cycles_mean > 0)
    assert torch.all(cycles_std > 0)

    # Test 20-dim neural head
    head_critic = NeuralRULPredictorHead(input_dim=20, hidden_dim=64, target_transform="linear")
    x19 = torch.randn(8, 20)
    y19 = torch.randint(100, 1500, (8, 1)).float()
    loss19 = head_critic.compute_nll_loss(x19, y19)
    assert not torch.isnan(loss19)
