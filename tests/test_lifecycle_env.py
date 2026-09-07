import numpy as np

from rl.env import LifecycleBatteryChargingEnv


def test_lifecycle_env_step_returns_constraint_channels():
    env = LifecycleBatteryChargingEnv(config_path="configs/rl_lifecycle_config.json")
    obs, _ = env.reset()
    assert len(obs) == 10

    action = np.array([1.2, 1.0, 0.8], dtype=np.float32)
    next_obs, reward, terminated, truncated, info = env.step(action)

    assert len(next_obs) == 10
    assert isinstance(reward, float)
    assert isinstance(terminated, bool)
    assert isinstance(truncated, bool)
    assert "constraints" in info
    assert "safe_action" in info


def test_lifecycle_env_with_fitted_surrogate_transition_model(tmp_path):
    import json
    from degradation.data_factory import TransitionDatasetFactory

    # 1. Fit a surrogate model and save weights
    factory = TransitionDatasetFactory(use_mock=True)
    dataset = factory.generate_random_dataset(n_samples=20, seed=42)
    arrays = factory.dataset_to_arrays(dataset)

    from transition_model.model import ProbabilisticTransitionModel
    model = ProbabilisticTransitionModel({"backend": "surrogate"})
    model.fit(arrays)
    weights_path = tmp_path / "surrogate_weights.npz"
    model.save_weights(weights_path)

    # 2. Load env config and inject surrogate weights path
    with open("configs/rl_lifecycle_config.json") as f:
        cfg = json.load(f)
    cfg["transition_model"]["backend"] = "surrogate"
    cfg["transition_model"]["weights_path"] = str(weights_path)
    custom_cfg_path = tmp_path / "custom_rl_config.json"
    with open(custom_cfg_path, "w") as f:
        json.dump(cfg, f)

    # 3. Step env
    env = LifecycleBatteryChargingEnv(config_path=str(custom_cfg_path))
    obs, _ = env.reset()
    assert len(obs) == 10
    action = np.array([1.5, 1.0, 0.5], dtype=np.float32)
    next_obs, reward, terminated, truncated, info = env.step(action)
    assert len(next_obs) == 10
    assert next_obs[0] <= obs[0]

