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


def test_lifecycle_env_privileged_observations():
    from lifecycle.contracts import PrivilegedObservations

    env = LifecycleBatteryChargingEnv(config_path="configs/rl_lifecycle_config.json")
    obs, info = env.reset()

    assert hasattr(env, "privileged_observation_space")
    assert env.privileged_observation_space.shape == (6,)

    # Reset should expose privileged observations in info
    assert "priv_obs" in info
    assert isinstance(info["priv_obs"], np.ndarray)
    assert info["priv_obs"].shape == (6,)
    assert "privileged_observations" in info

    # Step should expose 6-dim privileged observations in info and history
    action = np.array([2.0, 1.5, 1.0], dtype=np.float32)
    next_obs, reward, terminated, truncated, step_info = env.step(action)

    assert "priv_obs" in step_info
    assert isinstance(step_info["priv_obs"], np.ndarray)
    assert step_info["priv_obs"].shape == (6,)
    assert "privileged_observations" in step_info
    assert isinstance(step_info["privileged_observations"], PrivilegedObservations)

    # Check contract fields
    priv_obj = step_info["privileged_observations"]
    assert hasattr(priv_obj, "eta_plating")
    assert hasattr(priv_obj, "delta_l_sei")
    assert hasattr(priv_obj, "cs_surf_ne")
    assert hasattr(priv_obj, "cs_surf_pe")
    assert hasattr(priv_obj, "delta_phi_e")
    assert hasattr(priv_obj, "delta_temp_core_surf")

    # Helper method
    curr_priv = env.get_privileged_observation()
    assert isinstance(curr_priv, np.ndarray)
    assert curr_priv.shape == (6,)
    assert np.allclose(curr_priv, step_info["priv_obs"])

    # Episode history contract
    assert len(env.history) > 0
    assert env.history[-1].privileged_obs is not None
    assert isinstance(env.history[-1].privileged_obs, PrivilegedObservations)


