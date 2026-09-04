import numpy as np

from rl.env import LifecycleBatteryChargingEnv


def test_lifecycle_env_step_returns_constraint_channels():
    env = LifecycleBatteryChargingEnv(config_path="configs/rl_lifecycle_config.json")
    obs, _ = env.reset()
    assert len(obs) == 10

    action = np.array([1.2, 1.0, 0.8, 0.05], dtype=np.float32)
    next_obs, reward, terminated, truncated, info = env.step(action)

    assert len(next_obs) == 10
    assert isinstance(reward, float)
    assert isinstance(terminated, bool)
    assert isinstance(truncated, bool)
    assert "constraints" in info
    assert "safe_action" in info
