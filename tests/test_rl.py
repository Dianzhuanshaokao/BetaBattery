import pytest
import gymnasium as gym
import numpy as np

from rl.env import BatteryChargingEnv, BaselineBatteryChargingEnv, LifecycleBatteryChargingEnv


def test_deprecated_baseline_env_raises_error():
    with pytest.raises(RuntimeError, match="empirical heuristic degradation formulas has been completely removed"):
        BaselineBatteryChargingEnv("configs/rl_config.json")
    with pytest.raises(RuntimeError, match="empirical heuristic degradation formulas has been completely removed"):
        BatteryChargingEnv("configs/rl_config.json")


def test_lifecycle_battery_env_gym_interface():
    config_path = "configs/rl_lifecycle_config.json"
    env = LifecycleBatteryChargingEnv(config_path=config_path)
    
    obs, info = env.reset()
    assert len(obs) == 10  # [soh, R, T, throughput, lli, lam_ne, lam_pe, soh_trend, R_trend, uncertainty]
    assert env.observation_space.contains(obs)
    
    # Action: 4 continuous C-rates for MSCC [0-20%, 20-40%, 40-60%, 60-80%]
    action = np.array([2.0, 1.8, 1.5, 1.0], dtype=np.float32)
    assert env.action_space.contains(action)
    
    next_obs, reward, terminated, truncated, info = env.step(action)
    assert len(next_obs) == 10
    assert isinstance(reward, float)
    assert isinstance(terminated, bool)
    assert isinstance(truncated, bool)
    assert "priv_obs" in info
    assert len(info["priv_obs"]) == 6
