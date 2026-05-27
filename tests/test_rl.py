import pytest
import gymnasium as gym
import numpy as np
from rl.env import BatteryChargingEnv

def test_battery_env_gym_interface():
    config_path = "configs/rl_config.json"
    env = BatteryChargingEnv(config_path=config_path)
    
    obs, info = env.reset()
    assert len(obs) == 5  # [SOC, SOH, Resistance, Temperature, CumulativeThroughput]
    assert env.observation_space.contains(obs)
    
    # Action: continuous C-rates for 3 SOC stages [0-40%, 40-70%, 70-80%]
    action = np.array([1.5, 1.0, 0.5], dtype=np.float32)
    assert env.action_space.contains(action)
    
    next_obs, reward, terminated, truncated, info = env.step(action)
    assert len(next_obs) == 5
    assert isinstance(reward, float)
    assert isinstance(terminated, bool)
    assert isinstance(truncated, bool)
