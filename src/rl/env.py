import json
import numpy as np
import gymnasium as gym
from gymnasium import spaces

class BatteryChargingEnv(gym.Env):
    metadata = {"render_modes": ["human"]}
    
    def __init__(self, config_path):
        super().__init__()
        with open(config_path, "r") as f:
            self.config = json.load(f)
            
        self.soc_boundaries = self.config["soc_boundaries"]
        self.min_c_rates = np.array(self.config["min_c_rates"], dtype=np.float32)
        self.max_c_rates = np.array(self.config["max_c_rates"], dtype=np.float32)
        self.time_weight = self.config["weights"]["time_weight"]
        self.degradation_weight = self.config["weights"]["degradation_weight"]
        
        # Action space: 3 continuous C-rates matching stages [0-40%, 40-70%, 70-80%]
        self.action_space = spaces.Box(
            low=self.min_c_rates,
            high=self.max_c_rates,
            dtype=np.float32
        )
        
        # Observation space: [SOC, SOH, Resistance [Ohm], Temperature [K], CumulativeThroughput [Ah]]
        lows = np.array([0.0, 0.0, 0.0, 200.0, 0.0], dtype=np.float32)
        highs = np.array([1.0, 1.0, 1.0, 400.0, 10000.0], dtype=np.float32)
        self.observation_space = spaces.Box(low=lows, high=highs, dtype=np.float32)
        
        self.reset()
        
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.soc = 0.0
        self.soh = 1.0
        self.resistance = 0.03
        self.temperature = 298.15
        self.cumulative_throughput = 0.0
        
        obs = self._get_obs()
        return obs, {}
        
    def _get_obs(self):
        return np.array([
            self.soc,
            self.soh,
            self.resistance,
            self.temperature,
            self.cumulative_throughput
        ], dtype=np.float32)
        
    def step(self, action):
        # Clip action to valid range
        action = np.clip(action, self.min_c_rates, self.max_c_rates)
        
        # Stage SOC intervals: 0 to 0.4, 0.4 to 0.7, 0.7 to 0.8
        intervals = [0.4, 0.3, 0.1]
        
        # 1. Charging time (hours)
        charging_time = sum(delta_soc / c_rate for delta_soc, c_rate in zip(intervals, action))
        
        # 2. Temperature rise (approx. proportional to average square of C-rate)
        avg_c_squared = np.mean(action ** 2)
        temp_rise = 15.0 * avg_c_squared
        self.temperature = 298.15 + temp_rise
        
        # 3. Degradation (SOH loss per cycle)
        soh_loss = 1e-4 * (1.0 + 0.5 * avg_c_squared) * (1.0 + 0.1 * (self.temperature - 298.15))
        self.soh = float(max(0.0, self.soh - soh_loss))
        
        # 4. Resistance growth
        res_growth = 1e-5 * (1.0 + 0.8 * avg_c_squared)
        self.resistance = float(min(1.0, self.resistance + res_growth))
        
        # 5. Cumulative throughput
        self.cumulative_throughput += 4.0
        
        # Set SOC to 80% (0.8) at the end of the charging event
        self.soc = 0.8
        
        # Reward: penalize time and SOH degradation
        reward = - (self.time_weight * charging_time + self.degradation_weight * soh_loss)
        
        # Terminate when SOH drops below 80%
        terminated = bool(self.soh < 0.8)
        truncated = False
        
        obs = self._get_obs()
        
        # Reset SOC for next cycle in transition (if not terminated)
        if not terminated:
            self.soc = 0.0
            
        return obs, float(reward), terminated, truncated, {}
