import json
import numpy as np
import gymnasium as gym
from gymnasium import spaces

from control.safety import SafetyShield
from lifecycle.contracts import (
    ConstraintCosts,
    LifecycleAction,
    LifecycleState,
    PrivilegedObservations,
    TransitionRisks,
    UncertaintyBundle,
    build_episode_step_sample,
)
from transition_model.model import ProbabilisticTransitionModel
from twin.posterior import ResidualModel, TwinEstimator


class BaselineBatteryChargingEnv(gym.Env):
    """Historical baseline charging environment with heuristic empirical degradation formulas.

    .. deprecated::
        Retained as an empirical baseline for regression tests and benchmarking.
        For the closed-loop digital twin MVP described in
        `docs/comments_by_zhang/alphaLIB_digital_twin_rl_mvp.md`,
        use :class:`LifecycleBatteryChargingEnv`.
    """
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

        self.action_space = spaces.Box(
            low=self.min_c_rates,
            high=self.max_c_rates,
            dtype=np.float32,
        )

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
        return np.array(
            [
                self.soc,
                self.soh,
                self.resistance,
                self.temperature,
                self.cumulative_throughput,
            ],
            dtype=np.float32,
        )

    def step(self, action):
        action = np.clip(action, self.min_c_rates, self.max_c_rates)
        intervals = [0.4, 0.3, 0.1]
        charging_time = sum(delta_soc / c_rate for delta_soc, c_rate in zip(intervals, action))

        avg_c_squared = np.mean(action**2)
        temp_rise = 15.0 * avg_c_squared
        self.temperature = 298.15 + temp_rise

        soh_loss = 1e-4 * (1.0 + 0.5 * avg_c_squared) * (1.0 + 0.1 * (self.temperature - 298.15))
        self.soh = float(max(0.0, self.soh - soh_loss))

        res_growth = 1e-5 * (1.0 + 0.8 * avg_c_squared)
        self.resistance = float(min(1.0, self.resistance + res_growth))
        self.cumulative_throughput += 4.0
        self.soc = 0.8

        reward = -(self.time_weight * charging_time + self.degradation_weight * soh_loss)
        terminated = bool(self.soh < 0.8)
        truncated = False

        obs = self._get_obs()
        if not terminated:
            self.soc = 0.0

        return obs, float(reward), terminated, truncated, {}


class LifecycleBatteryChargingEnv(gym.Env):
    """AlphaLIB Closed-Loop Digital Twin Reinforcement Learning Environment.

    Implements the lifecycle CMDP specification from `docs/comments_by_zhang/alphaLIB_digital_twin_rl_mvp.md`:
    - Action: Complete 0% -> 100% charging protocol [C1, C2, C3, Icut].
    - Observation: 10-dimensional belief state [SOH, R, T, Throughput, LLI, LAM_NE, LAM_PE,
      SOH trend, R trend, uncertainty].
    - Transition & Twin: Action-conditioned probabilistic transition model combined with
      Kalman-filter twin posterior estimation and residual compensation.
    - Safety Shield: Runtime enforcement of charging deadline (|t - tau_ref| <= epsilon),
      maximum temperature, maximum voltage, and lithium plating risk.
    - Reward: Incremental life damage -d_life(t) with violations handled via safety shield.
    """
    metadata = {"render_modes": ["human"]}

    _state_keys = [
        "soh",
        "resistance_ohm",
        "temperature_k",
        "throughput_ah",
        "lli_pct",
        "lam_ne_pct",
        "lam_pe_pct",
        "soh_trend",
        "resistance_trend",
        "uncertainty_score",
    ]

    def __init__(self, config_path: str):
        super().__init__()
        with open(config_path, "r") as f:
            self.config = json.load(f)

        action_cfg = self.config["action"]
        self.action_space = spaces.Box(
            low=np.array(action_cfg["low"], dtype=np.float32),
            high=np.array(action_cfg["high"], dtype=np.float32),
            dtype=np.float32,
        )

        obs_cfg = self.config["observation"]
        self.observation_space = spaces.Box(
            low=np.array(obs_cfg["low"], dtype=np.float32),
            high=np.array(obs_cfg["high"], dtype=np.float32),
            dtype=np.float32,
        )

        self.privileged_observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(6,),
            dtype=np.float32,
        )

        self.max_steps = int(self.config.get("max_steps", 1000))
        self.eol_soh_pct = float(self.config.get("eol_soh_pct", 80.0))

        process_noise = self.config["twin"]["process_noise"]
        residual_model = None
        residual_bias_path = self.config["twin"].get("residual_bias_path")
        if residual_bias_path:
            import pathlib
            p = pathlib.Path(residual_bias_path)
            if p.exists():
                residual_model = ResidualModel.load_from_json(p)
        self.twin = TwinEstimator(
            feature_names=self._state_keys,
            process_noise=process_noise,
            posterior_std_floor=float(self.config["twin"].get("posterior_std_floor", 1e-4)),
            residual_model=residual_model,
            rng_seed=int(self.config["twin"].get("rng_seed", 0)),
        )
        self.transition_model = ProbabilisticTransitionModel(self.config["transition_model"])
        self.safety_shield = SafetyShield(self.config["constraints"])

        self.current_step = 0
        self.history: list = []
        self.belief = None
        self.episode_context = None
        self._current_priv_obs: np.ndarray | None = None
        self.reset()

    def _initial_state(self) -> dict[str, float]:
        return {
            "soh": 100.0,
            "resistance_ohm": 0.03,
            "temperature_k": 298.15,
            "throughput_ah": 0.0,
            "lli_pct": 0.0,
            "lam_ne_pct": 0.0,
            "lam_pe_pct": 0.0,
            "soh_trend": 0.0,
            "resistance_trend": 0.0,
            "uncertainty_score": 0.0,
        }

    def _state_to_obs(self, state: dict[str, float], std: dict[str, float]) -> np.ndarray:
        values = [float(state[k]) for k in self._state_keys]
        # expose an aggregate uncertainty in the last slot
        values[-1] = float(np.mean([std.get(k, 0.0) for k in self._state_keys]))
        return np.asarray(values, dtype=np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        initial = self._initial_state()
        self.belief = self.twin.initialize(initial_mean=initial, initial_std=self.config["twin"].get("initial_std", {}))
        self.episode_context = self.twin.sample_episode_context(self.belief)
        self.current_step = 0
        self.history = []

        initial_priv = PrivilegedObservations(
            eta_plating=0.0,
            delta_l_sei=0.0,
            cs_surf_ne=12000.0,
            cs_surf_pe=22000.0,
            delta_phi_e=0.0,
            delta_temp_core_surf=0.0,
        )
        self._current_priv_obs = np.asarray(initial_priv.to_array(), dtype=np.float32)

        info = {
            "priv_obs": self._current_priv_obs.copy(),
            "privileged_observations": initial_priv,
        }
        return self._state_to_obs(self.belief.mean, self.belief.std), info

    def get_privileged_observation(self) -> np.ndarray:
        """Return the current 6-dimensional micro-physical privileged observation vector."""
        if self._current_priv_obs is None:
            return np.zeros(6, dtype=np.float32)
        return self._current_priv_obs.copy()

    def step(self, action):
        action = np.asarray(action, dtype=float)
        safe_action, constraint_report = self.safety_shield.enforce(
            action=action,
            transition_model=self.transition_model,
            state=self.belief.mean,
            context=self.episode_context,
        )

        transition = self.transition_model.step(
            state=self.belief.mean,
            action=safe_action,
            context=self.episode_context,
        )
        if "temperature_k" not in transition.diagnostics:
            transition.diagnostics["temperature_k"] = transition.next_state["temperature_k"]
        if "voltage_proxy_v" not in transition.diagnostics:
            transition.diagnostics["voltage_proxy_v"] = min(4.25, 4.15 + 0.02 * float(np.max(safe_action[:3])))

        # Extract or construct 6-dimensional privileged observation
        if getattr(transition, "priv_obs", None) is not None:
            priv_obj = PrivilegedObservations.from_dict(transition.priv_obs)
        else:
            priv_obj = PrivilegedObservations(
                eta_plating=float(-0.05 * float(transition.risks.get("plating_risk", 0.0))),
                delta_l_sei=float(max(0.0, float(transition.risks.get("life_damage", 0.0))) * 1e-4),
                cs_surf_ne=float(24000.0 * min(1.0, 0.3 + 0.5 * (float(safe_action[0]) / 2.0))),
                cs_surf_pe=float(18000.0 * max(0.1, 0.8 - 0.5 * (float(safe_action[0]) / 2.0))),
                delta_phi_e=float(0.02 * float(np.mean(safe_action[:3]))),
                delta_temp_core_surf=float(max(0.0, (float(transition.diagnostics.get("temperature_k", 298.15)) - 298.15) * 0.1)),
            )
        self._current_priv_obs = np.asarray(priv_obj.to_array(), dtype=np.float32)

        prediction = self.twin.predict(self.belief, proposed_next_mean=transition.next_state)
        self.belief = self.twin.update(prediction, observation=transition.next_state)
        self.current_step += 1

        obs = self._state_to_obs(self.belief.mean, self.belief.std)
        reward = -float(transition.risks["life_damage"])

        terminated = bool(self.belief.mean["soh"] <= self.eol_soh_pct)
        truncated = bool(self.current_step >= self.max_steps)

        sample = build_episode_step_sample(
            state=LifecycleState(**prediction.mean),
            action=LifecycleAction(
                c_rate_1=float(safe_action[0]),
                c_rate_2=float(safe_action[1]),
                c_rate_3=float(safe_action[2]),
            ),
            next_state=LifecycleState(**self.belief.mean),
            constraints=ConstraintCosts(
                time_violation=float(constraint_report.time_violation),
                temperature_violation=float(constraint_report.temperature_violation),
                voltage_violation=float(constraint_report.voltage_violation),
                plating_violation=float(constraint_report.plating_violation),
            ),
            risks=TransitionRisks(
                life_damage=float(transition.risks["life_damage"]),
                plating_risk=float(transition.risks["plating_risk"]),
                thermal_risk=float(transition.risks["thermal_risk"]),
            ),
            uncertainty=UncertaintyBundle(
                next_state_std={k: float(self.belief.std[k]) for k in self._state_keys},
                risk_std={
                    "life_damage": float(transition.uncertainty.get("soh", 0.0)),
                    "plating_risk": float(transition.uncertainty.get("temperature_k", 0.0)),
                    "thermal_risk": float(transition.uncertainty.get("temperature_k", 0.0)),
                },
            ),
            labels={
                "rulrepeat_proxy": max(0.0, self.belief.mean["soh"] - self.eol_soh_pct),
                "charging_time_hours": float(transition.diagnostics["charging_time"]),
            },
            privileged_obs=priv_obj,
        )
        self.history.append(sample)

        info = {
            "safe_action": safe_action.astype(np.float32),
            "constraints": {
                "time": constraint_report.time_violation,
                "temperature": constraint_report.temperature_violation,
                "voltage": constraint_report.voltage_violation,
                "plating": constraint_report.plating_violation,
                "feasible": constraint_report.feasible,
            },
            "risks": transition.risks,
            "diagnostics": transition.diagnostics,
            "uncertainty": transition.uncertainty,
            "priv_obs": self._current_priv_obs.copy(),
            "privileged_observations": priv_obj,
        }

        return obs, reward, terminated, truncated, info


# Backward-compatible export for existing tests and baseline pipelines.
BatteryChargingEnv = BaselineBatteryChargingEnv
