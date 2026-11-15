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
    """Deprecated: Historical empirical baseline environment has been removed from AlphaLIB."""

    def __init__(self, *args, **kwargs):
        raise RuntimeError(
            "BaselineBatteryChargingEnv containing empirical heuristic degradation formulas "
            "has been completely removed from AlphaLIB. Please use LifecycleBatteryChargingEnv."
        )


class LifecycleBatteryChargingEnv(gym.Env):
    """AlphaLIB Closed-Loop Digital Twin Reinforcement Learning Environment.

    Implements the lifecycle CMDP specification defined by the repository `AGENTS.md` and `README.md`:
    - Action: Complete 0% -> 100% charging protocol [C1, C2, C3, C4].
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
            n_particles=int(self.config["twin"].get("n_particles", 256)),
            observation_noise=self.config["twin"].get("observation_noise"),
            uncertainty_scales=self.config["twin"].get("uncertainty_scales"),
            uncertainty_scales_version=self.config["twin"].get("uncertainty_scales_version"),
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
        values[-1] = float(self.twin.compute_uncertainty_score(std))
        return np.asarray(values, dtype=np.float32)

    def assimilate_real_observation(
        self,
        observation: dict[str, float],
        *,
        observation_source: str = "real_rpt",
        observation_std: dict[str, float] | None = None,
    ):
        """Assimilate a genuine RPT or real P2D anchor observation into the digital twin belief."""
        if self.belief is None:
            raise RuntimeError("Cannot assimilate observation before LifecycleBatteryChargingEnv.reset()")
        self.belief = self.twin.update(
            self.belief,
            observation,
            observation_source=observation_source,
            observation_std=observation_std,
        )
        return self.belief

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        initial = self._initial_state()
        self.belief = self.twin.initialize(initial_mean=initial, initial_std=self.config["twin"].get("initial_std", {}))
        self.episode_context = self.twin.sample_episode_context(self.belief)
        self.episode_context["ambient_temperature_k"] = float(
            self.config.get("ambient_temperature_k", initial["temperature_k"])
        )
        self.current_step = 0
        self.history = []

        initial_priv = PrivilegedObservations(
            negative_electrode_potential_v=0.0,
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
        pre_action_state = LifecycleState.from_dict(self.belief.mean)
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
            transition.diagnostics["voltage_proxy_v"] = self.safety_shield.v_proxy_nominal

        # Extract 6-dimensional privileged observation directly from physics model output
        if getattr(transition, "priv_obs", None) is not None:
            priv_obj = PrivilegedObservations.from_dict(transition.priv_obs)
        else:
            raise RuntimeError(
                "Transition model did not provide micro-physical privileged observations. "
                "AlphaLIB requires data-driven transition models with full 21-channel physics outputs."
            )
        self._current_priv_obs = np.asarray(priv_obj.to_array(), dtype=np.float32)

        # Surrogate rollout only propagates twin uncertainty via predict(); never assimilate surrogate outputs as real RPT observations.
        self.belief = self.twin.predict(
            self.belief,
            proposed_next_mean=transition.next_state,
            proposed_next_std=transition.uncertainty,
        )
        self.current_step += 1

        obs = self._state_to_obs(self.belief.mean, self.belief.std)

        # Multi-objective physical utility reward:
        # 1. Capacity degradation penalty (normalized around nominal single-step loss 0.010% SOH)
        life_deg = float(transition.risks.get("life_damage", 0.0))
        deg_norm = life_deg / 0.010

        # 2. Charging time penalty (encouraging faster charge, normalized around 1.20h)
        t_charge = float(transition.diagnostics.get("charging_time", 1.5))
        time_norm = t_charge / 1.20

        # 3. Thermal strain penalty (penalize peak temperatures exceeding 313.15 K / 40°C)
        t_max = float(transition.diagnostics.get("t_max_k", 298.15))
        thermal_pen = max(0.0, (t_max - 313.15) / 5.0)

        # Balanced composite utility reward
        reward = float(-(1.0 * deg_norm + 0.6 * time_norm + 0.3 * thermal_pen))

        terminated = bool(self.belief.mean["soh"] <= self.eol_soh_pct)
        truncated = bool(self.current_step >= self.max_steps)

        sample = build_episode_step_sample(
            state=pre_action_state,
            action=LifecycleAction.from_array(safe_action),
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
