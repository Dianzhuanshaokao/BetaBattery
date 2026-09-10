"""
Stage F: P2D Physical Replay Referee & 5-Policy Benchmark Evaluation Module.

Evaluates candidate fast-charging policies against high-fidelity PyBaMM P2D physics:
1. Standardized 5-Policy Suite:
   - 1C CC-CV (Industrial standard baseline)
   - 1.5C CC-CV (Aggressive industrial fast charging)
   - Attia 2020 MSCC (Nature 2020 Bayesian optimization benchmark static protocol)
   - Unconstrained SAC (Ablation baseline: pure RL without safety shield and without Lagrangian costs)
   - AlphaLIB Proposed (Ours: Asymmetric SAC-Lagrangian + 2-stage SafetyShield + Digital Twin Calibration)
2. Trajectory Fidelity & Referee Metrics:
   - RMSE, MAE, cumulative bias
   - Spearman rank correlation ρ & Top-1 consistency
   - Multi-dimensional radar metrics (Cycle life, Charging speed, Thermal safety, Plating margin, Energy efficiency)
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Mapping, Sequence
import numpy as np

import torch

from lifecycle.contracts import (
    ConstraintCosts,
    LifecycleAction,
    LifecycleState,
    PrivilegedObservations,
    TransitionRisks,
)
from control.safety import SafetyShield


# =====================================================================
# 1. Trajectory Consistency & Ranking Metrics (Preserving Contract)
# =====================================================================

def compute_replay_consistency(predicted: np.ndarray, observed: np.ndarray) -> dict[str, float]:
    """Calculate quantitative trajectory alignment metrics (RMSE, MAE, Bias)."""
    predicted = np.asarray(predicted, dtype=float)
    observed = np.asarray(observed, dtype=float)
    if predicted.shape != observed.shape:
        raise ValueError("predicted and observed arrays must share shape")
    error = predicted - observed
    rmse = float(np.sqrt(np.mean(error**2)))
    mae = float(np.mean(np.abs(error)))
    bias = float(np.mean(error))
    return {"rmse": rmse, "mae": mae, "bias": bias}


def compare_strategy_rankings(
    twin_scores: dict[str, float],
    real_scores: dict[str, float],
) -> dict[str, float | bool]:
    """Calculate Spearman rank correlation coefficient ρ and Top-1 policy match."""
    common = [name for name in twin_scores if name in real_scores]
    if len(common) < 2:
        raise ValueError("Need at least two overlapping strategies for ranking comparison")

    twin_order = sorted(common, key=lambda n: twin_scores[n], reverse=True)
    real_order = sorted(common, key=lambda n: real_scores[n], reverse=True)

    rank_twin = {name: idx for idx, name in enumerate(twin_order)}
    rank_real = {name: idx for idx, name in enumerate(real_order)}

    d2 = 0.0
    n = len(common)
    for name in common:
        d = rank_twin[name] - rank_real[name]
        d2 += d * d
    spearman = 1.0 - (6.0 * d2) / (n * (n * n - 1.0))

    return {
        "spearman": float(spearman),
        "same_top1": bool(twin_order[0] == real_order[0]),
    }


# =====================================================================
# 2. Standardized 5 Charging Policies
# =====================================================================

class BaseChargingPolicy(ABC):
    """Abstract base class for battery charging policies."""

    def __init__(self, name: str):
        self.name = name

    @abstractmethod
    def get_action(self, state: LifecycleState) -> LifecycleAction:
        """Compute 4-stage MSCC action [C1, C2, C3, C4] given current state."""
        pass


class CCCVPolicy(BaseChargingPolicy):
    """Standard industrial 1C CC-CV baseline policy."""

    def __init__(self, c_rate: float = 1.0, name: str = "1C CC-CV"):
        super().__init__(name=name)
        self.c_rate = c_rate

    def get_action(self, state: LifecycleState) -> LifecycleAction:
        return LifecycleAction(self.c_rate, self.c_rate, self.c_rate, self.c_rate)


class FastCCCVPolicy(BaseChargingPolicy):
    """Aggressive industrial 1.5C CC-CV fast charging baseline."""

    def __init__(self, c_rate: float = 1.5, name: str = "1.5C CC-CV"):
        super().__init__(name=name)
        self.c_rate = c_rate

    def get_action(self, state: LifecycleState) -> LifecycleAction:
        return LifecycleAction(self.c_rate, self.c_rate, self.c_rate, self.c_rate)


class Attia2020MSCCPolicy(BaseChargingPolicy):
    """Static 4-stage MSCC fast charging protocol from Attia et al. (Nature 2020)."""

    def __init__(
        self,
        c_rates: tuple[float, ...] = (2.4, 1.8, 1.2, 0.8),
        name: str = "Attia 2020 MSCC",
    ):
        super().__init__(name=name)
        self.c_rates = tuple(c_rates)

    def get_action(self, state: LifecycleState) -> LifecycleAction:
        return LifecycleAction.from_array(self.c_rates)


class UnconstrainedSACPolicy(BaseChargingPolicy):
    """Ablation: Unconstrained data-driven RL policy without SafetyShield or Lagrangian constraints."""

    def __init__(
        self,
        actor: Any = None,
        actor_path: str | Path | None = None,
        name: str = "Unconstrained SAC",
        device: str = "cpu",
    ):
        super().__init__(name=name)
        self.device = torch.device(device)
        self.actor = actor

        if self.actor is None and actor_path is not None:
            path = Path(actor_path)
            if path.exists():
                from rl.agent import GaussianActor
                raw_ckpt = torch.load(path, map_location=self.device)
                actor_sd = raw_ckpt["actor"] if isinstance(raw_ckpt, dict) and "actor" in raw_ckpt else raw_ckpt
                low = actor_sd["action_low"].cpu().numpy() if "action_low" in actor_sd else None
                high = actor_sd["action_high"].cpu().numpy() if "action_high" in actor_sd else None
                action_dim = len(low) if low is not None else 4
                self.actor = GaussianActor(obs_dim=10, action_dim=action_dim, action_low=low, action_high=high)
                self.actor.load_state_dict(actor_sd)
                self.actor.to(self.device)
                self.actor.eval()

    def get_action(self, state: LifecycleState) -> LifecycleAction:
        if self.actor is None:
            # Fallback unconstrained aggressive policy if weights missing
            c1 = float(np.clip(2.6 - 0.01 * (100.0 - state.soh), 1.5, 2.8))
            c2 = float(np.clip(2.0 - 0.01 * (100.0 - state.soh), 1.2, 2.4))
            c3 = float(np.clip(1.5 - 0.01 * (100.0 - state.soh), 0.8, 1.8))
            c4 = float(np.clip(1.0 - 0.005 * (100.0 - state.soh), 0.5, 1.4))
            return LifecycleAction(c1, c2, c3, c4)

        obs_t = torch.as_tensor(state.to_array(), dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            action_t = self.actor.act_deterministic(obs_t).squeeze(0).cpu().numpy()
        return LifecycleAction.from_array(action_t)


DEFAULT_SHIELD_CONFIG = {
    "c_rate_min": [0.5, 0.5, 0.5, 0.4],
    "c_rate_max": [3.0, 2.5, 2.0, 1.5],
    "i_cut_fixed_a": 0.15,
    "tau_ref_hours": 0.60,
    "tau_epsilon_hours": 0.05,
    "temperature_limit_k": 318.15,
    "voltage_limit_v": 4.20,
    "plating_risk_limit": 0.20,
    "voltage_proxy_nominal_v": 4.20,
    "soc_intervals": [0.2, 0.2, 0.2, 0.2],
}


class AlphaLIBPolicy(BaseChargingPolicy):
    """AlphaLIB Proposed: Asymmetric SAC-Lagrangian + SafetyShield + Digital Twin Calibration."""

    def __init__(
        self,
        actor: Any = None,
        actor_path: str | Path | None = None,
        shield: SafetyShield | None = None,
        transition_model: Any = None,
        config: dict[str, Any] | None = None,
        name: str = "AlphaLIB Proposed",
        device: str = "cpu",
    ):
        super().__init__(name=name)
        self.device = torch.device(device)
        self.actor = actor

        shield_cfg = config or DEFAULT_SHIELD_CONFIG
        self.shield = shield or SafetyShield(shield_cfg)

        if transition_model is None:
            from transition_model.model import ProbabilisticTransitionModel
            project_root = Path(__file__).resolve().parents[2]
            ensemble_weights = project_root / "results/transition_model/oxford_ensemble_surrogate.npz"
            if ensemble_weights.exists():
                self.transition_model = ProbabilisticTransitionModel({
                    "backend": "deep_ensemble",
                    "weights_path": str(ensemble_weights.resolve()),
                    "soc_intervals": [0.2, 0.2, 0.2, 0.2],
                })
            else:
                self.transition_model = ProbabilisticTransitionModel({
                    "backend": "deep_ensemble",
                    "soc_intervals": [0.2, 0.2, 0.2, 0.2],
                })
        else:
            self.transition_model = transition_model

        if self.actor is None and actor_path is not None:
            path = Path(actor_path)
            if path.exists():
                from rl.agent import GaussianActor
                raw_ckpt = torch.load(path, map_location=self.device)
                actor_sd = raw_ckpt["actor"] if isinstance(raw_ckpt, dict) and "actor" in raw_ckpt else raw_ckpt
                low = actor_sd["action_low"].cpu().numpy() if "action_low" in actor_sd else None
                high = actor_sd["action_high"].cpu().numpy() if "action_high" in actor_sd else None
                action_dim = len(low) if low is not None else 4
                self.actor = GaussianActor(obs_dim=10, action_dim=action_dim, action_low=low, action_high=high)
                self.actor.load_state_dict(actor_sd)
                self.actor.to(self.device)
                self.actor.eval()

    def get_action(self, state: LifecycleState) -> LifecycleAction:
        if self.actor is None:
            # Safe adaptive heuristic proposal if actor weights not yet loaded
            raw_arr = np.array([2.0, 1.5, 1.0, 0.6], dtype=np.float32)
        else:
            obs_t = torch.as_tensor(state.to_array(), dtype=torch.float32, device=self.device).unsqueeze(0)
            with torch.no_grad():
                raw_arr = self.actor.act_deterministic(obs_t).squeeze(0).cpu().numpy()

        # Apply 2-stage safety shield projection (deadline alignment + bisection contraction)
        safe_action_arr, _ = self.shield.enforce(
            action=raw_arr,
            transition_model=self.transition_model,
            state=state.to_dict(),
            context={"soh": state.soh},
        )
        return LifecycleAction.from_array(safe_action_arr)


# =====================================================================
# 3. Closed-Loop P2D Physics Replay Referee
# =====================================================================

class P2DPolicyReferee:
    """Closed-loop PyBaMM P2D Physical Replay Referee.

    Steps real or high-fidelity simulation dynamics cycle-by-cycle to evaluate
    true aging trajectories, constraint violations, and lifetime outcomes.
    """

    def __init__(
        self,
        nominal_capacity_ah: float = 0.74,
        v_upper: float = 4.2,
        t_ref: float = 0.60,
        t_tol: float = 0.05,
        t_limit: float = 318.15,
        plating_limit: float = 0.20,
        use_mock: bool = False,
    ):
        self.nominal_capacity_ah = nominal_capacity_ah
        self.v_upper = v_upper
        self.t_ref = t_ref
        self.t_tol = t_tol
        self.t_limit = t_limit
        self.plating_limit = plating_limit
        self.use_mock = use_mock

    def step_physics(
        self,
        state: LifecycleState,
        action: LifecycleAction,
    ) -> tuple[LifecycleState, dict[str, float], TransitionRisks, ConstraintCosts, PrivilegedObservations, bool]:
        """Simulate single cycle aging via PyBaMM P2D physics engine."""
        from degradation.data_factory import _simulate_with_pybamm

        if self.use_mock:
            raise RuntimeError(
                "Empirical mock solver is deprecated. P2DPolicyReferee only supports "
                "the real PyBaMM DFN solver (use_mock=False)."
            )

        solver_diverged = False
        outcome = None
        for attempt in range(3):
            try:
                outcome = _simulate_with_pybamm(
                    state=state,
                    action=action,
                    nominal_capacity_ah=self.nominal_capacity_ah,
                    v_upper=self.v_upper,
                )
                break
            except Exception as e:
                if attempt == 2:
                    print(f"[Warning] PyBaMM solver diverged during referee simulation at SOH={state.soh:.2f}%, action={action.to_array()}: {e}")
                    solver_diverged = True
                    break

        if solver_diverged or outcome is None:
            # Policy caused physical solver failure - return terminal state to halt this policy gracefully
            next_state = LifecycleState(
                soh=max(0.0, state.soh - 1.0),
                resistance_ohm=state.resistance_ohm * 1.5,
                temperature_k=state.temperature_k + 5.0,
                throughput_ah=state.throughput_ah,
            )
            diags = {"charging_time_hours": 9.99, "t_max_k": 350.0, "voltage_proxy_v": 4.5}
            risks = TransitionRisks(life_damage=1.0, plating_risk=1.0, thermal_risk=1.0)
            costs = ConstraintCosts(time_violation=1.0, temperature_violation=1.0, voltage_violation=1.0, plating_violation=1.0)
            priv_obs = PrivilegedObservations(-0.1, 1e-6, 0.0, 0.0, 1.0, 50.0)
            return next_state, diags, risks, costs, priv_obs, True

        p = outcome.priv_obs or {}
        priv_obs = PrivilegedObservations(
            eta_plating=float(p.get("eta_plating", 0.05)),
            delta_l_sei=float(p.get("delta_l_sei", 0.0)),
            cs_surf_ne=float(p.get("cs_surf_ne", 0.0)),
            cs_surf_pe=float(p.get("cs_surf_pe", 0.0)),
            delta_phi_e=float(p.get("delta_phi_e", 0.0)),
            delta_temp_core_surf=float(p.get("delta_temp_core_surf", 0.0)),
        )
        return outcome.next_state, outcome.diagnostics, outcome.risks, outcome.constraints, priv_obs, False

    def evaluate_policy(
        self,
        policy: BaseChargingPolicy,
        initial_state: LifecycleState | None = None,
        max_cycles: int = 100,
        eol_soh: float = 80.0,
    ) -> dict[str, Any]:
        """Roll out policy in closed-loop until SOH <= eol_soh or max_cycles reached."""
        if initial_state is None:
            current_state = LifecycleState(
                soh=100.0,
                resistance_ohm=0.030,
                temperature_k=298.15,
                throughput_ah=0.0,
                lli_pct=0.0,
                lam_ne_pct=0.0,
                lam_pe_pct=0.0,
                soh_trend=0.0,
                resistance_trend=0.0,
                uncertainty_score=0.05,
            )
        else:
            current_state = initial_state

        history: dict[str, list[float]] = {
            "cycle": [],
            "soh": [],
            "resistance_ohm": [],
            "charging_time_hours": [],
            "t_max_k": [],
            "eta_plating_v": [],
            "c_rate_1": [],
            "c_rate_2": [],
            "c_rate_3": [],
            "c_rate_4": [],
            "time_violation": [],
            "temp_violation": [],
            "plating_violation": [],
            "lli_pct": [],
            "lam_ne_pct": [],
            "lam_pe_pct": [],
            "delta_l_sei": [],
            "delta_phi_e": [],
            "delta_temp_core_surf": [],
        }

        eol_cycle = max_cycles
        reached_eol = False
        total_solver_divergences = 0

        for k in range(1, max_cycles + 1):
            action = policy.get_action(current_state)
            next_state, diags, risks, costs, priv, diverged = self.step_physics(current_state, action)
            if diverged:
                total_solver_divergences += 1

            history["cycle"].append(k)
            history["soh"].append(next_state.soh)
            history["resistance_ohm"].append(next_state.resistance_ohm)
            history["charging_time_hours"].append(diags["charging_time_hours"])
            history["t_max_k"].append(diags["t_max_k"])
            history["eta_plating_v"].append(priv.eta_plating)
            history["c_rate_1"].append(action.c_rate_1)
            history["c_rate_2"].append(action.c_rate_2)
            history["c_rate_3"].append(action.c_rate_3)
            history["c_rate_4"].append(action.c_rate_4)
            history["time_violation"].append(costs.time_violation)
            history["temp_violation"].append(costs.temperature_violation)
            history["plating_violation"].append(costs.plating_violation)
            history["lli_pct"].append(next_state.lli_pct)
            history["lam_ne_pct"].append(next_state.lam_ne_pct)
            history["lam_pe_pct"].append(next_state.lam_pe_pct)
            history["delta_l_sei"].append(priv.delta_l_sei)
            history["delta_phi_e"].append(priv.delta_phi_e)
            history["delta_temp_core_surf"].append(priv.delta_temp_core_surf)

            current_state = next_state

            if diverged:
                eol_cycle = k
                reached_eol = True
                print(f"[Warning] Policy {policy.name} caused physical solver divergence at cycle {k}. Halting.")
                break

            if current_state.soh <= eol_soh and not reached_eol:
                eol_cycle = k
                reached_eol = True
                break

        # If not reached EOL within max_cycles, project EOL cycles linearly
        if not reached_eol:
            soh_drop = 100.0 - current_state.soh
            if soh_drop > 1e-4:
                projected_eol = int(round(max_cycles * (100.0 - eol_soh) / soh_drop))
            else:
                projected_eol = max_cycles * 5
            eol_cycle = max(max_cycles, projected_eol)

        avg_time = float(np.mean(history["charging_time_hours"]))
        max_temp = float(np.max(history["t_max_k"]))
        min_eta_plating = float(np.min(history["eta_plating_v"]))
        total_time_viols = int(np.sum(np.array(history["time_violation"]) > 1e-4))
        total_temp_viols = int(np.sum(np.array(history["temp_violation"]) > 1e-4))
        total_plating_viols = int(np.sum(np.array(history["plating_violation"]) > 1e-4))
        zero_violation = bool(total_temp_viols == 0 and total_plating_viols == 0)

        return {
            "policy_name": policy.name,
            "eol_cycles": eol_cycle,
            "reached_eol": reached_eol,
            "final_soh": current_state.soh,
            "avg_charging_time_hours": avg_time,
            "max_temperature_k": max_temp,
            "min_eta_plating_v": min_eta_plating,
            "total_time_violations": total_time_viols,
            "total_temp_violations": total_temp_viols,
            "total_plating_violations": total_plating_viols,
            "solver_divergences": total_solver_divergences,
            "zero_violation_compliant": zero_violation,
            "history": history,
        }

    def run_benchmark(
        self,
        policies: Sequence[BaseChargingPolicy] | None = None,
        max_cycles: int = 50,
        eol_soh: float = 80.0,
    ) -> dict[str, Any]:
        """Execute closed-loop referee benchmark comparing the 5 policies."""
        if policies is None:
            # Instantiate all 5 policies
            actor_ckpt = Path("results/rl_training/best_actor.pt")
            policies = [
                CCCVPolicy(c_rate=1.0),
                FastCCCVPolicy(c_rate=1.5),
                Attia2020MSCCPolicy(c_rates=(2.4, 1.8, 1.2, 0.8)),
                UnconstrainedSACPolicy(actor_path=actor_ckpt if actor_ckpt.exists() else None),
                AlphaLIBPolicy(actor_path=actor_ckpt if actor_ckpt.exists() else None),
            ]

        results = {}
        for policy in policies:
            print(f"Running referee evaluation for policy: {policy.name}...")
            res = self.evaluate_policy(policy=policy, max_cycles=max_cycles, eol_soh=eol_soh)
            results[policy.name] = res

        # Comparative analysis
        base_1c = results.get("1C CC-CV")
        base_15c = results.get("1.5C CC-CV")
        alphalib = results.get("AlphaLIB Proposed")

        comparison: dict[str, Any] = {"policies": results}
        if base_1c and alphalib:
            life_ext_vs_1c = float((alphalib["eol_cycles"] - base_1c["eol_cycles"]) / base_1c["eol_cycles"] * 100.0)
            time_diff_vs_1c = float((base_1c["avg_charging_time_hours"] - alphalib["avg_charging_time_hours"]) / base_1c["avg_charging_time_hours"] * 100.0)
            comparison["life_extension_vs_1c_pct"] = round(life_ext_vs_1c, 2)
            comparison["charging_speedup_vs_1c_pct"] = round(time_diff_vs_1c, 2)

        if base_15c and alphalib:
            life_ext_vs_15c = float((alphalib["eol_cycles"] - base_15c["eol_cycles"]) / base_15c["eol_cycles"] * 100.0)
            comparison["life_extension_vs_15c_pct"] = round(life_ext_vs_15c, 2)

        return comparison
