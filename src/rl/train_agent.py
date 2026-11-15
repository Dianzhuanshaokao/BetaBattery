"""
AlphaLIB Stage D: Asymmetric SAC-Lagrangian RL Policy Training Pipeline.

Trains a full-lifecycle battery fast charging policy using:
- Asymmetric observation space (Actor sees macro BMS state; Critic sees privileged P2D features).
- Adaptive Lagrangian Multiplier balancing charging speed, cycle life, and thermal/plating safety.
- Online exploration anchored by offline P2D transition warm-up.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

project_root = Path(__file__).resolve().parents[2]
src_path = project_root / "src"
if str(src_path) not in sys.path:
    sys.path.insert(0, str(src_path))
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from rl.agent import AsymmetricSACLagrangianAgent
from rl.env import LifecycleBatteryChargingEnv
from rl.replay_buffer import AsymmetricReplayBuffer
from scripts.plot_rl_training_curves import plot_rl_training


def extract_privileged_features(info: dict[str, Any], priv_dim: int = 6) -> np.ndarray:
    """Extract privileged micro-electrochemical features (6-dim) from env info dict."""
    if "priv_obs" in info and info["priv_obs"] is not None:
        arr = np.asarray(info["priv_obs"], dtype=np.float32).reshape(-1)
        if len(arr) >= priv_dim:
            return arr[:priv_dim]

    if "privileged_observations" in info and info["privileged_observations"] is not None:
        priv_obj = info["privileged_observations"]
        if hasattr(priv_obj, "to_array"):
            return np.asarray(priv_obj.to_array()[:priv_dim], dtype=np.float32)

    diag = info.get("diagnostics", {})
    risks = info.get("risks", {})
    t_max_k = float(diag.get("t_max_k", diag.get("temperature_k", 298.15)))
    plating_risk = float(risks.get("plating_risk", 0.0))
    life_damage = float(risks.get("life_damage", 0.0))

    # Aligned 6-dim physical privileged features:
    # [negative_electrode_potential_v, delta_l_sei, cs_surf_ne, cs_surf_pe, delta_phi_e, delta_temp_core_surf]
    features = [
        float(-0.05 * plating_risk),
        float(life_damage * 1e-4),
        18000.0,
        15000.0,
        0.02,
        float(max(0.0, (t_max_k - 298.15) * 0.1)),
    ]
    return np.asarray(features[:priv_dim], dtype=np.float32)


def compute_step_cost_vector(info: dict[str, Any]) -> np.ndarray:
    """Extract 4-channel constraint violation vector [time, temp, volt, plating]."""
    constrs = info.get("constraints", {})
    time_viol = float(constrs.get("time", 0.0))
    temp_viol = float(constrs.get("temperature", 0.0))
    voltage_viol = float(constrs.get("voltage", 0.0))
    plating_viol = float(constrs.get("plating", 0.0))
    return np.array([time_viol, temp_viol, voltage_viol, plating_viol], dtype=np.float32)


def apply_rul_tail_at_truncation(
    *,
    reward: float,
    terminated: bool,
    truncated: bool,
    next_obs: np.ndarray,
    action: np.ndarray,
    next_priv_obs: np.ndarray,
    rul_predictor: Any,
    gamma: float,
    mean_step_reward: float,
) -> tuple[float, bool, float]:
    """Absorb the RUL-estimated tail value into a truncated Bellman transition."""
    if terminated or not truncated:
        return float(reward), bool(terminated), 0.0
    if rul_predictor is None:
        raise RuntimeError("A fitted RUL predictor is required when an RL episode is truncated")
    predictor_dim = int(getattr(rul_predictor, "input_dim", 14) or 14)
    privileged = np.asarray(next_priv_obs, dtype=float).reshape(1, -1) if predictor_dim == 20 else None
    mean_rul, _ = rul_predictor.predict(
        np.asarray(next_obs, dtype=float).reshape(1, -1),
        np.asarray(action, dtype=float).reshape(1, -1),
        priv_obs_features=privileged,
    )
    tail_value = float(np.asarray(mean_rul).reshape(-1)[0]) / (1.0 - float(gamma)) * float(mean_step_reward)
    adjusted_reward = float(reward) + float(gamma) * tail_value
    return adjusted_reward, True, tail_value


def compute_step_cost(info: dict[str, Any]) -> float:
    """Aggregate multi-constraint violation costs into a single scalar."""
    vec = compute_step_cost_vector(info)
    # Primary physical constraints: time deadline, thermal strain, voltage ceiling; plating is secondary baseline
    return float(vec[0] * 10.0 + vec[1] * 3.0 + vec[2] * 5.0 + vec[3] * 1.0)


def run_p2d_anchor_calibration(
    env: LifecycleBatteryChargingEnv,
    offline_data: dict[str, np.ndarray] | None,
    save_dir: Path,
) -> dict[str, float]:
    """Verify surrogate output against high-fidelity P2D transition and update digital twin residual."""
    if offline_data is None or len(offline_data.get("states", [])) == 0:
        return {}

    states = offline_data["states"]
    actions = offline_data["actions"]
    next_states = offline_data["next_states"]
    contexts = offline_data.get("contexts")

    idx = int(np.random.randint(0, len(states)))
    s_anchor = states[idx]
    a_anchor = actions[idx]
    s_next_p2d = next_states[idx]
    ambient_temperature_k = (
        float(contexts[idx, 0]) if contexts is not None else float(s_anchor[env._state_keys.index("temperature_k")])
    )

    state_dict = {k: float(s_anchor[i]) for i, k in enumerate(env._state_keys)}
    pred_output = env.transition_model.step(
        state_dict,
        a_anchor,
        context={"ambient_temperature_k": ambient_temperature_k},
    )
    pred_dict = pred_output.next_state

    p2d_dict = {k: float(s_next_p2d[i]) for i, k in enumerate(env._state_keys)}

    if hasattr(env, "twin") and hasattr(env.twin, "residual_model") and env.twin.residual_model is not None:
        env.twin.residual_model.update(pred_dict, p2d_dict)
        env.twin.residual_model.save_to_json(save_dir / "residual_bias_active.json")

    residuals = [abs(pred_dict[k] - p2d_dict[k]) for k in env._state_keys if k in pred_dict and k in p2d_dict]
    rmse = float(np.sqrt(np.mean(np.square(residuals)))) if residuals else 0.0
    max_err = float(np.max(residuals)) if residuals else 0.0
    return {"anchor_rmse": rmse, "anchor_max_err": max_err}


def evaluate_policy(
    env: LifecycleBatteryChargingEnv,
    agent: AsymmetricSACLagrangianAgent,
    n_episodes: int = 3,
    max_steps_per_episode: int = 30,
) -> dict[str, Any]:
    """Evaluate current deterministic policy across multiple closed-loop episodes."""
    returns: list[float] = []
    costs: list[float] = []
    time_costs: list[float] = []
    temp_costs: list[float] = []
    volt_costs: list[float] = []
    plate_costs: list[float] = []
    final_sohs: list[float] = []
    actions_taken: list[np.ndarray] = []
    feasible_steps = 0
    total_steps = 0
    all_monotonic = True

    for _ in range(n_episodes):
        obs, _ = env.reset()
        ep_return = 0.0
        ep_cost = 0.0
        prev_soh = 100.0

        for _ in range(max_steps_per_episode):
            action = agent.select_action(obs, deterministic=True)
            actions_taken.append(action)
            next_obs, reward, terminated, truncated, info = env.step(action)

            step_cost_vec = compute_step_cost_vector(info)
            step_cost = compute_step_cost(info)

            time_costs.append(float(step_cost_vec[0]))
            temp_costs.append(float(step_cost_vec[1]))
            volt_costs.append(float(step_cost_vec[2]))
            plate_costs.append(float(step_cost_vec[3]))

            ep_return += reward
            ep_cost += step_cost
            total_steps += 1

            if info.get("constraints", {}).get("feasible", False):
                feasible_steps += 1

            current_soh = float(next_obs[0])
            if current_soh > prev_soh + 1e-4:
                all_monotonic = False
            prev_soh = current_soh

            obs = next_obs
            if terminated or truncated:
                break

        returns.append(ep_return)
        costs.append(ep_cost)
        final_sohs.append(prev_soh)

    act_arr = np.array(actions_taken) if actions_taken else np.zeros((1, 4))
    return {
        "eval_mean_return": float(np.mean(returns)),
        "eval_mean_cost": float(np.mean(costs)),
        "eval_cost_time": float(np.mean(time_costs)) if time_costs else 0.0,
        "eval_cost_temp": float(np.mean(temp_costs)) if temp_costs else 0.0,
        "eval_cost_volt": float(np.mean(volt_costs)) if volt_costs else 0.0,
        "eval_cost_plate": float(np.mean(plate_costs)) if plate_costs else 0.0,
        "eval_mean_final_soh": float(np.mean(final_sohs)),
        "eval_feasibility_rate": float(feasible_steps / max(total_steps, 1)),
        "eval_all_monotonic": bool(all_monotonic),
        "eval_c1_mean": float(act_arr[:, 0].mean()),
        "eval_c2_mean": float(act_arr[:, 1].mean()),
        "eval_c3_mean": float(act_arr[:, 2].mean()),
        "eval_c4_mean": float(act_arr[:, 3].mean()) if act_arr.shape[1] >= 4 else 0.0,
    }


def main():
    parser = argparse.ArgumentParser(description="Train Asymmetric SAC-Lagrangian Agent for AlphaLIB")
    parser.add_argument("--env-config", type=str, default="configs/rl_lifecycle_config.json")
    parser.add_argument("--offline-transitions", type=str, default="results/transition_data/oxford_transitions_physics.npz")
    parser.add_argument("--surrogate-weights", type=str, default="results/transition_model/oxford_ensemble_surrogate.npz")
    parser.add_argument("--residual-bias", type=str, default="results/surrogate_calibration/residual_bias.json")
    parser.add_argument("--rul-predictor", type=str, default="results/rul_prediction/rul_predictor_critic.joblib", help="Path to Stage E RUL predictor for V_tail tail valuation")
    parser.add_argument("--total-steps", type=int, default=2000, help="Total environment interaction steps")
    parser.add_argument("--warmup-steps", type=int, default=200, help="Steps before policy updates begin")
    parser.add_argument("--anchor-interval", type=int, default=500, help="Steps between P2D anchor calibrations")
    parser.add_argument("--batch-size", type=int, default=64, help="Minibatch size")
    parser.add_argument("--lr", type=float, default=3e-4, help="Learning rate")
    parser.add_argument("--init-lambda", type=float, default=1.0, help="Initial Lagrangian multiplier")
    parser.add_argument("--cost-limit", type=float, default=0.05, help="Constraint violation threshold")
    parser.add_argument("--eval-interval", type=int, default=250, help="Evaluation frequency in steps")
    parser.add_argument("--eval-episodes", type=int, default=3, help="Episodes per evaluation")
    parser.add_argument("--save-dir", type=str, default="results/rl_training")
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    # 1. Prepare environment configuration with injected weights & residual bias
    with open(args.env_config, "r") as f:
        env_cfg = json.load(f)

    # Check for surrogate weights fallback
    surrogate_path = Path(args.surrogate_weights)
    configured_weights = Path(env_cfg["transition_model"].get("weights_path", ""))
    if not surrogate_path.exists() and not configured_weights.exists():
        fallback_surrogate = project_root / "results/transition_data/surrogate_model.npz"
        if fallback_surrogate.exists():
            surrogate_path = fallback_surrogate

    if surrogate_path.exists():
        if "ensemble" in str(surrogate_path).lower():
            env_cfg["transition_model"]["backend"] = "deep_ensemble"
        else:
            env_cfg["transition_model"]["backend"] = "surrogate"
        env_cfg["transition_model"]["weights_path"] = str(surrogate_path.resolve())

    if Path(args.residual_bias).exists():
        env_cfg["twin"]["residual_bias_path"] = str(Path(args.residual_bias).resolve())

    tmp_cfg = save_dir / "active_env_config.json"
    with open(tmp_cfg, "w") as f:
        json.dump(env_cfg, f, indent=2)

    env = LifecycleBatteryChargingEnv(str(tmp_cfg))
    obs_dim = env.observation_space.shape[0]
    action_dim = env.action_space.shape[0]
    priv_dim = 6
    cost_dim = 4

    action_low = env.action_space.low
    action_high = env.action_space.high

    # 2. Initialize Multi-Channel Agent & Replay Buffer
    cost_limits = [args.cost_limit] * cost_dim
    init_lambdas = [args.init_lambda] * cost_dim

    agent = AsymmetricSACLagrangianAgent(
        obs_dim=obs_dim,
        priv_dim=priv_dim,
        action_dim=action_dim,
        cost_dim=cost_dim,
        action_low=action_low,
        action_high=action_high,
        lr=args.lr,
        init_lambda=init_lambdas,
        cost_limit=cost_limits,
        device=args.device,
    )

    replay_buffer = AsymmetricReplayBuffer(
        capacity=100_000,
        obs_dim=obs_dim,
        priv_dim=priv_dim,
        action_dim=action_dim,
        cost_dim=cost_dim,
        device=args.device,
        seed=args.seed,
    )

    # 3. Offline warm-up from Stage B transition dataset
    offline_data = None
    offline_path = Path(args.offline_transitions)
    if not offline_path.exists():
        fallback_offline = project_root / "results/transition_data/oxford_transitions.npz"
        if fallback_offline.exists():
            offline_path = fallback_offline

    if offline_path.exists():
        n_offline = replay_buffer.load_offline_dataset(
            offline_path,
            tau_ref_hours=float(env.safety_shield.tau_ref),
            tau_epsilon_hours=float(env.safety_shield.tau_epsilon),
        )
        print(f"[Warm-up] Loaded {n_offline} transitions from {offline_path}", flush=True)
        try:
            offline_data = dict(np.load(offline_path))
        except Exception as e:
            print(f"[Warning] Could not load offline transitions dictionary: {e}", flush=True)

    # Load Stage E RUL Predictor for V_tail tail valuation on horizon truncation
    rul_predictor = None
    rul_path = Path(args.rul_predictor)
    if not rul_path.exists() and args.rul_predictor == "results/rul_prediction/rul_predictor_critic.joblib":
        fallback_rul = project_root / "results/rul_prediction/rul_predictor_actor.joblib"
        if fallback_rul.exists():
            rul_path = fallback_rul
    if rul_path.exists():
        try:
            from rul_prediction.models import ActionConditionedRULPredictor
            rul_predictor = ActionConditionedRULPredictor.load(rul_path)
            print(f"Loaded Stage E RUL Predictor for V_tail from {rul_path} (dim={rul_predictor.input_dim})", flush=True)
        except Exception as e:
            print(f"Warning: Failed to load Stage E RUL Predictor ({e}).", flush=True)

    if rul_predictor is None and args.total_steps >= env.max_steps:
        raise FileNotFoundError(
            "A fitted RUL predictor is required before RL training can reach the truncation horizon; "
            f"expected predictor at {rul_path}"
        )

    # 4. Training Loop
    print(
        f"Starting training: total_steps={args.total_steps}, batch_size={args.batch_size}, lr={args.lr}, device={args.device}",
        flush=True,
    )
    history: list[dict[str, Any]] = []
    best_eval_return = -1e9

    obs, _ = env.reset(seed=args.seed)
    priv_obs = np.zeros(priv_dim, dtype=np.float32)
    episode_rewards: list[float] = []
    start_time = time.time()
    last_anchor_metrics: dict[str, float] = {}

    for step in range(1, args.total_steps + 1):
        if step <= args.warmup_steps and len(replay_buffer) < args.batch_size:
            action = env.action_space.sample()
        else:
            action = agent.select_action(obs, deterministic=False)

        next_obs, reward, terminated, truncated, info = env.step(action)
        safe_action = info.get("safe_action", action)
        cost_vec = compute_step_cost_vector(info)
        next_priv_obs = extract_privileged_features(info, priv_dim=priv_dim)

        episode_rewards.append(float(reward))
        step_reward, step_done, _ = apply_rul_tail_at_truncation(
            reward=reward,
            terminated=terminated,
            truncated=truncated,
            next_obs=next_obs,
            action=safe_action,
            next_priv_obs=next_priv_obs,
            rul_predictor=rul_predictor,
            gamma=agent.gamma,
            mean_step_reward=float(np.mean(episode_rewards)),
        )

        # Truncation vs termination: true EOL termination or tail-absorbed truncation ends future target
        replay_buffer.add(
            obs=obs,
            priv_obs=priv_obs,
            action=safe_action,
            reward=step_reward,
            cost=cost_vec,
            next_obs=next_obs,
            next_priv_obs=next_priv_obs,
            done=step_done,
        )

        obs = next_obs
        priv_obs = next_priv_obs

        # Update policy if enough transitions are available
        metrics: dict[str, float] = {}
        if len(replay_buffer) >= args.batch_size:
            batch = replay_buffer.sample(args.batch_size)
            metrics = agent.update_parameters(batch)

        # Periodic P2D Anchor Verification & Digital Twin Residual Calibration
        if args.anchor_interval > 0 and step % args.anchor_interval == 0:
            last_anchor_metrics = run_p2d_anchor_calibration(env, offline_data, save_dir)
            if last_anchor_metrics:
                print(
                    f"  [Anchor Calibration @ Step {step}] RMSE: {last_anchor_metrics['anchor_rmse']:.4f} | Max Err: {last_anchor_metrics['anchor_max_err']:.4f}",
                    flush=True,
                )

        if terminated or truncated:
            obs, _ = env.reset()
            priv_obs = np.zeros(priv_dim, dtype=np.float32)
            episode_rewards = []

        # Periodic Evaluation
        if step % args.eval_interval == 0 or step == args.total_steps:
            eval_metrics = evaluate_policy(env, agent, n_episodes=args.eval_episodes)
            elapsed = time.time() - start_time
            record = {
                "step": step,
                "elapsed_seconds": float(elapsed),
                **metrics,
                **eval_metrics,
                **last_anchor_metrics,
            }
            history.append(record)

            print(
                f"[Step {step:5d}/{args.total_steps}] "
                f"Eval Return: {eval_metrics['eval_mean_return']:+.4f} | "
                f"Cost: {eval_metrics['eval_mean_cost']:.4f} (T:{eval_metrics['eval_cost_time']:.2f}, Temp:{eval_metrics['eval_cost_temp']:.2f}, V:{eval_metrics['eval_cost_volt']:.2f}, P:{eval_metrics['eval_cost_plate']:.2f}) | "
                f"Feasible: {eval_metrics['eval_feasibility_rate']*100:.1f}% | "
                f"Lambdas: [{metrics.get('lambda_time', 1.0):.2f}, {metrics.get('lambda_temp', 1.0):.2f}, {metrics.get('lambda_volt', 1.0):.2f}, {metrics.get('lambda_plate', 1.0):.2f}] | "
                f"Actions: [{eval_metrics['eval_c1_mean']:.2f}, {eval_metrics['eval_c2_mean']:.2f}, {eval_metrics['eval_c3_mean']:.2f}, {eval_metrics['eval_c4_mean']:.2f}] | "
                f"Alpha: {metrics.get('alpha', 0.2):.3f} | "
                f"Time: {elapsed:.1f}s",
                flush=True,
            )

            if eval_metrics["eval_mean_return"] > best_eval_return:
                best_eval_return = eval_metrics["eval_mean_return"]
                agent.save(save_dir / "best_actor.pt")

    # 5. Save Final Artifacts
    agent.save(save_dir / "final_agent.pt")
    history_file = save_dir / "training_history.json"
    with open(history_file, "w") as f:
        json.dump(history, f, indent=2)

    # 6. Generate Publication-Grade Visualization Curves
    output_plot = save_dir / "rl_training_curves.png"
    try:
        plot_rl_training(history_file, output_plot)
    except Exception as e:
        print(f"[Warning] Failed to generate plot: {e}", flush=True)

    print(f"\nTraining Complete! Artifacts saved to: {save_dir}", flush=True)
    print(f"  - Best Actor: {save_dir / 'best_actor.pt'}")
    print(f"  - Final Agent: {save_dir / 'final_agent.pt'}")
    print(f"  - History Log: {history_file}")
    print(f"  - Visualization Plot: {output_plot}")


if __name__ == "__main__":
    main()
