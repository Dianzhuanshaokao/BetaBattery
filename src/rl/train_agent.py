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


def extract_privileged_features(info: dict[str, Any], priv_dim: int = 6) -> np.ndarray:
    """Extract privileged micro features (timing, diagnostics, risk) from env info dict."""
    diag = info.get("diagnostics", {})
    risks = info.get("risks", {})

    features = [
        float(diag.get("charging_time", 0.58)),
        float(diag.get("temperature_k", 298.15)),
        float(diag.get("voltage_proxy_v", 4.2)),
        float(risks.get("life_damage", 0.0)),
        float(risks.get("plating_risk", 0.0)),
        float(risks.get("thermal_risk", 0.0)),
    ]
    return np.asarray(features[:priv_dim], dtype=np.float32)


def compute_step_cost(info: dict[str, Any]) -> float:
    """Aggregate multi-constraint violation costs into a single scalar."""
    constrs = info.get("constraints", {})
    time_viol = float(constrs.get("time", 0.0))
    temp_viol = float(constrs.get("temperature", 0.0))
    voltage_viol = float(constrs.get("voltage", 0.0))
    plating_viol = float(constrs.get("plating", 0.0))

    # Weighted composite constraint penalty
    return float(time_viol * 10.0 + temp_viol * 2.0 + voltage_viol * 5.0 + plating_viol * 10.0)


def evaluate_policy(
    env: LifecycleBatteryChargingEnv,
    agent: AsymmetricSACLagrangianAgent,
    n_episodes: int = 3,
    max_steps_per_episode: int = 30,
) -> dict[str, float]:
    """Evaluate current deterministic policy across multiple closed-loop episodes."""
    returns: list[float] = []
    costs: list[float] = []
    final_sohs: list[float] = []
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
            next_obs, reward, terminated, truncated, info = env.step(action)

            step_cost = compute_step_cost(info)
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

    return {
        "eval_mean_return": float(np.mean(returns)),
        "eval_mean_cost": float(np.mean(costs)),
        "eval_mean_final_soh": float(np.mean(final_sohs)),
        "eval_feasibility_rate": float(feasible_steps / max(total_steps, 1)),
        "eval_all_monotonic": bool(all_monotonic),
    }


def main():
    parser = argparse.ArgumentParser(description="Train Asymmetric SAC-Lagrangian Agent for AlphaLIB")
    parser.add_argument("--env-config", type=str, default="configs/rl_lifecycle_config.json")
    parser.add_argument("--offline-transitions", type=str, default="results/transition_data/oxford_transitions.npz")
    parser.add_argument("--surrogate-weights", type=str, default="results/transition_data/surrogate_model.npz")
    parser.add_argument("--residual-bias", type=str, default="results/surrogate_calibration/residual_bias.json")
    parser.add_argument("--total-steps", type=int, default=2000, help="Total environment interaction steps")
    parser.add_argument("--warmup-steps", type=int, default=200, help="Steps before policy updates begin")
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

    if Path(args.surrogate_weights).exists():
        env_cfg["transition_model"]["backend"] = "surrogate"
        env_cfg["transition_model"]["weights_path"] = str(Path(args.surrogate_weights).resolve())
    if Path(args.residual_bias).exists():
        env_cfg["twin"]["residual_bias_path"] = str(Path(args.residual_bias).resolve())

    tmp_cfg = save_dir / "active_env_config.json"
    with open(tmp_cfg, "w") as f:
        json.dump(env_cfg, f, indent=2)

    env = LifecycleBatteryChargingEnv(str(tmp_cfg))
    obs_dim = env.observation_space.shape[0]
    action_dim = env.action_space.shape[0]
    priv_dim = 6

    action_low = env.action_space.low
    action_high = env.action_space.high

    # 2. Initialize Agent & Replay Buffer
    agent = AsymmetricSACLagrangianAgent(
        obs_dim=obs_dim,
        priv_dim=priv_dim,
        action_dim=action_dim,
        action_low=action_low,
        action_high=action_high,
        lr=args.lr,
        init_lambda=args.init_lambda,
        cost_limit=args.cost_limit,
        device=args.device,
    )

    replay_buffer = AsymmetricReplayBuffer(
        capacity=100_000,
        obs_dim=obs_dim,
        priv_dim=priv_dim,
        action_dim=action_dim,
        device=args.device,
        seed=args.seed,
    )

    # 3. Offline warm-up from Stage B transition dataset
    if Path(args.offline_transitions).exists():
        n_offline = replay_buffer.load_offline_dataset(args.offline_transitions)
        print(f"[Warm-up] Loaded {n_offline} transitions from {args.offline_transitions}", flush=True)

    # 4. Training Loop
    print(f"Starting training: total_steps={args.total_steps}, batch_size={args.batch_size}, lr={args.lr}", flush=True)
    history: list[dict[str, Any]] = []
    best_eval_return = -1e9

    obs, _ = env.reset(seed=args.seed)
    priv_obs = np.zeros(priv_dim, dtype=np.float32)
    start_time = time.time()

    for step in range(1, args.total_steps + 1):
        if step <= args.warmup_steps and len(replay_buffer) < args.batch_size:
            action = env.action_space.sample()
        else:
            action = agent.select_action(obs, deterministic=False)

        next_obs, reward, terminated, truncated, info = env.step(action)
        safe_action = info.get("safe_action", action)
        cost = compute_step_cost(info)
        next_priv_obs = extract_privileged_features(info, priv_dim=priv_dim)
        done = terminated or truncated

        replay_buffer.add(
            obs=obs,
            priv_obs=priv_obs,
            action=safe_action,
            reward=reward,
            cost=cost,
            next_obs=next_obs,
            next_priv_obs=next_priv_obs,
            done=done,
        )

        obs = next_obs
        priv_obs = next_priv_obs

        # Update policy if enough transitions are available
        metrics: dict[str, float] = {}
        if len(replay_buffer) >= args.batch_size:
            batch = replay_buffer.sample(args.batch_size)
            metrics = agent.update_parameters(batch)

        if done:
            obs, _ = env.reset()
            priv_obs = np.zeros(priv_dim, dtype=np.float32)

        # Periodic Evaluation
        if step % args.eval_interval == 0 or step == args.total_steps:
            eval_metrics = evaluate_policy(env, agent, n_episodes=args.eval_episodes)
            elapsed = time.time() - start_time
            record = {
                "step": step,
                "elapsed_seconds": float(elapsed),
                **metrics,
                **eval_metrics,
            }
            history.append(record)

            print(
                f"[Step {step:5d}/{args.total_steps}] "
                f"Eval Return: {eval_metrics['eval_mean_return']:+.4f} | "
                f"Cost: {eval_metrics['eval_mean_cost']:.4f} | "
                f"Feasible: {eval_metrics['eval_feasibility_rate']*100:.1f}% | "
                f"Lambda: {metrics.get('lambda', args.init_lambda):.3f} | "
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

    print(f"\nTraining Complete! Artifacts saved to: {save_dir}", flush=True)
    print(f"  - Best Actor: {save_dir / 'best_actor.pt'}")
    print(f"  - Final Agent: {save_dir / 'final_agent.pt'}")
    print(f"  - History Log: {history_file}")


if __name__ == "__main__":
    main()
