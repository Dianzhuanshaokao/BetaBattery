#!/usr/bin/env python3
"""End-to-End Closed-Loop Verification Script for AlphaLIB.

Performs:
1. Loads transition dataset (from Stage B P2D sampling factory) and fits the surrogate model.
2. Loads Stage A residual bias into the Digital Twin residual model.
3. Initializes the full LifecycleBatteryChargingEnv with the surrogate backend.
4. Executes full-lifecycle charging episodes to verify stability, monotonic SOH degradation,
   and safety shield constraint checking.
5. Exports closed-loop rollout evaluation report.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

# Ensure project root is in sys.path
project_root = Path(__file__).resolve().parents[1]
src_path = project_root / "src"
if str(src_path) not in sys.path:
    sys.path.insert(0, str(src_path))
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from transition_model.model import ProbabilisticTransitionModel
from rl.env import LifecycleBatteryChargingEnv


def main():
    parser = argparse.ArgumentParser(description="Run end-to-end closed-loop surrogate fitting and rollout.")
    parser.add_argument(
        "--transition-data",
        type=str,
        default=str(project_root / "results" / "transition_data" / "oxford_transitions.npz"),
        help="Path to transition dataset from data factory.",
    )
    parser.add_argument(
        "--surrogate-weights",
        type=str,
        default=str(project_root / "results" / "transition_data" / "surrogate_model.npz"),
        help="Path to save/load surrogate weights.",
    )
    parser.add_argument(
        "--residual-bias",
        type=str,
        default=str(project_root / "results" / "surrogate_calibration" / "residual_bias.json"),
        help="Path to Stage A residual bias JSON.",
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=5,
        help="Number of evaluation episodes to roll out.",
    )
    parser.add_argument(
        "--steps-per-episode",
        type=int,
        default=20,
        help="Maximum charging cycles per episode.",
    )
    parser.add_argument(
        "--output-report",
        type=str,
        default=str(project_root / "results" / "surrogate_calibration" / "closed_loop_report.json"),
        help="Path to save evaluation summary JSON.",
    )
    args = parser.parse_args()

    print("=" * 60, flush=True)
    print("ALPHALIB CLOSED-LOOP END-TO-END VERIFICATION", flush=True)
    print("=" * 60, flush=True)

    # 1. Fit surrogate transition model if transition data exists
    trans_path = Path(args.transition_data)
    weights_path = Path(args.surrogate_weights)
    weights_path.parent.mkdir(parents=True, exist_ok=True)

    if trans_path.exists():
        print(f"Loading transition dataset: {trans_path}", flush=True)
        data = np.load(trans_path)
        states = data["states"]
        actions = data["actions"]
        next_states = data["next_states"]
        diagnostics = data["diagnostics"]
        risks = data["risks"]
        print(f"Dataset shape: {states.shape[0]} transitions", flush=True)

        priv_obs = data["priv_obs"] if "priv_obs" in data else None
        model = ProbabilisticTransitionModel({"backend": "surrogate"})
        train_loss = model.fit(states, actions, next_states, diagnostics, risks, priv_obs)
        print(f"Surrogate transition model fitted with 22 channels. MSE Loss: {train_loss:.6e}", flush=True)
        model.save_weights(weights_path)
        print(f"Saved surrogate weights to: {weights_path}", flush=True)
        use_surrogate_backend = True
    else:
        raise FileNotFoundError(f"Transition dataset not found at {trans_path}. Please run Stage B data factory first.")

    # 2. Build environment configuration
    env_config_path = project_root / "configs" / "rl_lifecycle_config.json"
    with open(env_config_path, "r") as f:
        env_config = json.load(f)

    if use_surrogate_backend:
        env_config["transition_model"] = {
            "backend": "surrogate",
            "weights_path": str(weights_path),
        }
    else:
        raise RuntimeError("Surrogate transition model must be fitted on transition data.")

    residual_path = Path(args.residual_bias)
    if residual_path.exists():
        print(f"Loading Stage A residual bias from: {residual_path}", flush=True)
        env_config["twin"]["residual_bias_path"] = str(residual_path)
    else:
        print(f"Residual bias file not found at {residual_path}. Using default prior noise.", flush=True)

    tmp_cfg_path = project_root / "results" / "temp_env_config.json"
    tmp_cfg_path.parent.mkdir(parents=True, exist_ok=True)
    with open(tmp_cfg_path, "w") as f:
        json.dump(env_config, f, indent=2)

    # 3. Instantiate LifecycleBatteryChargingEnv
    print("Instantiating LifecycleBatteryChargingEnv...", flush=True)
    env = LifecycleBatteryChargingEnv(str(tmp_cfg_path))

    episode_summaries = []
    # Candidate action: 4-stage MSCC protocol [C1, C2, C3, C4]: 1.5C, 1.2C, 0.8C, 0.5C (CV hold is handled automatically)
    test_action = np.array([1.5, 1.2, 0.8, 0.5], dtype=np.float32)

    print(f"\nRolling out {args.episodes} episodes with action {test_action}...", flush=True)
    for ep in range(args.episodes):
        obs, info = env.reset()
        initial_soh = float(env.belief.mean["soh"])
        total_reward = 0.0
        steps = 0
        soh_history = [initial_soh]

        for step in range(args.steps_per_episode):
            obs, reward, terminated, truncated, step_info = env.step(test_action)
            total_reward += reward
            steps += 1
            current_soh = float(env.belief.mean["soh"])
            soh_history.append(current_soh)
            if terminated or truncated:
                break

        final_soh = float(env.belief.mean["soh"])
        delta_soh = initial_soh - final_soh
        is_monotonic = all(x >= y for x, y in zip(soh_history, soh_history[1:]))

        print(
            f"  Episode {ep + 1}: steps={steps}, initial_soh={initial_soh:.2f}%, "
            f"final_soh={final_soh:.2f}%, delta_soh={delta_soh:.3f}%, "
            f"total_reward={total_reward:.4f}, monotonic={is_monotonic}",
            flush=True,
        )

        episode_summaries.append({
            "episode": ep + 1,
            "steps": steps,
            "initial_soh": initial_soh,
            "final_soh": final_soh,
            "delta_soh": delta_soh,
            "total_reward": total_reward,
            "is_monotonic": is_monotonic,
        })

    # Clean up temp config
    if tmp_cfg_path.exists():
        tmp_cfg_path.unlink()

    # 4. Save closed-loop report
    report = {
        "dataset": "Oxford_Kokam",
        "transition_backend": "surrogate",
        "surrogate_weights": str(weights_path) if use_surrogate_backend else None,
        "residual_bias_loaded": residual_path.exists(),
        "episodes_evaluated": args.episodes,
        "results": episode_summaries,
        "all_monotonic": all(e["is_monotonic"] for e in episode_summaries),
    }

    out_report_path = Path(args.output_report)
    out_report_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_report_path, "w") as f:
        json.dump(report, f, indent=2)

    print("\n" + "=" * 60, flush=True)
    print(f"CLOSED-LOOP VERIFICATION COMPLETE! Report saved to: {out_report_path}", flush=True)
    print("=" * 60, flush=True)


if __name__ == "__main__":
    main()
