"""
Offline training script for Stage E ActionConditionedRULPredictor.

Fits both:
1. Actor-observable mode (13-dim): [s_macro (10), a (3)]
2. Critic-privileged mode (19-dim): [s_macro (10), priv_obs (6), a (3)]

Using empirical transition data from results/transition_data/oxford_transitions_2000.npz.
Saves models to results/rul_prediction/.
"""

import argparse
from pathlib import Path
import sys

# Ensure src is in sys.path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np

from rul_prediction.models import ActionConditionedRULPredictor


def train_rul_models(
    data_path: str | Path = "results/transition_data/oxford_transitions_physics.npz",
    output_dir: str | Path = "results/rul_prediction",
    n_estimators: int = 150,
    random_state: int = 42,
) -> tuple[ActionConditionedRULPredictor, ActionConditionedRULPredictor]:
    data_file = Path(data_path)
    if not data_file.exists():
        raise FileNotFoundError(f"Transition data not found at {data_file}")

    data = np.load(data_file)
    states = data["states"]        # (N, 10)
    actions = data["actions"]      # (N, 3)
    next_states = data["next_states"]  # (N, 10)
    priv_obs = data["priv_obs"]    # (N, 6)
    risks = data["risks"]          # (N, 3)

    n_samples = states.shape[0]
    print(f"Loaded {n_samples} transitions from {data_file}")

    # Compute empirical RUL target
    # SOH is index 0 in LifecycleState
    soh_curr = states[:, 0]
    soh_next = next_states[:, 0]
    delta_soh = np.maximum(soh_curr - soh_next, 1e-4)

    # Plating acceleration penalty (eta_plating is index 0 in priv_obs)
    eta_plating = priv_obs[:, 0]
    plating_penalty = np.where(eta_plating < 0, 1.0 + 5.0 * np.abs(eta_plating), 1.0)

    # RUL to 80% EOL
    rul_cycles = (np.maximum(soh_curr - 80.0, 0.5) / (delta_soh * plating_penalty))
    rul_cycles = np.clip(rul_cycles, 50.0, 3500.0)

    out_p = Path(output_dir)
    out_p.mkdir(parents=True, exist_ok=True)

    # 1. Train Actor Mode (13-dim)
    print("\n--- Training Actor-Observable RUL Predictor (13-dim) ---")
    actor_model = ActionConditionedRULPredictor(
        n_estimators=n_estimators,
        random_state=random_state,
        target_transform="log10",
        input_dim=13,
    )
    actor_model.fit(states, actions, rul_cycles)
    actor_path = out_p / "rul_predictor_actor.joblib"
    actor_model.save(actor_path)
    pred_mean, pred_std = actor_model.predict(states[:5], actions[:5])
    print(f"Actor RUL predictor saved to {actor_path}")
    print(f"Sample predictions (cycles): mean={pred_mean.round(1)}, std={pred_std.round(1)}")

    # 2. Train Critic Mode (19-dim)
    print("\n--- Training Critic-Privileged RUL Predictor (19-dim) ---")
    critic_model = ActionConditionedRULPredictor(
        n_estimators=n_estimators,
        random_state=random_state,
        target_transform="log10",
        input_dim=19,
    )
    critic_model.fit(states, actions, rul_cycles, priv_obs_features=priv_obs)
    critic_path = out_p / "rul_predictor_critic.joblib"
    critic_model.save(critic_path)
    pred_mean_c, pred_std_c = critic_model.predict(states[:5], actions[:5], priv_obs_features=priv_obs[:5])
    print(f"Critic RUL predictor saved to {critic_path}")
    print(f"Sample predictions (cycles): mean={pred_mean_c.round(1)}, std={pred_std_c.round(1)}")

    return actor_model, critic_model


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Stage E RUL Predictors")
    parser.add_argument("--data", type=str, default="results/transition_data/oxford_transitions_physics.npz")
    parser.add_argument("--output-dir", type=str, default="results/rul_prediction")
    parser.add_argument("--n-estimators", type=int, default=150)
    args = parser.parse_args()

    train_rul_models(
        data_path=args.data,
        output_dir=args.output_dir,
        n_estimators=args.n_estimators,
    )
