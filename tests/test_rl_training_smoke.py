"""
Smoke test for Asymmetric SAC-Lagrangian training pipeline.
"""

import json
from pathlib import Path
import numpy as np
import pytest

from rl.train_agent import main as train_main, run_p2d_anchor_calibration


def test_rl_training_pipeline_smoke(tmp_path: Path, monkeypatch, lifecycle_env_config):
    save_dir = tmp_path / "rl_smoke"
    args = [
        "train_agent.py",
        "--env-config", str(lifecycle_env_config),
        "--surrogate-weights", str(tmp_path / "missing-weights.npz"),
        "--offline-transitions", str(tmp_path / "missing-transitions.npz"),
        "--rul-predictor", str(tmp_path / "missing-rul.joblib"),
        "--total-steps", "15",
        "--warmup-steps", "5",
        "--batch-size", "4",
        "--eval-interval", "10",
        "--eval-episodes", "1",
        "--save-dir", str(save_dir),
    ]
    monkeypatch.setattr("sys.argv", args)

    train_main()

    assert (save_dir / "final_agent.pt").exists()
    assert (save_dir / "training_history.json").exists()

    with open(save_dir / "training_history.json", "r") as f:
        history = json.load(f)
    assert len(history) >= 1
    assert "eval_mean_return" in history[0]
    assert "lambda" in history[0]


def test_truncation_tail_uses_rul_value_and_ends_bootstrap():
    from rl.train_agent import apply_rul_tail_at_truncation

    class FixedRUL:
        input_dim = 14

        def predict(self, states, actions, priv_obs_features=None):
            return np.asarray([10.0]), np.asarray([1.0])

    adjusted, done, tail = apply_rul_tail_at_truncation(
        reward=-1.0,
        terminated=False,
        truncated=True,
        next_obs=np.ones(10),
        action=np.ones(4),
        next_priv_obs=np.zeros(6),
        rul_predictor=FixedRUL(),
        gamma=0.9,
        mean_step_reward=-0.5,
    )

    assert tail == pytest.approx(-50.0)
    assert adjusted == pytest.approx(-46.0)
    assert done is True


def test_anchor_calibration_forwards_dataset_ambient_context(tmp_path):
    captured = {}

    class TransitionModel:
        def step(self, state, action, context=None):
            captured["context"] = context
            return type("Output", (), {"next_state": dict(state)})()

    class ResidualModel:
        def update(self, predicted, observed):
            pass

        def save_to_json(self, path):
            pass

    env = type(
        "Env",
        (),
        {
            "_state_keys": [
                "soh", "resistance_ohm", "temperature_k", "throughput_ah", "lli_pct",
                "lam_ne_pct", "lam_pe_pct", "soh_trend", "resistance_trend", "uncertainty_score",
            ],
            "transition_model": TransitionModel(),
            "twin": type("Twin", (), {"residual_model": ResidualModel()})(),
        },
    )()
    offline = {
        "states": np.asarray([[100.0, 0.03, 300.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]]),
        "actions": np.asarray([[1.0, 1.0, 1.0, 1.0]]),
        "contexts": np.asarray([[283.15]]),
        "next_states": np.asarray([[99.99, 0.031, 300.0, 1.0, 0.1, 0.0, 0.0, -0.01, 0.001, 0.0]]),
    }

    run_p2d_anchor_calibration(env, offline, tmp_path)

    assert captured["context"] == {"ambient_temperature_k": 283.15}


def test_training_fails_before_loop_when_rul_is_missing_for_truncating_horizon(
    tmp_path, monkeypatch, lifecycle_env_config
):
    args = [
        "train_agent.py",
        "--env-config", str(lifecycle_env_config),
        "--surrogate-weights", str(tmp_path / "missing-weights.npz"),
        "--offline-transitions", str(tmp_path / "missing-transitions.npz"),
        "--rul-predictor", str(tmp_path / "missing-rul.joblib"),
        "--total-steps", "1200",
        "--save-dir", str(tmp_path / "rl"),
    ]
    monkeypatch.setattr("sys.argv", args)

    with pytest.raises(FileNotFoundError, match="RUL predictor"):
        train_main()
