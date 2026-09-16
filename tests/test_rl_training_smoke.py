"""
Smoke test for Asymmetric SAC-Lagrangian training pipeline.
"""

import json
from pathlib import Path
import numpy as np
import pytest

from rl.train_agent import main as train_main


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
