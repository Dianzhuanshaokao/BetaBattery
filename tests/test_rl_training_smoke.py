"""
Smoke test for Asymmetric SAC-Lagrangian training pipeline.
"""

import json
from pathlib import Path
import pytest

from rl.train_agent import main as train_main


def test_rl_training_pipeline_smoke(tmp_path: Path, monkeypatch):
    save_dir = tmp_path / "rl_smoke"
    args = [
        "train_agent.py",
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
