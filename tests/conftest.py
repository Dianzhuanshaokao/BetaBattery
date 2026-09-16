from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pytest

from transition_model.model import ProbabilisticTransitionModel


@pytest.fixture
def transition_arrays() -> dict[str, np.ndarray]:
    """Small deterministic physics-shaped dataset independent of ignored results/."""
    rng = np.random.default_rng(20260916)
    n = 80
    states = np.zeros((n, 10), dtype=np.float32)
    states[:, 0] = np.linspace(100.0, 88.0, n)
    states[:, 1] = np.linspace(0.03, 0.045, n)
    states[:, 2] = np.resize(np.asarray([283.15, 298.15, 313.15], dtype=np.float32), n)
    states[:, 3] = np.linspace(0.0, 800.0, n)
    states[:, 4:7] = rng.uniform(0.0, 4.0, size=(n, 3))
    states[:, 7] = -rng.uniform(0.001, 0.03, size=n)
    states[:, 8] = rng.uniform(1e-6, 2e-4, size=n)
    states[:, 9] = rng.uniform(0.0, 0.1, size=n)

    actions = rng.uniform([0.5, 0.5, 0.5, 0.4], [3.0, 2.5, 2.0, 1.5], size=(n, 4)).astype(np.float32)
    contexts = states[:, 2:3].copy()
    next_states = states.copy()
    next_states[:, 0] -= 0.005 + 0.002 * actions.mean(axis=1)
    next_states[:, 1] += 1e-5 + 2e-6 * actions.mean(axis=1)
    next_states[:, 3] += 1.48
    next_states[:, 4:7] += 0.001

    diagnostics = np.column_stack(
        [0.8 / actions.mean(axis=1), contexts[:, 0] + 1.5, np.full(n, 4.2)]
    ).astype(np.float32)
    risks = np.column_stack(
        [states[:, 0] - next_states[:, 0], np.clip(actions[:, 0] / 10.0, 0.0, 1.0), np.zeros(n)]
    ).astype(np.float32)
    priv_obs = np.column_stack(
        [
            -0.05 + actions[:, 0] * 0.005,
            np.full(n, 1e-10),
            np.full(n, 12000.0),
            np.full(n, 22000.0),
            np.full(n, 0.03),
            diagnostics[:, 1] - contexts[:, 0],
        ]
    ).astype(np.float32)
    trajectory_ids = np.repeat(np.arange(10, dtype=np.int32), 8)
    split = np.repeat(np.asarray([0] * 7 + [1] + [2] * 2, dtype=np.uint8), 8)

    return {
        "states": states,
        "actions": actions,
        "contexts": contexts,
        "next_states": next_states,
        "diagnostics": diagnostics,
        "risks": risks,
        "priv_obs": priv_obs,
        "trajectory_ids": trajectory_ids,
        "parent_trajectory_ids": trajectory_ids.copy(),
        "split": split,
    }


@pytest.fixture
def lifecycle_env_config(tmp_path: Path, transition_arrays: dict[str, np.ndarray]) -> Path:
    model = ProbabilisticTransitionModel({"backend": "surrogate", "soc_intervals": [0.2] * 4})
    model.fit(transition_arrays)
    weights_path = tmp_path / "surrogate_weights.npz"
    model.save_weights(weights_path)

    config_path = Path(__file__).resolve().parents[1] / "configs" / "rl_lifecycle_config.json"
    config = copy.deepcopy(json.loads(config_path.read_text(encoding="utf-8")))
    config["transition_model"]["backend"] = "surrogate"
    config["transition_model"]["weights_path"] = str(weights_path)
    config["ambient_temperature_k"] = 298.15
    output = tmp_path / "rl_lifecycle_config.json"
    output.write_text(json.dumps(config), encoding="utf-8")
    return output
