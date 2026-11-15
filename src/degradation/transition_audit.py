"""Fail-closed quality gates for physics transition datasets."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np


CANONICAL_ACTION_LOW = np.asarray([0.5, 0.5, 0.5, 0.4], dtype=np.float64)
CANONICAL_ACTION_HIGH = np.asarray([3.0, 2.5, 2.0, 1.5], dtype=np.float64)


def _require_array(data: Mapping[str, Any], key: str, n: int | None = None) -> np.ndarray:
    if key not in data:
        raise ValueError(f"Transition dataset is missing required array '{key}'")
    arr = np.asarray(data[key], dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"{key} must be a 2D array, got shape {arr.shape}")
    if n is not None and arr.shape[0] != n:
        raise ValueError(f"{key} sample count {arr.shape[0]} does not match {n}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{key} contains non-finite values")
    return arr


def _unique_count(values: np.ndarray) -> int:
    return int(np.unique(np.round(values.astype(np.float64), decimals=12)).size)


def audit_transition_arrays(
    data: Mapping[str, Any],
    action_low: np.ndarray | None = None,
    action_high: np.ndarray | None = None,
) -> dict[str, Any]:
    """Validate shape, finiteness, canonical action bounds, and excitation.

    The audit intentionally rejects a dataset that cannot identify safety
    channels (for example, a constant plating signal) before it reaches
    surrogate or RL training.
    """

    states = _require_array(data, "states")
    n = states.shape[0]
    actions = _require_array(data, "actions", n)
    next_states = _require_array(data, "next_states", n)
    diagnostics = _require_array(data, "diagnostics", n)
    risks = _require_array(data, "risks", n)
    priv_obs = _require_array(data, "priv_obs", n)

    expected_dims = {
        "states": 10,
        "next_states": 10,
        "actions": 4,
        "diagnostics": 3,
        "risks": 3,
        "priv_obs": 6,
    }
    arrays = {"states": states, "actions": actions, "next_states": next_states,
              "diagnostics": diagnostics, "risks": risks, "priv_obs": priv_obs}
    for key, width in expected_dims.items():
        if arrays[key].shape[1] != width:
            raise ValueError(f"{key} must have width {width}, got {arrays[key].shape[1]}")

    low = CANONICAL_ACTION_LOW if action_low is None else np.asarray(action_low, dtype=np.float64)
    high = CANONICAL_ACTION_HIGH if action_high is None else np.asarray(action_high, dtype=np.float64)
    if low.shape != (4,) or high.shape != (4,):
        raise ValueError("Action bounds must each have exactly 4 values")
    if np.any(actions < low - 1e-6) or np.any(actions > high + 1e-6):
        raise ValueError(f"Action values fall outside canonical action bounds [{low.tolist()}, {high.tolist()}]")

    eta_unique = _unique_count(priv_obs[:, 0])
    temp_unique = _unique_count(diagnostics[:, 1])
    time_unique = _unique_count(diagnostics[:, 0])
    if eta_unique < 2:
        raise ValueError(
            "negative_electrode_potential_v safety channel is constant; dataset is not physically informative"
        )
    if temp_unique < 2:
        raise ValueError("temperature safety channel is constant; dataset is not physically informative")
    if time_unique < 2:
        raise ValueError("charging-time channel is constant; dataset is not protocol-informative")

    return {
        "sample_count": int(n),
        "action_dim": 4,
        "state_dim": 10,
        "privileged_dim": 6,
        "action_min": actions.min(axis=0).tolist(),
        "action_max": actions.max(axis=0).tolist(),
        "negative_electrode_potential_v_min": float(priv_obs[:, 0].min()),
        "negative_electrode_potential_v_max": float(priv_obs[:, 0].max()),
        "negative_electrode_potential_v_unique_count": eta_unique,
        "negative_electrode_potential_v_negative_count": int(np.count_nonzero(priv_obs[:, 0] < 0.0)),
        "negative_electrode_potential_v_nonnegative_count": int(np.count_nonzero(priv_obs[:, 0] >= 0.0)),
        "temperature_min_k": float(diagnostics[:, 1].min()),
        "temperature_max_k": float(diagnostics[:, 1].max()),
        "temperature_unique_count": temp_unique,
        "charging_time_min_h": float(diagnostics[:, 0].min()),
        "charging_time_max_h": float(diagnostics[:, 0].max()),
        "charging_time_unique_count": time_unique,
        "voltage_min_v": float(diagnostics[:, 2].min()),
        "voltage_max_v": float(diagnostics[:, 2].max()),
        "plating_risk_nonzero_count": int(np.count_nonzero(risks[:, 1] > 0.0)),
    }
