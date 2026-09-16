"""Deterministic VITO MJ1 curve selection and 100-point SBI observation export."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def select_qualified_constant_current_curves(
    traces: pd.DataFrame,
    target_c_rate: float = 1.0,
    tolerance: float = 0.05,
    nominal_capacity_ah: float = 3.5,
    min_points: int = 3,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return the first two qualified near-target constant-current discharge curves."""
    required = {"time_s", "step_index", "current_a", "voltage_v", "cycle", "source_row"}
    missing = required - set(traces.columns)
    if missing:
        raise ValueError(f"traces missing required columns: {sorted(missing)}")
    if target_c_rate <= 0.0 or tolerance < 0.0 or nominal_capacity_ah <= 0.0:
        raise ValueError("target_c_rate, tolerance, and nominal_capacity_ah must be positive")

    target_current = -float(target_c_rate) * float(nominal_capacity_ah)
    current_tolerance = max(abs(target_current) * float(tolerance), 1e-6)
    candidates: list[pd.DataFrame] = []
    grouped = traces.sort_values("source_row", kind="stable").groupby(
        ["cycle", "step_index"], sort=False
    )
    for _, group in grouped:
        current = pd.to_numeric(group["current_a"], errors="coerce").to_numpy(dtype=float)
        voltage = pd.to_numeric(group["voltage_v"], errors="coerce").to_numpy(dtype=float)
        if len(group) < min_points or not np.isfinite(current).all() or not np.isfinite(voltage).all():
            continue
        if not np.all(current < 0.0):
            continue
        mean_current = float(np.mean(current))
        if abs(mean_current - target_current) > current_tolerance:
            continue
        if float(np.std(current)) > max(current_tolerance * 0.25, 1e-6):
            continue
        if np.ptp(voltage) <= 0.0:
            continue
        candidates.append(group.copy())

    if len(candidates) < 2:
        raise ValueError(
            f"fewer than two qualified constant-current discharge curves near {target_c_rate:g}C"
        )
    return candidates[0].reset_index(drop=True), candidates[1].reset_index(drop=True)


def resample_observation_100(
    curve: pd.DataFrame,
    voltage_min_v: float = 2.5,
    voltage_max_v: float = 4.2,
) -> np.ndarray:
    """Interpolate a curve on a uniform time axis and apply the SBI transform."""
    required = {"time_s", "voltage_v"}
    missing = required - set(curve.columns)
    if missing:
        raise ValueError(f"curve missing required columns: {sorted(missing)}")
    time = pd.to_numeric(curve["time_s"], errors="coerce").to_numpy(dtype=float)
    voltage = pd.to_numeric(curve["voltage_v"], errors="coerce").to_numpy(dtype=float)
    if len(time) < 2 or not np.isfinite(time).all() or not np.isfinite(voltage).all():
        raise ValueError("curve needs at least two finite time/voltage points")
    if np.any(np.diff(time) < 0.0):
        raise ValueError("curve time_s must be monotonic")
    duration_s = float(time[-1] - time[0])
    if duration_s <= 0.0:
        raise ValueError("curve duration must be positive")
    uniform_time = np.linspace(float(time[0]), float(time[-1]), 100)
    voltage_interp = np.interp(uniform_time, time, voltage)
    t_norm = (uniform_time - uniform_time[0]) / 3600.0
    v_norm = (voltage_interp - float(voltage_min_v)) / (float(voltage_max_v) - float(voltage_min_v))
    observation = np.sqrt(t_norm**2 + v_norm**2).astype(np.float32)
    return observation.reshape(1, 100)


def _curve_bounds(curve: pd.DataFrame) -> list[int | None]:
    source_rows = pd.to_numeric(curve["source_row"], errors="coerce").dropna()
    if source_rows.empty:
        return [None, None]
    return [int(source_rows.min()), int(source_rows.max())]


def write_observation_pair(
    cell_dir: Path,
    inference_curve: pd.DataFrame,
    blind_check_curve: pd.DataFrame,
) -> dict[str, Any]:
    """Write the two selected curve CSVs, transformed NPY, and provenance manifest."""
    cell_dir = Path(cell_dir)
    cell_dir.mkdir(parents=True, exist_ok=True)
    inference_curve.to_csv(cell_dir / "inference_curve.csv", index=False)
    blind_check_curve.to_csv(cell_dir / "blind_check_curve.csv", index=False)
    observation = resample_observation_100(inference_curve)
    np.save(cell_dir / "observation_100.npy", observation)

    manifest_path = cell_dir / "preprocessing_manifest.json"
    existing: dict[str, Any] = {}
    if manifest_path.exists():
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
    existing.update({
        "schema_version": "2",
        "processing_version": "schema-v2",
        "observation_shape": [1, 100],
        "observation_dtype": "float32",
        "observation_formula": "sqrt(t_norm**2 + V_norm**2)",
        "source_rows": {
            "inference": _curve_bounds(inference_curve),
            "blind": _curve_bounds(blind_check_curve),
        },
    })
    manifest_path.write_text(json.dumps(existing, indent=2) + "\n", encoding="utf-8")
    return existing
