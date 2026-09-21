"""Deterministic VITO MJ1 curve selection and 100-point SBI observation export."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


# Data-extraction candidates, not evidence of rates used to train the pickle.
CANDIDATE_SBI_C_RATES = (0.05, 1.0 / 3.0, 0.5, 1.0)


def select_qualified_constant_current_curves(
    traces: pd.DataFrame,
    tolerance: float = 0.05,
    min_points: int = 3,
    nominal_capacity_ah: float = 3.5,
    allowed_c_rates: tuple[float, ...] = CANDIDATE_SBI_C_RATES,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return the first two complete constant-current discharge curves.

    The SBI observation representation is shared across real constant-current
    rates.  Selection therefore checks discharge polarity and within-episode
    current stability, but does not prefer or substitute a target C-rate.
    """
    required = {"time_s", "step_index", "current_a", "voltage_v", "cycle", "source_row"}
    missing = required - set(traces.columns)
    if missing:
        raise ValueError(f"traces missing required columns: {sorted(missing)}")
    if tolerance < 0.0 or nominal_capacity_ah <= 0.0:
        raise ValueError("tolerance must be non-negative and nominal_capacity_ah must be positive")
    candidates: list[pd.DataFrame] = []
    grouped = traces.sort_values("source_row", kind="stable").groupby(
        ["cycle", "step_index"], sort=False
    )
    for _, group in grouped:
        current = pd.to_numeric(group["current_a"], errors="coerce").to_numpy(dtype=float)
        voltage = pd.to_numeric(group["voltage_v"], errors="coerce").to_numpy(dtype=float)
        if len(group) < min_points or not np.isfinite(current).all() or not np.isfinite(voltage).all():
            continue
        discharge_mask = current < 0.0
        if float(np.mean(discharge_mask)) < 0.9:
            continue
        discharge_current = current[discharge_mask]
        median_current = float(np.median(discharge_current))
        current_tolerance = max(abs(median_current) * float(tolerance), 1e-6)
        plateau = np.abs(current - median_current) <= current_tolerance
        if float(np.mean(plateau)) < 0.9:
            continue
        plateau_rows = np.flatnonzero(plateau)
        if not plateau[plateau_rows[0]:plateau_rows[-1] + 1].all():
            continue
        c_rate = abs(median_current) / float(nominal_capacity_ah)
        if not any(abs(c_rate - target) <= target * float(tolerance) for target in allowed_c_rates):
            continue
        if float(voltage[0]) < 4.1 or float(voltage[-1]) > 2.6:
            continue
        if np.ptp(voltage) <= 0.0:
            continue
        candidates.append(group.copy())

    if len(candidates) < 2:
        raise ValueError("fewer than two qualified constant-current discharge curves")
    return candidates[0].reset_index(drop=True), candidates[1].reset_index(drop=True)


def resample_observation_100(
    curve: pd.DataFrame,
    voltage_min_v: float = 2.5,
    voltage_max_v: float = 4.2,
    nominal_capacity_ah: float = 3.5,
    dod: float = 1.0,
) -> np.ndarray:
    """Interpolate a curve on a uniform time axis and apply the SBI transform."""
    required = {"time_s", "voltage_v", "current_a"}
    missing = required - set(curve.columns)
    if missing:
        raise ValueError(f"curve missing required columns: {sorted(missing)}")
    time = pd.to_numeric(curve["time_s"], errors="coerce").to_numpy(dtype=float)
    voltage = pd.to_numeric(curve["voltage_v"], errors="coerce").to_numpy(dtype=float)
    current = pd.to_numeric(curve["current_a"], errors="coerce").to_numpy(dtype=float)
    if len(time) < 2 or not np.isfinite(time).all() or not np.isfinite(voltage).all() or not np.isfinite(current).all():
        raise ValueError("curve needs at least two finite time/voltage points")
    if nominal_capacity_ah <= 0.0 or dod <= 0.0:
        raise ValueError("nominal_capacity_ah and dod must be positive")
    if np.any(np.diff(time) < 0.0):
        raise ValueError("curve time_s must be monotonic")
    duration_s = float(time[-1] - time[0])
    if duration_s <= 0.0:
        raise ValueError("curve duration must be positive")
    uniform_time = np.linspace(float(time[0]), float(time[-1]), 100)
    voltage_interp = np.interp(uniform_time, time, voltage)
    discharge_current = current[current < 0.0]
    if discharge_current.size == 0:
        raise ValueError("SBI observation requires a discharge curve")
    current_a = abs(float(np.median(discharge_current)))
    typical_time_s = 3600.0 * float(nominal_capacity_ah) * float(dod) / current_a
    t_norm = (uniform_time - uniform_time[0]) / typical_time_s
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
    if "source_row_count" not in existing and isinstance(existing.get("source_rows"), int):
        existing["source_row_count"] = existing["source_rows"]
    if "source_row_count" not in existing:
        traces_path = cell_dir / "traces.csv"
        if traces_path.exists():
            with traces_path.open("rb") as stream:
                existing["source_row_count"] = max(sum(1 for _ in stream) - 1, 0)
    existing.update({
        "schema_version": "2",
        "processing_version": "schema-v2",
        "observation_shape": [1, 100],
        "observation_dtype": "float32",
        "observation_formula": "sqrt(t_norm**2 + V_norm**2)",
        "sbi_model_applicability_status": "training_protocol_unverified",
        "sbi_preprocessing": {
            "rated_capacity_ah": 3.5,
            "dod": 1.0,
            "time_normalization": "t/t_typ",
            "t_typ_formula": "3600*rated_capacity_ah*dod/abs(current_a)",
            "voltage_normalization": "(V-2.5)/(4.2-2.5)",
            "experimental_noise_added": False,
            "inference_current_a": float(abs(pd.to_numeric(inference_curve["current_a"]).median())),
            "inference_c_rate": float(abs(pd.to_numeric(inference_curve["current_a"]).median()) / 3.5),
            "blind_current_a": float(abs(pd.to_numeric(blind_check_curve["current_a"]).median())),
            "blind_c_rate": float(abs(pd.to_numeric(blind_check_curve["current_a"]).median()) / 3.5),
        },
        "source_rows": {
            "inference": _curve_bounds(inference_curve),
            "blind": _curve_bounds(blind_check_curve),
        },
    })
    manifest_path.write_text(json.dumps(existing, indent=2) + "\n", encoding="utf-8")
    return existing
