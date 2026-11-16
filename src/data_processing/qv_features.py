"""Minimal Q-V curve and SOH feature helpers for transition dataset workflows."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


RPT_SUMMARY_REQUIRED = {"checkpoint", "cycle", "capacity_01c_ah"}
RPT_TRACE_REQUIRED = {"checkpoint", "trace_role", "time_s", "current_a", "voltage_v", "capacity_ah"}


@dataclass
class CurveFeatures:
    """Extracted ICA/dQ-dV feature arrays and scalar peaks for one trace."""

    voltage_grid_v: np.ndarray
    dq_dv: np.ndarray
    ica: np.ndarray
    peak_voltage_v: float
    peak_height: float
    area_abs: float


def validate_summary_columns(df: pd.DataFrame, required=RPT_SUMMARY_REQUIRED) -> None:
    missing = set(required) - set(df.columns)
    if missing:
        raise ValueError(f"RPT summary missing columns: {sorted(missing)}")


def validate_trace_columns(df: pd.DataFrame, required=RPT_TRACE_REQUIRED) -> None:
    missing = set(required) - set(df.columns)
    if missing:
        raise ValueError(f"RPT trace missing columns: {sorted(missing)}")


def compute_soh_pct(summary_df: pd.DataFrame) -> pd.DataFrame:
    validate_summary_columns(summary_df)
    out = summary_df.copy()
    base_capacity = float(out["capacity_01c_ah"].iloc[0])
    out["soh_pct"] = 100.0 * out["capacity_01c_ah"] / max(base_capacity, 1e-9)
    return out


def compute_dqdv_curve(
    trace_df: pd.DataFrame,
    voltage_points: int = 256,
    window_size: int = 5,
) -> CurveFeatures:
    validate_trace_columns(trace_df)
    trace = trace_df.sort_values("time_s").copy()
    trace["time_s"] = trace["time_s"] - float(trace["time_s"].iloc[0])
    q = trace["capacity_ah"].to_numpy(dtype=float)
    v = trace["voltage_v"].to_numpy(dtype=float)

    order = np.argsort(v)
    v_sorted = v[order]
    q_sorted = q[order]
    keep = np.concatenate([[True], np.diff(v_sorted) > 1e-6])
    v_unique = v_sorted[keep]
    q_unique = q_sorted[keep]
    if len(v_unique) < 2:
        raise ValueError("Trace does not contain enough unique voltage points for dQ/dV analysis.")

    effective_points = max(16, min(voltage_points, len(v_unique) * 16))
    voltage_grid = np.linspace(float(v_unique.min()), float(v_unique.max()), effective_points)
    q_interp = np.interp(voltage_grid, v_unique, q_unique)
    dq_dv = np.gradient(q_interp, voltage_grid)
    if window_size > 1:
        dq_dv = pd.Series(dq_dv).rolling(window=window_size, center=True, min_periods=1).mean().to_numpy()
    ica = dq_dv.copy()
    peak_idx = int(np.nanargmax(np.abs(ica)))
    trapezoid_fn = getattr(np, "trapezoid", getattr(np, "trapz", None))
    return CurveFeatures(
        voltage_grid_v=voltage_grid,
        dq_dv=dq_dv,
        ica=ica,
        peak_voltage_v=float(voltage_grid[peak_idx]),
        peak_height=float(ica[peak_idx]),
        area_abs=float(trapezoid_fn(np.abs(ica), voltage_grid)),
    )


def features_to_frame(checkpoint: int, source: str, trace_role: str, features: CurveFeatures) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "checkpoint": checkpoint,
            "source": source,
            "trace_role": trace_role,
            "voltage_v": features.voltage_grid_v,
            "dq_dv": features.dq_dv,
            "ica": features.ica,
        }
    )
