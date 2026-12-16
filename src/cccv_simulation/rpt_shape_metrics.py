"""1C 100-cycle capacity shape metrics shared by R5 preregistration and signature audits."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np


def _slope(x: np.ndarray, y: np.ndarray) -> float:
    return float(np.polyfit(x, y, 1)[0])


def shape_metrics(capacity_mah: Sequence[float]) -> dict[str, float]:
    q = np.asarray(capacity_mah, dtype=np.float64)
    if q.shape != (100,) or not np.isfinite(q).all():
        raise ValueError("each archived 1C trajectory must contain 100 finite capacities")
    cycle = np.arange(1.0, 101.0)
    late_slope = _slope(cycle[19:], q[19:])
    quadratic = np.polyfit(cycle, q, 2)
    raw = float(q[0] - q[9])
    return {
        "wave_frozen_e10_mah": float((q[0] - q[10]) - (10.0 / 99.0) * (q[0] - q[99])),
        "raw_drop_q1_q10_mah": raw,
        "late_slope_adjusted_raw_mah": float(raw - 9.0 * (-late_slope)),
        "slope_10_50_mah_per_cycle": _slope(cycle[9:50], q[9:50]),
        "slope_50_100_mah_per_cycle": _slope(cycle[49:100], q[49:100]),
        "slope_20_100_mah_per_cycle": late_slope,
        "quadratic_second_derivative_mah_per_cycle2": float(2.0 * quadratic[0]),
    }


def curve_error_metrics(observed_ah: Sequence[float], simulated_ah: Sequence[float]) -> dict[str, Any]:
    observed = np.asarray(observed_ah, dtype=np.float64) * 1000.0
    simulated = np.asarray(simulated_ah, dtype=np.float64) * 1000.0
    if observed.shape != (100,) or simulated.shape != (100,):
        raise ValueError("observed and simulated 1C arrays must both contain 100 values")
    obs_shape = shape_metrics(observed)
    sim_shape = shape_metrics(simulated)
    errors = {key: float(sim_shape[key] - obs_shape[key]) for key in obs_shape}
    residual = simulated - observed
    return {
        "observed_shape": obs_shape,
        "simulated_shape": sim_shape,
        "simulated_minus_observed_shape": errors,
        "absolute_shape_error": {key: abs(value) for key, value in errors.items()},
        "observed_start_q1_mah": float(observed[0]),
        "simulated_start_q1_mah": float(simulated[0]),
        "start_absolute_error_mah": float(residual[0]),
        "observed_end_q100_mah": float(observed[-1]),
        "simulated_end_q100_mah": float(simulated[-1]),
        "end_absolute_error_mah": float(residual[-1]),
        "observed_start_subtracted_change_mah": float(observed[-1] - observed[0]),
        "simulated_start_subtracted_change_mah": float(simulated[-1] - simulated[0]),
        "start_subtracted_increment_error_mah": float(
            (simulated[-1] - simulated[0]) - (observed[-1] - observed[0])
        ),
        "curve_rmse_mah": float(np.sqrt(np.mean(residual**2))),
        "curve_mae_mah": float(np.mean(np.abs(residual))),
        "curve_signed_bias_mah": float(np.mean(residual)),
    }
