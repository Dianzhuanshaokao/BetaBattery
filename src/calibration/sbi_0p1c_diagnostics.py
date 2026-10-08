"""Descriptive Q-V discrepancies and necessary solid-inventory limits, no solve."""

import numpy as np
import pybamm

from calibration.sbi_0p1c_prior import domain_diagnostics
from configs.cell_specs import lg_mj1_spec as mj1


def solid_inventory_limits(coordinates, config):
    """Charge ceilings for the closed constant-SEI snapshot, not a new prior.

    An electrode's initial solid lithium or vacant sites can limit discharge.
    Passing these ceilings is necessary, not sufficient for a voltage curve fit;
    gradients, polarization and the voltage/current events can terminate earlier.
    """
    values = np.asarray(coordinates, dtype=float)
    if not domain_diagnostics(values, config)["valid"].all():
        raise ValueError("inventory diagnostic requires coordinates in the joint prior domain")
    # LithiumIonParameters.F uses this constant; the spec's rounded FARADAY
    # is not injected into the forward model's fundamental constants.
    faraday = float(pybamm.constants.F.evaluate())
    negative_full = mj1.AREA * mj1.L_N * mj1.CS_MAX_N * faraday / 3600
    positive_full = mj1.AREA * mj1.L_P * mj1.CS_MAX_P * faraday / 3600
    negative = negative_full * values[:, 7] * values[:, 9]
    positive = positive_full * values[:, 8] * (1 - values[:, 10])
    return {"negative_initial_capacity_ah": negative,
            "positive_vacancy_capacity_ah": positive,
            "capacity_ceiling_ah": np.minimum(negative, positive)}


def _physical_qv(observation, config):
    values = np.asarray(observation)
    if (values.shape != (100, 2) or values.dtype != np.float32
            or not np.isfinite(values).all()):
        raise ValueError("expected a finite (100,2) float32 observation")
    protocol = config["protocol"]
    q = values[:, 0].astype(float) * protocol["nominal_capacity_ah"]
    v = values[:, 1].astype(float) * (protocol["upper_voltage_v"] - protocol["lower_voltage_v"]) + protocol["lower_voltage_v"]
    if q[0] != 0 or np.any(np.diff(q) <= 0):
        raise ValueError("observation requires zero start and strictly increasing capacity")
    return q, v


def qv_pair_metrics(measured, simulated, config):
    """Separate Ah and V discrepancies on shared physical capacity, no weighting.

    Use only the measured grid points inside the simulated capacity range. Always
    report that overlap so a short curve cannot masquerade as a full-curve fit.
    No noise model, fit threshold, objective or posterior is defined here.
    """
    q_measured, v_measured = _physical_qv(measured, config)
    q_simulated, v_simulated = _physical_qv(simulated, config)
    common = (q_measured >= q_simulated[0]) & (q_measured <= q_simulated[-1])
    difference = np.interp(q_measured[common], q_simulated, v_simulated) - v_measured[common]
    return {"measured_capacity_ah": float(q_measured[-1]),
            "simulated_capacity_ah": float(q_simulated[-1]),
            "capacity_delta_ah": float(q_simulated[-1] - q_measured[-1]),
            "initial_voltage_delta_v": float(v_simulated[0] - v_measured[0]),
            "voltage_rmse_v": float(np.sqrt(np.mean(difference**2))),
            "mean_voltage_delta_v": float(difference.mean()),
            "common_capacity_point_count": int(common.sum()),
            "common_capacity_point_fraction": float(common.mean()),
            "full_measured_capacity_covered": bool(q_simulated[-1] >= q_measured[-1])}


def qv_residual_components(measured, simulated, config):
    """Expose start/body squared-error contributions without changing the grid."""
    q, v = _physical_qv(measured, config)
    qs, vs = _physical_qv(simulated, config)
    common = (q >= qs[0]) & (q <= qs[-1])
    residual = np.interp(q[common], qs, vs) - v[common]
    squared_sum = float(np.sum(residual**2))
    return {"common_point_count": len(residual),
            "start_voltage_residual_v": float(residual[0]),
            "squared_voltage_error_sum_v2": squared_sum,
            "start_squared_error_fraction": float(residual[0]**2 / squared_sum) if squared_sum else None,
            "remaining_common_voltage_rmse_v": float(np.sqrt(np.mean(residual[1:]**2))) if len(residual) > 1 else None}


def pareto_curve_start_indices(curve_rmse_v, initial_abs_residual_v):
    """Descriptive two-criterion frontier, no weighting or prior conditioning.

    Positive infinity represents an unsupported/unscored candidate. Exact ties
    keep every original identity, ordered by curve RMS, start error, then index.
    """
    curve, start = np.asarray(curve_rmse_v, dtype=float), np.asarray(initial_abs_residual_v, dtype=float)
    if (curve.ndim != 1 or start.shape != curve.shape or np.isnan(curve).any()
            or np.isnan(start).any() or np.any(curve < 0) or np.any(start < 0)):
        raise ValueError("diagnostic coordinates must be equally sized nonnegative vectors")
    indices = np.flatnonzero(np.isfinite(curve) & np.isfinite(start))
    indices = indices[np.lexsort((indices, start[indices], curve[indices]))]
    frontier, best_start, best_curve = [], np.inf, np.inf
    for i in indices:
        if start[i] < best_start:
            frontier.append(i)
            best_start, best_curve = start[i], curve[i]
        elif start[i] == best_start and curve[i] == best_curve:
            frontier.append(i)
    return np.asarray(frontier, dtype=int)
