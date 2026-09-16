from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import pybamm
from scipy.optimize import least_squares


@dataclass(frozen=True)
class OCVFitResult:
    checkpoint: int
    q_ne_ah: float
    q_pe_ah: float
    lithium_inventory_ah: float
    rmse_v: float
    success: bool
    x_full: float
    x_empty: float
    y_full: float
    y_empty: float
    voltage_offset_v: float


from typing import Callable, Any


def wrap_ocp_function(func: Any) -> Callable:
    """Wrap a PyBaMM OCP function or interpolant to ensure it evaluates to a float or numpy array."""
    def _wrapped(stoich: Any) -> Any:
        val = func(stoich)
        if hasattr(val, "evaluate"):
            val = val.evaluate()
        if np.isscalar(stoich):
            return float(val) if np.isscalar(val) else float(np.asarray(val).item())
        return np.asarray(val, dtype=float)

    return _wrapped


def get_ocp_functions(parameter_set: str = "Marquis2019") -> tuple[Callable, Callable]:
    """Retrieve wrapped negative and positive OCP functions for a specified PyBaMM parameter set."""
    params = pybamm.ParameterValues(parameter_set)
    neg = wrap_ocp_function(params["Negative electrode OCP [V]"])
    pos = wrap_ocp_function(params["Positive electrode OCP [V]"])
    return neg, pos


def marquis2019_ocp_functions() -> tuple[Callable, Callable]:
    return get_ocp_functions("Marquis2019")


def full_cell_ocv_from_windows(
    q_ah: np.ndarray,
    x_full: float,
    x_empty: float,
    y_full: float,
    y_empty: float,
    negative_ocp=None,
    positive_ocp=None,
    ocp_parameter_set: str = "Marquis2019",
) -> np.ndarray:
    if negative_ocp is None or positive_ocp is None:
        neg_fn, pos_fn = get_ocp_functions(ocp_parameter_set)
        negative_ocp = negative_ocp or neg_fn
        positive_ocp = positive_ocp or pos_fn
    negative_ocp = wrap_ocp_function(negative_ocp)
    positive_ocp = wrap_ocp_function(positive_ocp)
    q = np.asarray(q_ah, dtype=float)
    q_span = float(np.nanmax(q) - np.nanmin(q))
    if q_span <= 0:
        raise ValueError("OCV curve capacity span must be positive")
    q_rel = q - float(np.nanmin(q))
    x = x_full - q_rel * (x_full - x_empty) / q_span
    y = y_full + q_rel * (y_empty - y_full) / q_span
    return np.asarray(positive_ocp(y) - negative_ocp(x), dtype=float)


def fit_degradation_modes_from_ocv_traces(
    traces: pd.DataFrame,
    nominal_capacity_ah: float | None = None,
    max_points: int = 120,
    ocp_parameter_set: str = "Marquis2019",
    negative_ocp: Any | None = None,
    positive_ocp: Any | None = None,
) -> pd.DataFrame:
    required = {"checkpoint", "capacity_ah", "voltage_v"}
    missing = required.difference(traces.columns)
    if missing:
        raise ValueError(f"OCV traces missing columns: {sorted(missing)}")

    if negative_ocp is None or positive_ocp is None:
        neg_fn, pos_fn = get_ocp_functions(ocp_parameter_set)
        negative_ocp = negative_ocp or neg_fn
        positive_ocp = positive_ocp or pos_fn
    negative_ocp = wrap_ocp_function(negative_ocp)
    positive_ocp = wrap_ocp_function(positive_ocp)
    results = []
    previous = None
    for checkpoint in sorted(traces["checkpoint"].unique()):
        trace = traces[traces["checkpoint"] == checkpoint]
        result = fit_single_ocv_trace(
            int(checkpoint),
            trace["capacity_ah"].to_numpy(dtype=float),
            trace["voltage_v"].to_numpy(dtype=float),
            negative_ocp,
            positive_ocp,
            previous=previous,
            max_points=max_points,
        )
        results.append(result)
        if result.success:
            previous = result

    if not results:
        return pd.DataFrame(
            columns=["checkpoint", "lli_pct", "lam_ne_pct", "lam_pe_pct", "ocv_fit_rmse_v"]
        )

    baseline = results[0]
    q_li_ref = max(float(baseline.lithium_inventory_ah), 1e-9)
    rows = []
    for result in results:
        rows.append(
            {
                "checkpoint": result.checkpoint,
                "lli_pct": _clip_pct(
                    100.0 * (baseline.lithium_inventory_ah - result.lithium_inventory_ah) / q_li_ref,
                ),
                "lam_ne_pct": _clip_pct(100.0 * (1.0 - result.q_ne_ah / max(baseline.q_ne_ah, 1e-9))),
                "lam_pe_pct": _clip_pct(100.0 * (1.0 - result.q_pe_ah / max(baseline.q_pe_ah, 1e-9))),
                "ocv_fit_rmse_v": result.rmse_v,
                "ocv_fit_voltage_offset_v": result.voltage_offset_v,
            }
        )
    return pd.DataFrame(rows)


def fit_single_ocv_trace(
    checkpoint: int,
    capacity_ah: np.ndarray,
    voltage_v: np.ndarray,
    negative_ocp,
    positive_ocp,
    previous: OCVFitResult | None = None,
    max_points: int = 400,
) -> OCVFitResult:
    q, voltage = _prepare_curve(capacity_ah, voltage_v, max_points)
    q_span = float(q[-1] - q[0])
    if q_span <= 0 or len(q) < 8:
        return _failed_result(checkpoint)

    initial = _initial_guess(previous)
    bounds = ([0.05, 0.40, 0.02, 0.40, -0.5], [0.99, 0.95, 0.95, 0.95, 0.5])
    opt = least_squares(
        _residual,
        initial,
        bounds=bounds,
        args=(q, voltage, negative_ocp, positive_ocp),
        loss="soft_l1",
        f_scale=0.01,
        max_nfev=250,
    )
    x_full, x_window, y_full, y_window, voltage_offset = opt.x
    x_empty = x_full - x_window
    y_empty = y_full + y_window
    if x_empty < 0.0 or y_empty > 1.0:
        return _failed_result(checkpoint)

    model = _model_voltage(q, opt.x, negative_ocp, positive_ocp)
    rmse = float(np.sqrt(np.mean((model - voltage) ** 2)))
    q_ne = q_span / max(x_window, 1e-9)
    q_pe = q_span / max(y_window, 1e-9)
    lithium_inventory = q_ne * x_full + q_pe * y_full
    return OCVFitResult(
        checkpoint=checkpoint,
        q_ne_ah=float(q_ne),
        q_pe_ah=float(q_pe),
        lithium_inventory_ah=float(lithium_inventory),
        rmse_v=rmse,
        success=bool(opt.success),
        x_full=float(x_full),
        x_empty=float(x_empty),
        y_full=float(y_full),
        y_empty=float(y_empty),
        voltage_offset_v=float(voltage_offset),
    )


def _ocp_pair(negative_ocp=None, positive_ocp=None, parameter_set="Marquis2019"):
    if negative_ocp is not None and positive_ocp is not None:
        return wrap_ocp_function(negative_ocp), wrap_ocp_function(positive_ocp)
    return get_ocp_functions(parameter_set)


def _prepare_curve(capacity_ah: np.ndarray, voltage_v: np.ndarray, max_points: int) -> tuple[np.ndarray, np.ndarray]:
    q = np.asarray(capacity_ah, dtype=float)
    voltage = np.asarray(voltage_v, dtype=float)
    valid = np.isfinite(q) & np.isfinite(voltage)
    q = q[valid]
    voltage = voltage[valid]
    order = np.argsort(q)
    q = q[order]
    voltage = voltage[order]
    q = q - q[0]
    if len(q) > max_points:
        indices = np.linspace(0, len(q) - 1, max_points).astype(int)
        q = q[indices]
        voltage = voltage[indices]
    return q, voltage


def _initial_guess(previous: OCVFitResult | None) -> np.ndarray:
    if previous is None or not previous.success:
        return np.array([0.90, 0.75, 0.20, 0.75, 0.0], dtype=float)
    return np.array(
        [
            np.clip(previous.x_full, 0.05, 0.99),
            np.clip(previous.x_full - previous.x_empty, 0.40, 0.95),
            np.clip(previous.y_full, 0.02, 0.95),
            np.clip(previous.y_empty - previous.y_full, 0.40, 0.95),
            np.clip(previous.voltage_offset_v, -0.5, 0.5),
        ],
        dtype=float,
    )


def _residual(params, q, voltage, negative_ocp, positive_ocp):
    x_full, x_window, y_full, y_window, _voltage_offset = params
    x_empty = x_full - x_window
    y_empty = y_full + y_window
    penalties = np.array(
        [
            max(0.0, 0.005 - x_empty),
            max(0.0, y_empty - 0.995),
            max(0.0, 0.005 - y_full),
            max(0.0, x_full - 0.995),
        ],
        dtype=float,
    )
    model = _model_voltage(q, params, negative_ocp, positive_ocp)
    return np.concatenate([model - voltage, 20.0 * penalties])


def _model_voltage(q, params, negative_ocp, positive_ocp):
    x_full, x_window, y_full, y_window, voltage_offset = params
    q_rel = q - q[0]
    q_span = max(float(q[-1] - q[0]), 1e-9)
    x = np.clip(x_full - q_rel * x_window / q_span, 1e-5, 0.99999)
    y = np.clip(y_full + q_rel * y_window / q_span, 1e-5, 0.99999)
    return np.asarray(positive_ocp(y) - negative_ocp(x), dtype=float) + voltage_offset


def _capacity_span(trace: pd.DataFrame) -> float:
    return float(trace["capacity_ah"].max() - trace["capacity_ah"].min())


def _clip_pct(value: float) -> float:
    if not np.isfinite(value):
        return 0.0
    return float(np.clip(value, 0.0, 100.0))


def _failed_result(checkpoint: int) -> OCVFitResult:
    return OCVFitResult(
        checkpoint=checkpoint,
        q_ne_ah=float("nan"),
        q_pe_ah=float("nan"),
        lithium_inventory_ah=float("nan"),
        rmse_v=float("nan"),
        success=False,
        x_full=float("nan"),
        x_empty=float("nan"),
        y_full=float("nan"),
        y_empty=float("nan"),
        voltage_offset_v=float("nan"),
    )
