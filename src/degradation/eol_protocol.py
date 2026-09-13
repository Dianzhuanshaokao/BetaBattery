"""CCCV and MSCCCV full-cycle protocols for Gate 2B lifecycle runs."""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np

from degradation.transition_audit import CANONICAL_ACTION_HIGH, CANONICAL_ACTION_LOW
from lifecycle.contracts import LifecycleAction


def validate_protocol_action(
    protocol_family: str,
    action: LifecycleAction,
    config: Mapping[str, Any],
) -> None:
    values = np.asarray(action.to_array(), dtype=np.float64)
    if not np.all(np.isfinite(values)):
        raise ValueError("Charging action must contain only finite values")
    if protocol_family == "cccv":
        if not np.allclose(values, values[0], rtol=0.0, atol=1e-12):
            raise ValueError("CCCV action must contain four equal rates")
        low, high = (float(value) for value in config["cccv_rate_bounds"])
        if values[0] < low or values[0] > high:
            raise ValueError(f"CCCV rate must be within [{low:g}, {high:g}]C")
        return
    if protocol_family == "mscccv":
        if np.any(values < CANONICAL_ACTION_LOW) or np.any(values > CANONICAL_ACTION_HIGH):
            raise ValueError("MSCCCV action falls outside canonical bounds")
        return
    raise ValueError(f"Unsupported protocol family: {protocol_family}")


def build_charge_steps(
    protocol_family: str,
    action: LifecycleAction,
    config: Mapping[str, Any],
) -> tuple[str, ...]:
    validate_protocol_action(protocol_family, action, config)
    upper_voltage = float(config["upper_voltage_v"])
    cutoff_current = float(config["cv_cutoff_a"])
    rates = action.to_array()
    if protocol_family == "cccv":
        return (
            f"Charge at {rates[0]:g}C until {upper_voltage:g}V",
            f"Hold at {upper_voltage:g}V until {cutoff_current:g}A",
        )

    steps = tuple(
        f"Charge at {rate:g}C for {0.2 / rate:.6f} hours or until {upper_voltage:g}V"
        for rate in rates
    )
    return steps + (
        f"Charge at {rates[-1]:g}C until {upper_voltage:g}V",
        f"Hold at {upper_voltage:g}V until {cutoff_current:g}A",
    )


def build_full_cycle_steps(
    protocol_family: str,
    action: LifecycleAction,
    config: Mapping[str, Any],
) -> tuple[str, ...]:
    charge_steps = build_charge_steps(protocol_family, action, config)
    rest_minutes = float(config["rest_minutes"])
    discharge_rate = float(config["discharge_c_rate"])
    lower_voltage = float(config["lower_voltage_v"])
    return charge_steps + (
        f"Rest for {rest_minutes:g} minutes",
        f"Discharge at {discharge_rate:g}C until {lower_voltage:g}V",
        f"Rest for {rest_minutes:g} minutes",
    )
