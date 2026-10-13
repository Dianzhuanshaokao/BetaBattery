"""Deterministic one-parameter capacity calibration for the Oxford pouch model."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Callable


@dataclass(frozen=True)
class CapacityCalibrationResult:
    effective_electrode_width_m: float
    capacity_ah: float
    target_capacity_ah: float
    relative_error: float
    iterations: int
    lower_bound_m: float
    upper_bound_m: float

    def to_dict(self) -> dict[str, float | int]:
        return asdict(self)


def calibrate_effective_width(
    capacity_fn: Callable[[float], float],
    target_ah: float,
    bounds_m: tuple[float, float],
    relative_tolerance: float,
    max_iterations: int = 20,
) -> CapacityCalibrationResult:
    lower, upper = (float(value) for value in bounds_m)
    target = float(target_ah)
    tolerance = float(relative_tolerance)
    if not 0.0 < lower < upper:
        raise ValueError("Effective-width bounds must be positive and increasing")
    if target <= 0.0 or tolerance <= 0.0 or max_iterations < 1:
        raise ValueError("Target, tolerance, and iteration budget must be positive")

    lower_capacity = float(capacity_fn(lower))
    upper_capacity = float(capacity_fn(upper))
    if lower_capacity > upper_capacity:
        raise ValueError("Capacity function must increase over the effective-width bounds")
    if not lower_capacity <= target <= upper_capacity:
        raise ValueError(
            f"Target capacity {target:g} Ah is not bracketed by "
            f"[{lower_capacity:g}, {upper_capacity:g}] Ah"
        )

    best_width = lower
    best_capacity = lower_capacity
    for iteration in range(1, int(max_iterations) + 1):
        midpoint = 0.5 * (lower + upper)
        capacity = float(capacity_fn(midpoint))
        relative_error = abs(capacity - target) / target
        if relative_error < abs(best_capacity - target) / target:
            best_width, best_capacity = midpoint, capacity
        if relative_error <= tolerance:
            return CapacityCalibrationResult(
                effective_electrode_width_m=midpoint,
                capacity_ah=capacity,
                target_capacity_ah=target,
                relative_error=relative_error,
                iterations=iteration,
                lower_bound_m=float(bounds_m[0]),
                upper_bound_m=float(bounds_m[1]),
            )
        if capacity < target:
            lower = midpoint
        else:
            upper = midpoint

    best_error = abs(best_capacity - target) / target
    raise RuntimeError(
        f"Effective-width calibration did not reach relative tolerance {tolerance:g}; "
        f"best error was {best_error:g}"
    )
