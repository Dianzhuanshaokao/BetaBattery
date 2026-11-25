"""Shared Decimal capacity gates for MSCC reload and endpoint acceptance."""

from __future__ import annotations

from decimal import Decimal, InvalidOperation
from typing import Any


CAPACITY_TOLERANCE_AH = Decimal("0.005")


def _finite_decimal(value: Any) -> Decimal | None:
    try:
        result = Decimal(str(value))
    except (InvalidOperation, TypeError, ValueError):
        return None
    return result if result.is_finite() else None


def capacity_error_ah(q_actual_ah: Any, q_reference_ah: Any) -> Decimal | None:
    """Return ``q_actual - q_reference`` from the displayed decimal values."""
    actual = _finite_decimal(q_actual_ah)
    reference = _finite_decimal(q_reference_ah)
    if actual is None or reference is None:
        return None
    return actual - reference


def passes_capacity_tolerance(
    q_actual_ah: Any,
    q_reference_ah: Any,
    *,
    tolerance_ah: Any = CAPACITY_TOLERANCE_AH,
) -> bool:
    """Apply the strict ``abs(actual - reference) < tolerance`` gate."""
    error = capacity_error_ah(q_actual_ah, q_reference_ah)
    tolerance = _finite_decimal(tolerance_ah)
    return bool(error is not None and tolerance is not None and tolerance > 0 and abs(error) < tolerance)

