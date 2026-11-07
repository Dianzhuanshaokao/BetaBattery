"""Fixed 19D physical summary of the registered 488D 7D difference observation.

The 488D vector is far too wide to learn a 7D conditional density from tens of
candidate simulations. This module projects it onto a fixed, physically
interpretable linear summary: capacity checkpoints and fade slopes, RPT
capacities, and pulse-resistance level/span features. Every feature is a linear
combination of the 488D difference, so the registered working-error covariance
projects exactly through the same operator.

The operator is fixed by the registered block layout; it is not fitted on real
curves and has no free parameters. Missing source/prediction entries invalidate
any feature whose weights touch them.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

CAPACITY_BLOCK = 399
RPT_BLOCK = 4
PULSE_0P5C_BLOCK = 51
PULSE_0P1C_BLOCK = 34
OBSERVATION_DIMENSION = CAPACITY_BLOCK + RPT_BLOCK + PULSE_0P5C_BLOCK + PULSE_0P1C_BLOCK

CAPACITY_CYCLE_RANGE = (102, 500)
CAPACITY_REFERENCE_CYCLE = 101
RPT_TARGET_CYCLES = (200, 300, 400, 500)
PULSE_0P5C_TARGET_CYCLES = (200, 300, 400)
PULSE_0P1C_TARGET_CYCLES = (300, 400)
PULSE_SOC_POINTS = 17

_CAPACITY_OFFSET = 0
_RPT_OFFSET = CAPACITY_BLOCK
_PULSE_0P5C_OFFSET = _RPT_OFFSET + RPT_BLOCK
_PULSE_0P1C_OFFSET = _PULSE_0P5C_OFFSET + PULSE_0P5C_BLOCK

FEATURE_NAMES = (
    "m_capacity_200",
    "m_capacity_300",
    "m_capacity_400",
    "m_capacity_500",
    "m_capacity_slope_200_300",
    "m_capacity_slope_300_400",
    "m_capacity_slope_400_500",
    "rpt_capacity_200",
    "rpt_capacity_300",
    "rpt_capacity_400",
    "rpt_capacity_500",
    "pulse_r_0p5c_mean_200",
    "pulse_r_0p5c_mean_300",
    "pulse_r_0p5c_mean_400",
    "pulse_r_0p5c_soc_span_200",
    "pulse_r_0p5c_soc_span_300",
    "pulse_r_0p5c_soc_span_400",
    "pulse_r_0p1c_mean_300",
    "pulse_r_0p1c_mean_400",
)
FEATURE_UNITS = (
    "Ah", "Ah", "Ah", "Ah",
    "Ah/cycle", "Ah/cycle", "Ah/cycle",
    "Ah", "Ah", "Ah", "Ah",
    "ohm", "ohm", "ohm",
    "ohm", "ohm", "ohm",
    "ohm", "ohm",
)
SUMMARY_DIMENSION = len(FEATURE_NAMES)
SUMMARY_OPERATOR_SHA256 = None  # filled by summary_operator_sha256()


def _capacity_index(cycle: int) -> int:
    if not CAPACITY_CYCLE_RANGE[0] <= cycle <= CAPACITY_CYCLE_RANGE[1]:
        raise ValueError(f"cycle {cycle} is outside the registered capacity block")
    return _CAPACITY_OFFSET + cycle - CAPACITY_CYCLE_RANGE[0]


def summary_operator() -> np.ndarray:
    """Return the fixed (19, 488) linear summary operator."""
    operator = np.zeros((SUMMARY_DIMENSION, OBSERVATION_DIMENSION), dtype=np.float64)
    row = 0
    checkpoints = []
    for cycle in (200, 300, 400, 500):
        index = _capacity_index(cycle)
        operator[row, index] = 1.0
        checkpoints.append(index)
        row += 1
    for left, right in zip(checkpoints[:-1], checkpoints[1:], strict=True):
        operator[row, right] = 1.0 / 100.0
        operator[row, left] = -1.0 / 100.0
        row += 1
    for offset, cycle in enumerate(RPT_TARGET_CYCLES):
        if cycle not in (200, 300, 400, 500):
            raise ValueError(f"unregistered RPT cycle {cycle}")
        operator[row, _RPT_OFFSET + offset] = 1.0
        row += 1
    for block, cycle in enumerate(PULSE_0P5C_TARGET_CYCLES):
        start = _PULSE_0P5C_OFFSET + block * PULSE_SOC_POINTS
        stop = start + PULSE_SOC_POINTS
        operator[row, start:stop] = 1.0 / PULSE_SOC_POINTS
        row += 1
    for block, cycle in enumerate(PULSE_0P5C_TARGET_CYCLES):
        start = _PULSE_0P5C_OFFSET + block * PULSE_SOC_POINTS
        stop = start + PULSE_SOC_POINTS
        operator[row, start:start + 3] = -1.0 / 3.0
        operator[row, stop - 3:stop] = 1.0 / 3.0
        row += 1
    for block, cycle in enumerate(PULSE_0P1C_TARGET_CYCLES):
        start = _PULSE_0P1C_OFFSET + block * PULSE_SOC_POINTS
        stop = start + PULSE_SOC_POINTS
        operator[row, start:stop] = 1.0 / PULSE_SOC_POINTS
        row += 1
    if row != SUMMARY_DIMENSION:
        raise RuntimeError("summary operator row count drifted from FEATURE_NAMES")
    return operator


def summarize(difference, mask=None) -> tuple[np.ndarray, np.ndarray]:
    """Project one 488D difference onto the fixed summary.

    Returns ``(values, valid)``: values are NaN where any contributing element is
    missing; ``valid`` is the boolean feature mask. Both have length 19.
    """
    array = np.asarray(difference, dtype=np.float64)
    if array.shape != (OBSERVATION_DIMENSION,):
        raise ValueError(f"difference must have shape ({OBSERVATION_DIMENSION},)")
    if mask is None:
        mask = np.ones(OBSERVATION_DIMENSION, dtype=bool)
    mask = np.asarray(mask, dtype=bool)
    if mask.shape != array.shape:
        raise ValueError("difference mask must match the 488D observation")
    if not np.all(np.isfinite(array[mask])):
        raise ValueError("difference contains non-finite entries in available positions")
    operator = summary_operator()
    weights = operator != 0.0
    valid = ~np.any(weights & ~mask[None, :], axis=1)
    # Dense products turn 0 * NaN into NaN, so unavailable entries are zeroed
    # before projection and their features are invalidated explicitly.
    values = operator @ np.where(mask, array, 0.0)
    values[~valid] = np.nan
    return values, valid


def summary_covariance(working_error_cholesky) -> np.ndarray:
    """Project the registered working-error factor onto the summary."""
    factor = np.asarray(working_error_cholesky, dtype=np.float64)
    if factor.shape != (OBSERVATION_DIMENSION, OBSERVATION_DIMENSION):
        raise ValueError("working-error Cholesky factor must be 488x488")
    operator = summary_operator()
    projected = operator @ factor
    covariance = projected @ projected.T
    return 0.5 * (covariance + covariance.T)


def summary_operator_sha256() -> str:
    import hashlib

    return hashlib.sha256(np.ascontiguousarray(summary_operator()).tobytes()).hexdigest()


SUMMARY_OPERATOR_SHA256 = summary_operator_sha256()


# --- Single-RPT subset -------------------------------------------------------
# The capacity history is read from the per-cycle series, so it does not require
# an RPT. The chosen RPT contributes its capacity and (where the frozen layout
# has them) its pulse resistance features. RPT500 has no pulse resistance in the
# source contract and therefore cannot support the pulse subset.
_SINGLE_RPT_FEATURES = {
    200: (
        "m_capacity_200", "m_capacity_300", "m_capacity_400", "m_capacity_500",
        "m_capacity_slope_200_300", "m_capacity_slope_300_400", "m_capacity_slope_400_500",
        "rpt_capacity_200",
        "pulse_r_0p5c_mean_200", "pulse_r_0p5c_soc_span_200",
    ),
    300: (
        "m_capacity_200", "m_capacity_300", "m_capacity_400", "m_capacity_500",
        "m_capacity_slope_200_300", "m_capacity_slope_300_400", "m_capacity_slope_400_500",
        "rpt_capacity_300",
        "pulse_r_0p5c_mean_300", "pulse_r_0p5c_soc_span_300", "pulse_r_0p1c_mean_300",
    ),
    400: (
        "m_capacity_200", "m_capacity_300", "m_capacity_400", "m_capacity_500",
        "m_capacity_slope_200_300", "m_capacity_slope_300_400", "m_capacity_slope_400_500",
        "rpt_capacity_400",
        "pulse_r_0p5c_mean_400", "pulse_r_0p5c_soc_span_400", "pulse_r_0p1c_mean_400",
    ),
    500: (
        "m_capacity_200", "m_capacity_300", "m_capacity_400", "m_capacity_500",
        "m_capacity_slope_200_300", "m_capacity_slope_300_400", "m_capacity_slope_400_500",
        "rpt_capacity_500",
    ),
}
SINGLE_RPT_CYCLES = tuple(sorted(_SINGLE_RPT_FEATURES))


def single_rpt_feature_names(rpt_cycle: int) -> tuple[str, ...]:
    if rpt_cycle not in _SINGLE_RPT_FEATURES:
        raise ValueError(f"RPT {rpt_cycle} has no registered single-RPT summary")
    return _SINGLE_RPT_FEATURES[rpt_cycle]


def single_rpt_indices(rpt_cycle: int) -> tuple[int, ...]:
    names = single_rpt_feature_names(rpt_cycle)
    return tuple(FEATURE_NAMES.index(name) for name in names)


def single_rpt_operator(rpt_cycle: int) -> np.ndarray:
    """Return the rows of the 19D operator used by one RPT checkpoint."""
    return summary_operator()[list(single_rpt_indices(rpt_cycle))]


def summarize_single_rpt(difference, mask=None, *, rpt_cycle: int):
    """Project one 488D difference onto the single-RPT subset."""
    values, valid = summarize(difference, mask)
    indices = list(single_rpt_indices(rpt_cycle))
    return values[indices], valid[indices]


def single_rpt_operator_sha256(rpt_cycle: int) -> str:
    import hashlib

    return hashlib.sha256(np.ascontiguousarray(single_rpt_operator(rpt_cycle)).tobytes()).hexdigest()
