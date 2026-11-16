"""MSCC 4D action validation and literature M/D/H protocol rewriting helpers."""

from __future__ import annotations

import math
from collections.abc import Sequence
from numbers import Real
from typing import Any

import numpy as np


MSCC_ACTION_BOUNDS: tuple[tuple[float, float], ...] = (
    (0.5, 2.0),
    (0.5, 2.0),
    (0.5, 1.5),
    (0.5, 1.0),
)

# Canonical 4-stage SOC envelope (10->20->40->60->80%, then 4.2V CV to 0.175A, 1C->10%).
DEFAULT_MSCC_ACTION: tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0)

# Literature Joule/MJ1 M/D/H protocols rewritten onto the 4D MSCC C-rate envelope.
# Note: M/D/H differ in CC1/CV1 cutoffs in Table S19 / Methods (M: 0.5C to 3.8V + CV1 + 0.5C to 4.2V;
# D: 2.0C to 3.9V + CV1 + 0.5C to 4.2V; H: 2.0C to 4.0V + CV1 + 0.5C to 4.2V), whereas MSCC switches
# strictly at SOC milestones [10->20->40->60->80%] up to 4.2V with no intermediate CV1 hold.
MDH_TO_MSCC_ACTIONS: dict[str, tuple[float, float, float, float]] = {
    "M": (0.5, 0.5, 0.5, 0.5),
    "D": (2.0, 2.0, 0.5, 0.5),
    "H": (2.0, 2.0, 1.5, 0.5),
}

MDH_REWRITE_NOTES: dict[str, str] = {
    "M": "0.5C across 10->80% SOC; omits intermediate 3.8V CV1 hold from Table S19",
    "D": "high-rate 2.0C in 10->40% SOC then 0.5C in 40->80% SOC approximating 3.9V CC1+CV1+0.5C CC2",
    "H": "high-rate 2.0C in 10->40% SOC + 1.5C in 40->60% SOC then 0.5C approximating 4.0V CC1+CV1+0.5C CC2",
}


def validate_mscc_action(action: Sequence[float]) -> tuple[float, float, float, float]:
    """Validate the four rated-capacity C-rates used by one MSCC cycle."""
    if isinstance(action, (str, bytes)):
        raise ValueError("action must contain exactly four C-rates")
    try:
        values = tuple(action)
    except TypeError as exc:
        raise ValueError("action must contain exactly four C-rates") from exc
    if len(values) != 4:
        raise ValueError("action must contain exactly four C-rates")
    rates: list[float] = []
    for index, (value, (lower, upper)) in enumerate(zip(values, MSCC_ACTION_BOUNDS, strict=True)):
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
            raise ValueError(f"action[{index}] must be a finite real C-rate")
        rate = float(value)
        if not math.isfinite(rate) or rate < lower or rate > upper:
            raise ValueError(f"action[{index}] must be within [{lower:g}, {upper:g}] C")
        rates.append(rate)
    return tuple(rates)  # type: ignore[return-value]


def mdh_to_mscc_action(protocol_code: str) -> tuple[tuple[float, float, float, float], dict[str, Any]]:
    """Map literature Joule MJ1 protocol code (M/D/H) onto 4D MSCC [C1, C2, C3, C4]."""
    code = str(protocol_code).strip().upper()
    if code not in MDH_TO_MSCC_ACTIONS:
        raise ValueError(f"mdh_protocol must be one of ('M', 'D', 'H'), got {protocol_code!r}")
    mapped = validate_mscc_action(MDH_TO_MSCC_ACTIONS[code])
    return mapped, {
        "source_protocol": code,
        "mapped_mscc_action": list(mapped),
        "exact_waveform_match": False,
        "note": MDH_REWRITE_NOTES[code],
    }


def resolve_mscc_action(
    *,
    action: Sequence[float] | None = None,
    mdh_protocol: str | None = None,
) -> tuple[tuple[float, float, float, float], dict[str, Any]]:
    """Resolve either an explicit 4D MSCC action or a literature M/D/H protocol code."""
    if action is not None and mdh_protocol is not None:
        raise ValueError("specify at most one of action or mdh_protocol")
    if mdh_protocol is not None:
        return mdh_to_mscc_action(mdh_protocol)
    chosen = DEFAULT_MSCC_ACTION if action is None else validate_mscc_action(action)
    return chosen, {
        "source_protocol": "MSCC_EXPLICIT",
        "mapped_mscc_action": list(chosen),
        "exact_waveform_match": True,
        "note": "explicit 4D MSCC C-rate action",
    }


def expand_mscc_schedule(
    *,
    cycles: int = 100,
    action: Sequence[float] | None = None,
    mdh_protocol: str | None = None,
    action_schedule: Sequence[Sequence[float]] | None = None,
) -> tuple[tuple[tuple[float, float, float, float], ...], dict[str, Any]]:
    """Expand per-cycle MSCC schedule from explicit schedule, 4D action, or rewritten M/D/H code."""
    if isinstance(cycles, bool) or not isinstance(cycles, int) or cycles <= 0:
        raise ValueError(f"cycles must be a positive integer, got {cycles!r}")
    if action_schedule is not None:
        if action is not None or mdh_protocol is not None:
            raise ValueError("action_schedule cannot be combined with action or mdh_protocol")
        rows = tuple(validate_mscc_action(item) for item in action_schedule)
        if len(rows) != cycles:
            raise ValueError(f"action_schedule length {len(rows)} != cycles {cycles}")
        return rows, {
            "source_protocol": "MSCC_SCHEDULE",
            "cycle_count": cycles,
            "exact_waveform_match": True,
            "note": "explicit per-cycle MSCC schedule",
        }
    resolved, meta = resolve_mscc_action(action=action, mdh_protocol=mdh_protocol)
    return (resolved,) * cycles, {**meta, "cycle_count": cycles}
