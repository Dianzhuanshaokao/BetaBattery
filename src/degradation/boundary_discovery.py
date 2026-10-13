"""Deterministic Route A Gate 2A boundary-discovery cases and summaries."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from lifecycle.contracts import LifecycleAction, LifecycleState


CANONICAL_ACTION_LOW = np.asarray([0.5, 0.5, 0.5, 0.4], dtype=np.float64)
CANONICAL_ACTION_HIGH = np.asarray([3.0, 2.5, 2.0, 1.5], dtype=np.float64)
BOUNDARY_REGIMES = ("bol_nominal", "mid_cold", "eol_cold")


@dataclass(frozen=True)
class BoundaryCase:
    """One deterministic state/action pair in the Gate 2A matrix."""

    case_id: str
    regime: str
    state: LifecycleState
    action: LifecycleAction


def build_boundary_actions() -> list[LifecycleAction]:
    """Return the fixed 16-action stress matrix used by Gate 2A.

    The matrix includes both hyper-rectangle corners, each single-stage upper
    bound, pair/triple-stage stress combinations, and one interior midpoint.
    It deliberately contains no random sampling so that a rerun is exactly
    comparable across machines and solver versions.
    """

    raw_actions = (
        (0.5, 0.5, 0.5, 0.4),
        (3.0, 2.5, 2.0, 1.5),
        (3.0, 0.5, 0.5, 0.4),
        (0.5, 2.5, 0.5, 0.4),
        (0.5, 0.5, 2.0, 0.4),
        (0.5, 0.5, 0.5, 1.5),
        (3.0, 2.5, 0.5, 0.4),
        (3.0, 0.5, 2.0, 0.4),
        (3.0, 0.5, 0.5, 1.5),
        (0.5, 2.5, 2.0, 0.4),
        (0.5, 2.5, 0.5, 1.5),
        (0.5, 0.5, 2.0, 1.5),
        (3.0, 2.5, 2.0, 0.4),
        (3.0, 0.5, 2.0, 1.5),
        (0.5, 2.5, 2.0, 1.5),
        (1.75, 1.5, 1.25, 0.95),
    )
    actions = [LifecycleAction.from_array(values) for values in raw_actions]
    action_array = np.asarray([action.to_array() for action in actions], dtype=np.float64)
    if np.unique(action_array, axis=0).shape[0] != len(actions):
        raise RuntimeError("Gate 2A action matrix contains duplicate actions")
    if np.any(action_array < CANONICAL_ACTION_LOW) or np.any(action_array > CANONICAL_ACTION_HIGH):
        raise RuntimeError("Gate 2A action matrix violates the canonical action contract")
    return actions


def build_boundary_states() -> dict[str, LifecycleState]:
    """Return the three deterministic degradation/temperature regimes."""

    return {
        "bol_nominal": LifecycleState(
            soh=100.0,
            resistance_ohm=0.030,
            temperature_k=298.15,
            throughput_ah=0.0,
            lli_pct=0.0,
            lam_ne_pct=0.0,
            lam_pe_pct=0.0,
            soh_trend=0.0,
            resistance_trend=0.0,
            uncertainty_score=0.0,
        ),
        "mid_cold": LifecycleState(
            soh=90.0,
            resistance_ohm=0.040,
            temperature_k=293.15,
            throughput_ah=185.0,
            lli_pct=7.5,
            lam_ne_pct=5.0,
            lam_pe_pct=4.0,
            soh_trend=-0.015,
            resistance_trend=1.0e-5,
            uncertainty_score=0.0,
        ),
        "eol_cold": LifecycleState(
            soh=80.0,
            resistance_ohm=0.050,
            temperature_k=293.15,
            throughput_ah=370.0,
            lli_pct=15.0,
            lam_ne_pct=10.0,
            lam_pe_pct=8.0,
            soh_trend=-0.020,
            resistance_trend=2.0e-5,
            uncertainty_score=0.0,
        ),
    }


def build_boundary_cases() -> list[BoundaryCase]:
    """Build the deterministic 3-regime by 16-action Gate 2A matrix."""

    states = build_boundary_states()
    actions = build_boundary_actions()
    return [
        BoundaryCase(
            case_id=f"{regime}_{index:02d}",
            regime=regime,
            state=states[regime],
            action=action,
        )
        for regime in BOUNDARY_REGIMES
        for index, action in enumerate(actions)
    ]


def build_low_ambient_boundary_cases(ambient_temperature_k: float = 283.15) -> list[BoundaryCase]:
    """Build the approved 32-case low-ambient extension matrix.

    The degradation fields and actions are intentionally reused from the Gate
    2A MID/EOL regimes; only the initial and ambient temperature are changed.
    """

    ambient_temperature_k = float(ambient_temperature_k)
    if not np.isfinite(ambient_temperature_k) or ambient_temperature_k <= 0.0:
        raise ValueError("ambient_temperature_k must be finite and greater than 0 K")
    base_states = build_boundary_states()
    ambient_label = f"{ambient_temperature_k:.0f}k"
    state_specs = (
        (f"mid_low_ambient_{ambient_label}", "mid_cold"),
        (f"eol_low_ambient_{ambient_label}", "eol_cold"),
    )
    actions = build_boundary_actions()
    cases: list[BoundaryCase] = []
    for regime, base_regime in state_specs:
        base_state = base_states[base_regime]
        state = LifecycleState(
            soh=base_state.soh,
            resistance_ohm=base_state.resistance_ohm,
            temperature_k=ambient_temperature_k,
            throughput_ah=base_state.throughput_ah,
            lli_pct=base_state.lli_pct,
            lam_ne_pct=base_state.lam_ne_pct,
            lam_pe_pct=base_state.lam_pe_pct,
            soh_trend=base_state.soh_trend,
            resistance_trend=base_state.resistance_trend,
            uncertainty_score=base_state.uncertainty_score,
        )
        cases.extend(
            BoundaryCase(
                case_id=f"{regime}_{index:02d}",
                regime=regime,
                state=state,
                action=action,
            )
            for index, action in enumerate(actions)
        )
    return cases


def summarize_boundary_arrays(
    diagnostics: Any,
    risks: Any,
    priv_obs: Any,
    *,
    time_reference_h: float = 1.15,
    time_tolerance_h: float = 0.08,
    temperature_limit_k: float = 318.15,
) -> dict[str, Any]:
    """Summarize physical excitation and boundary coverage for Gate 2A.

    This function is intentionally independent of PyBaMM and can therefore be
    unit-tested with small fixtures. ``safety_excitation_pass`` is strict: both
    signs of plating overpotential and at least one non-zero plating-risk label
    must be observed.
    """

    diagnostics_array = np.asarray(diagnostics, dtype=np.float64)
    risks_array = np.asarray(risks, dtype=np.float64)
    priv_obs_array = np.asarray(priv_obs, dtype=np.float64)
    if diagnostics_array.ndim != 2 or diagnostics_array.shape[1] < 3:
        raise ValueError(f"diagnostics must have shape (n, >=3), got {diagnostics_array.shape}")
    if risks_array.ndim != 2 or risks_array.shape[1] < 2:
        raise ValueError(f"risks must have shape (n, >=2), got {risks_array.shape}")
    if priv_obs_array.ndim != 2 or priv_obs_array.shape[1] < 1:
        raise ValueError(f"priv_obs must have shape (n, >=1), got {priv_obs_array.shape}")
    n = diagnostics_array.shape[0]
    if risks_array.shape[0] != n or priv_obs_array.shape[0] != n:
        raise ValueError("diagnostics, risks, and priv_obs must have the same sample count")
    if not np.all(np.isfinite(diagnostics_array)) or not np.all(np.isfinite(risks_array)) or not np.all(
        np.isfinite(priv_obs_array)
    ):
        raise ValueError("boundary result arrays must contain only finite values")

    times = diagnostics_array[:, 0]
    temperatures = diagnostics_array[:, 1]
    eta = priv_obs_array[:, 0]
    plating_risk = risks_array[:, 1]
    negative_eta_count = int(np.count_nonzero(eta < 0.0))
    nonnegative_eta_count = int(np.count_nonzero(eta >= 0.0))
    nonzero_plating_risk_count = int(np.count_nonzero(plating_risk > 0.0))
    return {
        "sample_count": int(n),
        "negative_eta_count": negative_eta_count,
        "nonnegative_eta_count": nonnegative_eta_count,
        "nonzero_plating_risk_count": nonzero_plating_risk_count,
        "eta_min_v": float(np.min(eta)) if n else None,
        "eta_max_v": float(np.max(eta)) if n else None,
        "temperature_min_k": float(np.min(temperatures)) if n else None,
        "temperature_max_k": float(np.max(temperatures)) if n else None,
        "temperature_above_limit_count": int(np.count_nonzero(temperatures > temperature_limit_k)),
        "charging_time_min_h": float(np.min(times)) if n else None,
        "charging_time_max_h": float(np.max(times)) if n else None,
        "time_feasible_count": int(np.count_nonzero(np.abs(times - time_reference_h) <= time_tolerance_h)),
        "safety_excitation_pass": bool(
            negative_eta_count > 0
            and nonnegative_eta_count > 0
            and nonzero_plating_risk_count > 0
        ),
    }
