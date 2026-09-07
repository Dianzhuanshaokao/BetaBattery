from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass
class LifecycleState:
    soh: float
    resistance_ohm: float
    temperature_k: float
    throughput_ah: float
    lli_pct: float = 0.0
    lam_ne_pct: float = 0.0
    lam_pe_pct: float = 0.0
    soh_trend: float = 0.0
    resistance_trend: float = 0.0
    uncertainty_score: float = 0.0

    def to_dict(self) -> dict[str, float]:
        return {
            "soh": float(self.soh),
            "resistance_ohm": float(self.resistance_ohm),
            "temperature_k": float(self.temperature_k),
            "throughput_ah": float(self.throughput_ah),
            "lli_pct": float(self.lli_pct),
            "lam_ne_pct": float(self.lam_ne_pct),
            "lam_pe_pct": float(self.lam_pe_pct),
            "soh_trend": float(self.soh_trend),
            "resistance_trend": float(self.resistance_trend),
            "uncertainty_score": float(self.uncertainty_score),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> LifecycleState:
        return cls(
            soh=_safe_float(data.get("soh"), 100.0),
            resistance_ohm=_safe_float(data.get("resistance_ohm"), 0.03),
            temperature_k=_safe_float(data.get("temperature_k"), 298.15),
            throughput_ah=_safe_float(data.get("throughput_ah"), 0.0),
            lli_pct=_safe_float(data.get("lli_pct"), 0.0),
            lam_ne_pct=_safe_float(data.get("lam_ne_pct"), 0.0),
            lam_pe_pct=_safe_float(data.get("lam_pe_pct"), 0.0),
            soh_trend=_safe_float(data.get("soh_trend"), 0.0),
            resistance_trend=_safe_float(data.get("resistance_trend"), 0.0),
            uncertainty_score=_safe_float(data.get("uncertainty_score"), 0.0),
        )


@dataclass
class LifecycleAction:
    c_rate_1: float
    c_rate_2: float
    c_rate_3: float

    def to_dict(self) -> dict[str, float]:
        return {
            "c_rate_1": float(self.c_rate_1),
            "c_rate_2": float(self.c_rate_2),
            "c_rate_3": float(self.c_rate_3),
        }

    def to_array(self) -> list[float]:
        return [float(self.c_rate_1), float(self.c_rate_2), float(self.c_rate_3)]

    @classmethod
    def from_array(cls, arr: Any) -> LifecycleAction:
        return cls(
            c_rate_1=float(arr[0]),
            c_rate_2=float(arr[1]),
            c_rate_3=float(arr[2]),
        )


@dataclass
class ConstraintCosts:
    time_violation: float
    temperature_violation: float
    voltage_violation: float
    plating_violation: float


@dataclass
class TransitionRisks:
    life_damage: float
    plating_risk: float
    thermal_risk: float


@dataclass
class UncertaintyBundle:
    next_state_std: dict[str, float]
    risk_std: dict[str, float]


@dataclass
class EpisodeStepSample:
    state: LifecycleState
    action: LifecycleAction
    next_state: LifecycleState
    constraints: ConstraintCosts
    risks: TransitionRisks
    uncertainty: UncertaintyBundle
    labels: dict[str, float]


_FLOAT_FIELDS = {
    "soh": "soh_pct",
    "resistance_ohm": "r50_ohm",
    "temperature_k": "temperature_k",
    "throughput_ah": "throughput_ah",
    "lli_pct": "lli_pct",
    "lam_ne_pct": "lam_ne_pct",
    "lam_pe_pct": "lam_pe_pct",
}


def _safe_float(value: Any, default: float) -> float:
    try:
        if value is None:
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def summary_row_to_lifecycle_state(summary_row: dict[str, Any]) -> LifecycleState:
    values = {
        field: _safe_float(summary_row.get(source), default)
        for field, source, default in [
            ("soh", _FLOAT_FIELDS["soh"], 100.0),
            ("resistance_ohm", _FLOAT_FIELDS["resistance_ohm"], 0.03),
            ("temperature_k", _FLOAT_FIELDS["temperature_k"], 298.15),
            ("throughput_ah", _FLOAT_FIELDS["throughput_ah"], 0.0),
            ("lli_pct", _FLOAT_FIELDS["lli_pct"], 0.0),
            ("lam_ne_pct", _FLOAT_FIELDS["lam_ne_pct"], 0.0),
            ("lam_pe_pct", _FLOAT_FIELDS["lam_pe_pct"], 0.0),
        ]
    }
    return LifecycleState(**values)


def build_episode_step_sample(
    state: LifecycleState,
    action: LifecycleAction,
    next_state: LifecycleState,
    constraints: ConstraintCosts,
    risks: TransitionRisks,
    uncertainty: UncertaintyBundle,
    labels: dict[str, float] | None = None,
) -> EpisodeStepSample:
    return EpisodeStepSample(
        state=state,
        action=action,
        next_state=next_state,
        constraints=constraints,
        risks=risks,
        uncertainty=uncertainty,
        labels=labels or {},
    )
