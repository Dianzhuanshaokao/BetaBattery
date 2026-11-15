from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any


P2D_STATE_KEYS: tuple[str, ...] = (
    "soh",
    "resistance_ohm",
    "temperature_k",
    "throughput_ah",
    "lli_pct",
    "lam_ne_pct",
    "lam_pe_pct",
    "soh_trend",
    "resistance_trend",
)
LIFECYCLE_STATE_KEYS: tuple[str, ...] = (*P2D_STATE_KEYS, "uncertainty_score")
PRIVILEGED_OBS_KEYS: tuple[str, ...] = (
    "negative_electrode_potential_v",
    "delta_l_sei",
    "cs_surf_ne",
    "cs_surf_pe",
    "delta_phi_e",
    "delta_temp_core_surf",
)
PRIVILEGED_LEGACY_SCHEMA_VERSION = "legacy_v1"


@dataclass(frozen=True)
class LifecycleContext:
    ambient_temperature_k: float

    def __post_init__(self) -> None:
        value = float(self.ambient_temperature_k)
        if not math.isfinite(value) or value <= 0.0:
            raise ValueError("ambient_temperature_k must be finite and greater than 0 K")
        object.__setattr__(self, "ambient_temperature_k", value)

    def to_array(self) -> list[float]:
        return [self.ambient_temperature_k]

    @classmethod
    def from_array(cls, arr: Any) -> LifecycleContext:
        values = list(arr)
        if len(values) != 1:
            raise ValueError(f"LifecycleContext requires exactly 1 value, got {len(values)}")
        return cls(float(values[0]))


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

    def to_array(self) -> list[float]:
        return list(self.to_dict().values())

    @classmethod
    def from_array(cls, arr: Any) -> LifecycleState:
        return cls(
            soh=float(arr[0]),
            resistance_ohm=float(arr[1]),
            temperature_k=float(arr[2]),
            throughput_ah=float(arr[3]),
            lli_pct=float(arr[4]) if len(arr) > 4 else 0.0,
            lam_ne_pct=float(arr[5]) if len(arr) > 5 else 0.0,
            lam_pe_pct=float(arr[6]) if len(arr) > 6 else 0.0,
            soh_trend=float(arr[7]) if len(arr) > 7 else 0.0,
            resistance_trend=float(arr[8]) if len(arr) > 8 else 0.0,
            uncertainty_score=float(arr[9]) if len(arr) > 9 else 0.0,
        )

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
    c_rate_4: float

    def to_dict(self) -> dict[str, float]:
        return {
            "c_rate_1": float(self.c_rate_1),
            "c_rate_2": float(self.c_rate_2),
            "c_rate_3": float(self.c_rate_3),
            "c_rate_4": float(self.c_rate_4),
        }

    def to_array(self) -> list[float]:
        return [float(self.c_rate_1), float(self.c_rate_2), float(self.c_rate_3), float(self.c_rate_4)]

    @classmethod
    def from_array(cls, arr: Any) -> LifecycleAction:
        arr_list = list(arr)
        if len(arr_list) != 4:
            raise ValueError(f"LifecycleAction requires exactly 4 values, got {len(arr_list)}")
        return cls(
            c_rate_1=float(arr_list[0]),
            c_rate_2=float(arr_list[1]),
            c_rate_3=float(arr_list[2]),
            c_rate_4=float(arr_list[3]),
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
class PrivilegedObservations:
    """6-dimensional privileged micro-electrochemical observations for Asymmetric Critic.

    Adheres to AlphaLIB specifications:
    - negative_electrode_potential_v: Negative electrode solid-electrolyte interface potential vs Li/Li+ (V).
    - delta_l_sei: SEI film local growth increment (m).
    - cs_surf_ne: Negative electrode active material particle surface Li concentration (mol/m^3).
    - cs_surf_pe: Positive electrode active material particle surface Li concentration (mol/m^3).
    - delta_phi_e: Electrolyte phase ohmic polarization voltage drop (V).
    - delta_temp_core_surf: Core-to-surface internal temperature difference (K).
    """

    negative_electrode_potential_v: float
    delta_l_sei: float
    cs_surf_ne: float
    cs_surf_pe: float
    delta_phi_e: float
    delta_temp_core_surf: float

    def to_dict(self) -> dict[str, float]:
        return {
            "negative_electrode_potential_v": float(self.negative_electrode_potential_v),
            "delta_l_sei": float(self.delta_l_sei),
            "cs_surf_ne": float(self.cs_surf_ne),
            "cs_surf_pe": float(self.cs_surf_pe),
            "delta_phi_e": float(self.delta_phi_e),
            "delta_temp_core_surf": float(self.delta_temp_core_surf),
        }

    def to_array(self) -> list[float]:
        return [
            float(self.negative_electrode_potential_v),
            float(self.delta_l_sei),
            float(self.cs_surf_ne),
            float(self.cs_surf_pe),
            float(self.delta_phi_e),
            float(self.delta_temp_core_surf),
        ]

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PrivilegedObservations:
        if "eta_plating" in data:
            raise ValueError(
                "Legacy privileged field 'eta_plating' is forbidden in new serialization; "
                "use PrivilegedObservations.migrate_legacy_dict(data, schema_version='legacy_v1')."
            )
        return cls(
            negative_electrode_potential_v=_safe_float(
                data.get("negative_electrode_potential_v"), 0.0
            ),
            delta_l_sei=_safe_float(data.get("delta_l_sei"), 0.0),
            cs_surf_ne=_safe_float(data.get("cs_surf_ne"), 0.0),
            cs_surf_pe=_safe_float(data.get("cs_surf_pe"), 0.0),
            delta_phi_e=_safe_float(data.get("delta_phi_e"), 0.0),
            delta_temp_core_surf=_safe_float(data.get("delta_temp_core_surf"), 0.0),
        )

    @classmethod
    def migrate_legacy_dict(
        cls,
        data: dict[str, Any],
        *,
        schema_version: str,
    ) -> PrivilegedObservations:
        if schema_version != PRIVILEGED_LEGACY_SCHEMA_VERSION:
            raise ValueError(
                f"Unsupported legacy privileged schema_version={schema_version!r}; "
                f"expected {PRIVILEGED_LEGACY_SCHEMA_VERSION!r}."
            )
        value = data.get("negative_electrode_potential_v", data.get("eta_plating"))
        return cls(
            negative_electrode_potential_v=_safe_float(value, 0.0),
            delta_l_sei=_safe_float(data.get("delta_l_sei"), 0.0),
            cs_surf_ne=_safe_float(data.get("cs_surf_ne"), 0.0),
            cs_surf_pe=_safe_float(data.get("cs_surf_pe"), 0.0),
            delta_phi_e=_safe_float(data.get("delta_phi_e"), 0.0),
            delta_temp_core_surf=_safe_float(data.get("delta_temp_core_surf"), 0.0),
        )

    @classmethod
    def from_array(cls, arr: Any) -> PrivilegedObservations:
        arr_list = list(arr)
        return cls(
            negative_electrode_potential_v=float(arr_list[0]) if len(arr_list) > 0 else 0.0,
            delta_l_sei=float(arr_list[1]) if len(arr_list) > 1 else 0.0,
            cs_surf_ne=float(arr_list[2]) if len(arr_list) > 2 else 0.0,
            cs_surf_pe=float(arr_list[3]) if len(arr_list) > 3 else 0.0,
            delta_phi_e=float(arr_list[4]) if len(arr_list) > 4 else 0.0,
            delta_temp_core_surf=float(arr_list[5]) if len(arr_list) > 5 else 0.0,
        )


@dataclass
class EpisodeStepSample:
    state: LifecycleState
    action: LifecycleAction
    next_state: LifecycleState
    constraints: ConstraintCosts
    risks: TransitionRisks
    uncertainty: UncertaintyBundle
    labels: dict[str, float]
    privileged_obs: PrivilegedObservations | None = None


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
    privileged_obs: PrivilegedObservations | None = None,
) -> EpisodeStepSample:
    return EpisodeStepSample(
        state=state,
        action=action,
        next_state=next_state,
        constraints=constraints,
        risks=risks,
        uncertainty=uncertainty,
        labels=labels or {},
        privileged_obs=privileged_obs,
    )
