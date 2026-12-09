"""Track D early-RUL censoring audit, multi-interval SOH propagation, and MPC/RL control baseline.

This module implements:
1. SOH / EOL / right-censoring eligibility checks grounded in the 500-cycle
   Joule observation window (no extrapolated EOL labels).
2. Multi-interval SOH and uncertainty propagation with explicit autonomous,
   real-observation, nominal replay and hypothetical uncertainty modes.
3. Minimal discrete-action (`M`/`D`/`H`) twin control environment, safety
   constraints (enforcing 25C isothermal model-only disclaimers), and
   exhaustive/rule-baseline counterfactual Pareto comparison.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from enum import Enum
from itertools import product
import json
import math
import os
from pathlib import Path
from statistics import NormalDist
from types import MappingProxyType
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from cccv_simulation.twin_observation import (
    ObservationSource,
    TwinBeliefState,
    TwinObservationHistory,
    load_joule_observation_history,
    validate_real_observation_window,
)

NOMINAL_CAPACITY_AH = 3.5
DEFAULT_MAX_OBSERVED_CYCLE = 500
WITHIN_500_DOMAIN_STATUS = "within_observed_500_cycle_domain"
CENSORED_BEYOND_500_STATUS = "censored_beyond_500_cycles_not_observed_label"

# Empirically calibrated single-interval 0.1C RMSE (Ah) from pure dev57 LOO audit
# (`results/CCCV/issue33_digital_twin/offline_audit/audit_metrics.json`).
DEFAULT_INTERVAL_STD_AH_BY_K: Mapping[int, float] = MappingProxyType(
    {
        0: 0.010694,
        20: 0.007259,
        50: 0.006363,
    }
)
DEFAULT_RPT100_INTERVAL_STD_AH = 0.005038


class SOHDefinition(str, Enum):
    """Registered State-of-Health definitions for Joule LG MJ1 cells."""

    Q0P1C_OVER_NOMINAL_3P5AH = "q0p1c_over_nominal_3p5ah"
    Q0P1C_OVER_RPT100 = "q0p1c_over_rpt100"
    Q1C_OVER_NOMINAL_3P5AH = "q1c_over_nominal_3p5ah"


@dataclass(frozen=True)
class EOLLabelRecord:
    """First observed threshold crossing and its censoring bounds."""

    cell_id: int
    soh_definition: SOHDefinition
    eol_threshold: float
    observation_window_max_cycle: int
    observed_eol_cycle: int | None
    right_censored: bool
    censoring_cycle: int
    label_eligible_for_supervised_rul: bool
    extrapolated_eol_cycle: None = None
    last_above_threshold_cycle: int | None = None

    def __post_init__(self) -> None:
        if self.extrapolated_eol_cycle is not None:
            raise ValueError(
                "extrapolated_eol_cycle must remain None; extrapolated EOL cannot be used as an observed label"
            )
        if self.label_eligible_for_supervised_rul:
            raise ValueError("discrete threshold observations do not provide an exact EOL label")
        if isinstance(self.cell_id, bool) or not isinstance(self.cell_id, int) or self.cell_id <= 0:
            raise ValueError("cell_id must be a positive integer")
        soh_def = SOHDefinition(self.soh_definition)
        object.__setattr__(self, "soh_definition", soh_def)
        thr = float(self.eol_threshold)
        if not math.isfinite(thr) or not 0.0 < thr <= 1.0:
            raise ValueError("eol_threshold must lie in (0, 1]")
        object.__setattr__(self, "eol_threshold", thr)
        if (
            isinstance(self.observation_window_max_cycle, bool)
            or not isinstance(self.observation_window_max_cycle, int)
            or self.observation_window_max_cycle <= 0
        ):
            raise ValueError("observation_window_max_cycle must be a positive integer")
        if (
            isinstance(self.censoring_cycle, bool)
            or not isinstance(self.censoring_cycle, int)
            or not 0 <= self.censoring_cycle <= self.observation_window_max_cycle
        ):
            raise ValueError("censoring_cycle must lie in [0, observation_window_max_cycle]")
        if self.right_censored:
            if self.observed_eol_cycle is not None:
                raise ValueError("right-censored record cannot carry an observed_eol_cycle")
        else:
            if (
                self.observed_eol_cycle is None
                or isinstance(self.observed_eol_cycle, bool)
                or not isinstance(self.observed_eol_cycle, int)
                or not 0 < self.observed_eol_cycle <= self.observation_window_max_cycle
            ):
                raise ValueError("an observed crossing requires a cycle within the observation window")
            if self.censoring_cycle != self.observed_eol_cycle:
                raise ValueError("crossing censoring_cycle must equal the first observed crossing")
        if self.last_above_threshold_cycle is not None and (
            isinstance(self.last_above_threshold_cycle, bool)
            or not isinstance(self.last_above_threshold_cycle, int)
            or not 0 < self.last_above_threshold_cycle < self.censoring_cycle
            or self.right_censored
        ):
            raise ValueError("the last above-threshold reading must precede the observed crossing")

    @property
    def censoring_status(self) -> str:
        if self.right_censored:
            return "right_censored"
        return "left_censored" if self.last_above_threshold_cycle is None else "interval_censored"

    @property
    def censoring_bounds(self) -> tuple[int | None, int | None]:
        if self.right_censored:
            return self.censoring_cycle, None
        return self.last_above_threshold_cycle, self.observed_eol_cycle

    def to_dict(self) -> dict[str, Any]:
        return {
            "cell_id": self.cell_id,
            "soh_definition": self.soh_definition.value,
            "eol_threshold": self.eol_threshold,
            "observation_window_max_cycle": self.observation_window_max_cycle,
            "observed_eol_cycle": self.observed_eol_cycle,
            "first_observed_threshold_cycle": self.observed_eol_cycle,
            "censoring_status": self.censoring_status,
            "censoring_bounds": list(self.censoring_bounds),
            "right_censored": self.right_censored,
            "censoring_cycle": self.censoring_cycle,
            "label_eligible_for_supervised_rul": self.label_eligible_for_supervised_rul,
            "extrapolated_eol_cycle": None,
        }


@dataclass(frozen=True)
class EOLLabelAuditResult:
    """Cohort-level summary of EOL observations, right-censoring, and legal evaluation domains."""

    soh_definition: SOHDefinition
    eol_threshold: float
    max_observed_cycle: int
    n_input_cells: int
    n_evaluated: int
    excluded_cell_ids: tuple[int, ...]
    observed_eol_count: int
    observed_eol_rate: float
    right_censored_count: int
    right_censored_rate: float
    supervised_rul_domain_supported: bool
    recommended_evaluation_domains: tuple[str, ...]
    records: Mapping[int, EOLLabelRecord]
    extrapolated_eol_labels_permitted: bool = False
    parameter_truth_available: bool = False
    verdict_emitted: bool = False

    def __post_init__(self) -> None:
        if self.extrapolated_eol_labels_permitted is not False:
            raise ValueError("extrapolated_eol_labels_permitted must remain False")
        object.__setattr__(self, "records", MappingProxyType(dict(self.records)))

    def to_dict(self, *, include_records: bool = False) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "soh_definition": self.soh_definition.value,
            "eol_threshold": self.eol_threshold,
            "max_observed_cycle": self.max_observed_cycle,
            "n_input_cells": self.n_input_cells,
            "n_evaluated": self.n_evaluated,
            "excluded_cell_ids": list(self.excluded_cell_ids),
            "observed_eol_count": self.observed_eol_count,
            "observed_eol_rate": self.observed_eol_rate,
            "right_censored_count": self.right_censored_count,
            "right_censored_rate": self.right_censored_rate,
            "interval_censored_count": sum(r.censoring_status == "interval_censored" for r in self.records.values()),
            "left_censored_count": sum(r.censoring_status == "left_censored" for r in self.records.values()),
            "supervised_rul_domain_supported": self.supervised_rul_domain_supported,
            "recommended_evaluation_domains": list(self.recommended_evaluation_domains),
            "extrapolated_eol_labels_permitted": self.extrapolated_eol_labels_permitted,
            "parameter_truth_available": self.parameter_truth_available,
            "verdict_emitted": self.verdict_emitted,
        }
        if include_records:
            payload["records"] = {str(cid): rec.to_dict() for cid, rec in self.records.items()}
        return payload


def audit_eol_label_eligibility(
    capacity_series_by_cell: Mapping[int, Mapping[int, float]],
    *,
    soh_definition: SOHDefinition | str,
    eol_threshold: float,
    max_observed_cycle: int = DEFAULT_MAX_OBSERVED_CYCLE,
    reference_capacity_by_cell: Mapping[int, float] | None = None,
    max_censoring_rate_for_supervised_rul: float = 0.10,
) -> EOLLabelAuditResult:
    """Audit left, interval, and right censoring within the observation window.

    Cycles beyond ``max_observed_cycle`` are strictly ignored and extrapolated EOL
    is never populated.
    """
    soh_def = SOHDefinition(soh_definition)
    thr = float(eol_threshold)
    if not math.isfinite(thr) or not 0.0 < thr <= 1.0:
        raise ValueError("eol_threshold must lie in (0, 1]")
    if isinstance(max_observed_cycle, bool) or not isinstance(max_observed_cycle, int) or max_observed_cycle <= 0:
        raise ValueError("max_observed_cycle must be a positive integer")
    if (
        not math.isfinite(float(max_censoring_rate_for_supervised_rul))
        or not 0.0 <= float(max_censoring_rate_for_supervised_rul) <= 1.0
    ):
        raise ValueError("max_censoring_rate_for_supervised_rul must lie in [0, 1]")

    records: dict[int, EOLLabelRecord] = {}
    excluded: list[int] = []
    observed_count = 0
    censored_count = 0

    for raw_cid in sorted(capacity_series_by_cell):
        cid = int(raw_cid)
        series = capacity_series_by_cell[raw_cid]
        if soh_def is SOHDefinition.Q0P1C_OVER_RPT100:
            if reference_capacity_by_cell is not None:
                raw_ref = reference_capacity_by_cell.get(raw_cid, reference_capacity_by_cell.get(cid))
            else:
                raw_ref = series.get(100)
            if raw_ref is None:
                excluded.append(cid)
                continue
            ref_cap = float(raw_ref)
        else:
            ref_cap = NOMINAL_CAPACITY_AH

        if not math.isfinite(ref_cap) or ref_cap <= 0.0:
            excluded.append(cid)
            continue

        valid_points = sorted(
            (int(cyc), float(cap))
            for cyc, cap in series.items()
            if not isinstance(cyc, bool) and int(cyc) <= max_observed_cycle
        )
        if not valid_points:
            excluded.append(cid)
            continue
        for cyc, cap in valid_points:
            if cyc <= 0 or not math.isfinite(cap) or cap <= 0.0:
                raise ValueError(f"invalid capacity reading for cell {cid} at cycle {cyc}: {cap!r}")

        hit_cycle: int | None = None
        last_above = None
        for cyc, cap in valid_points:
            if (cap / ref_cap) <= thr:
                hit_cycle = cyc
                break
            last_above = cyc

        if hit_cycle is not None:
            observed_count += 1
            records[cid] = EOLLabelRecord(
                cell_id=cid,
                soh_definition=soh_def,
                eol_threshold=thr,
                observation_window_max_cycle=max_observed_cycle,
                observed_eol_cycle=hit_cycle,
                right_censored=False,
                censoring_cycle=hit_cycle,
                label_eligible_for_supervised_rul=False,
                last_above_threshold_cycle=last_above,
            )
        else:
            censored_count += 1
            last_cyc = valid_points[-1][0]
            records[cid] = EOLLabelRecord(
                cell_id=cid,
                soh_definition=soh_def,
                eol_threshold=thr,
                observation_window_max_cycle=max_observed_cycle,
                observed_eol_cycle=None,
                right_censored=True,
                censoring_cycle=last_cyc,
                label_eligible_for_supervised_rul=False,
                extrapolated_eol_cycle=None,
            )

    n_evaluated = len(records)
    observed_rate = (observed_count / n_evaluated) if n_evaluated > 0 else 0.0
    censored_rate = (censored_count / n_evaluated) if n_evaluated > 0 else 1.0
    milestone_supported = (
        n_evaluated > 0
        and any(r.censoring_status == "interval_censored" for r in records.values())
        and censored_rate <= float(max_censoring_rate_for_supervised_rul)
    )
    if milestone_supported:
        recommended = ("censored_threshold_milestone", "fixed_horizon_soh_at_500")
    else:
        recommended = ("fixed_horizon_soh_at_500", "censored_milestone_85_90")

    return EOLLabelAuditResult(
        soh_definition=soh_def,
        eol_threshold=thr,
        max_observed_cycle=max_observed_cycle,
        n_input_cells=len(capacity_series_by_cell),
        n_evaluated=n_evaluated,
        excluded_cell_ids=tuple(sorted(excluded)),
        observed_eol_count=observed_count,
        observed_eol_rate=observed_rate,
        right_censored_count=censored_count,
        right_censored_rate=censored_rate,
        supervised_rul_domain_supported=False,
        recommended_evaluation_domains=recommended,
        records=records,
    )


class PropagationRegime(str, Enum):
    """Information assimilation regime during multi-interval SOH propagation."""

    FULLY_OPEN_LOOP_K0 = "fully_open_loop_k0"
    PERIODIC_REAL_RPT_UPDATE = "periodic_real_rpt_update"
    ONLINE_CAUSAL_ASSIMILATION_K20_K50 = "online_causal_assimilation_k20_k50"
    NOMINAL_K50_STAGE1_REPLAY = "nominal_replay_real_start_features_k50_stage1"
    HYPOTHETICAL_ONLINE_UNCERTAINTY = "hypothetical_online_uncertainty"


@dataclass(frozen=True)
class NominalProtocolSpec:
    """Nominal Joule two-stage CCCV protocol specification and time proxy."""

    protocol_code: str
    cc1_c_rate: float
    cc1_cutoff_v: float
    cv1_cutoff_c_rate: float
    cc2_c_rate: float
    cc2_cutoff_v: float
    cv2_cutoff_c_rate: float
    nominal_charge_time_proxy_min: float
    is_nominal_proxy: bool = True

    @property
    def relative_speed_score(self) -> float:
        """Normalized charging-speed proxy in (0, 1), strictly ordered M < D < H."""
        return (150.0 - self.nominal_charge_time_proxy_min) / 150.0


NOMINAL_MDH_PROTOCOL_SPECS: Mapping[str, NominalProtocolSpec] = MappingProxyType(
    {
        "M": NominalProtocolSpec("M", 0.5, 3.8, 0.1, 0.5, 4.2, 0.05, 135.0, True),
        "D": NominalProtocolSpec("D", 2.0, 3.9, 0.1, 0.5, 4.2, 0.05, 82.0, True),
        "H": NominalProtocolSpec("H", 2.0, 4.0, 0.1, 0.5, 4.2, 0.05, 68.0, True),
    }
)


@dataclass(frozen=True)
class TwinControlAction:
    """Discrete charging action restricted strictly to nominal M / D / H codes.

    Continuous currents and MSCC actions are out-of-domain and reserved for
    Issue #30 / #5.
    """

    code: str

    def __post_init__(self) -> None:
        if not isinstance(self.code, str) or len(self.code) != 1 or self.code not in ("M", "D", "H"):
            raise ValueError(
                f"unsupported control action {self.code!r}; only discrete M/D/H actions are in-domain "
                "(continuous/MSCC reserved for #30/#5)"
            )

    @classmethod
    def from_value(cls, value: "TwinControlAction | str") -> "TwinControlAction":
        if isinstance(value, cls):
            return value
        if isinstance(value, str):
            return cls(value)
        raise ValueError(f"unsupported control action type: {type(value).__name__}")

    @property
    def protocol_spec(self) -> NominalProtocolSpec:
        return NOMINAL_MDH_PROTOCOL_SPECS[self.code]

    @property
    def nominal_charge_time_proxy_min(self) -> float:
        return self.protocol_spec.nominal_charge_time_proxy_min

    @property
    def relative_speed_score(self) -> float:
        return self.protocol_spec.relative_speed_score

    @property
    def cc1_c_rate(self) -> float:
        return self.protocol_spec.cc1_c_rate

    @property
    def cc1_cutoff_v(self) -> float:
        return self.protocol_spec.cc1_cutoff_v


@dataclass(frozen=True)
class IntervalStepInput:
    """Causal state and proposed action passed to an interval transition function."""

    current_q_ah: float
    action: TwinControlAction
    start_cycle: int
    end_cycle: int
    step_index: int
    regime: PropagationRegime
    executed_actions: tuple[str, ...]
    prior_fade_ah: float | None = None
    context: Mapping[str, Any] = field(default_factory=dict)
    belief_state: TwinBeliefState | None = None
    issued_at_cycle: int | None = None

    def __post_init__(self) -> None:
        if isinstance(self.start_cycle, bool) or not isinstance(self.start_cycle, int) or self.start_cycle < 0:
            raise ValueError("start_cycle must be a nonnegative integer")
        if self.start_cycle % 100:
            raise ValueError("interval transitions must start on a 100-cycle RPT boundary")
        issued_at = self.start_cycle if self.issued_at_cycle is None else self.issued_at_cycle
        if type(issued_at) is not int or not self.start_cycle <= issued_at <= self.end_cycle:
            raise ValueError("issued_at_cycle must be inside the prediction interval")
        object.__setattr__(self, "issued_at_cycle", issued_at)
        history = tuple(self.executed_actions)
        if any(not isinstance(code, str) or len(code) != 1 or code not in "MDH" for code in history):
            raise ValueError("executed_actions must contain single-character M/D/H codes")
        expected_length = self.start_cycle // 100
        if len(history) != expected_length:
            raise ValueError(
                "executed_actions must be the complete absolute prefix before the candidate action "
                f"({len(history)} != {expected_length} at cycle {self.start_cycle})"
            )
        object.__setattr__(self, "executed_actions", history)


@dataclass(frozen=True)
class IntervalStepPrediction:
    """Predicted capacity fade and interval uncertainty for one ageing interval."""

    predicted_fade_ah: float
    interval_uncertainty_std_ah: float
    regime_adjusted: bool = False
    metadata: Mapping[str, Any] = field(default_factory=dict)
    accepted_observation_history: TwinObservationHistory | None = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        fade = float(self.predicted_fade_ah)
        std = float(self.interval_uncertainty_std_ah)
        if not math.isfinite(fade):
            raise ValueError("predicted_fade_ah must be finite")
        if not math.isfinite(std) or std < 0.0:
            raise ValueError("interval_uncertainty_std_ah must be finite and nonnegative")
        object.__setattr__(self, "predicted_fade_ah", fade)
        object.__setattr__(self, "interval_uncertainty_std_ah", std)
        object.__setattr__(self, "metadata", MappingProxyType(dict(self.metadata)))


TransitionCallable = Callable[[IntervalStepInput], IntervalStepPrediction | tuple[float, float] | float]


class ActionSupportRejected(ValueError):
    """A candidate interval was refused by the statistical action-support gate."""

    def __init__(self, diagnostics: Mapping[str, Any]) -> None:
        self.support_diagnostics = MappingProxyType(dict(diagnostics))
        super().__init__(str(diagnostics.get("reason", "action support rejected the candidate")))


def _normalize_step_prediction(
    raw: IntervalStepPrediction | tuple[float, float] | float,
    *,
    default_std_ah: float,
) -> IntervalStepPrediction:
    if isinstance(raw, IntervalStepPrediction):
        return raw
    if isinstance(raw, tuple) and len(raw) == 2:
        return IntervalStepPrediction(float(raw[0]), float(raw[1]))
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        return IntervalStepPrediction(float(raw), float(default_std_ah))
    raise TypeError(f"unsupported transition output type: {type(raw).__name__}")


@dataclass(frozen=True)
class MultiIntervalSOHForecast:
    """Per-checkpoint SOH trajectory and uncertainty forecast."""

    cycle: int
    action: str | None
    q_mean_ah: float
    soh_mean: float
    q_lower_ah: float
    q_upper_ah: float
    soh_lower: float
    soh_upper: float
    cumulative_uncertainty_ah: float
    within_observed_500_cycle_domain: bool
    censoring_warning: str | None
    rul_estimate_status: str
    uncertainty_std_ah: float = 0.0
    real_observation_reset: bool = False
    simulated_prediction_only: bool = True
    pre_assimilation_q_mean_ah: float | None = None
    pre_assimilation_uncertainty_std_ah: float | None = None
    transition_metadata: Mapping[str, Any] = field(default_factory=dict)
    accepted_observation_history: TwinObservationHistory | None = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        if isinstance(self.cycle, bool) or not isinstance(self.cycle, int) or self.cycle < 0:
            raise ValueError("cycle must be a nonnegative integer")
        if self.action is not None:
            TwinControlAction.from_value(self.action)
        if self.cycle > DEFAULT_MAX_OBSERVED_CYCLE:
            if self.within_observed_500_cycle_domain:
                raise ValueError("forecasts beyond 500 cycles cannot claim within_observed_500_cycle_domain=True")
            if self.rul_estimate_status != CENSORED_BEYOND_500_STATUS:
                raise ValueError(
                    f"forecasts beyond 500 cycles must set rul_estimate_status={CENSORED_BEYOND_500_STATUS!r}"
                )
            if not self.censoring_warning:
                raise ValueError("forecasts beyond 500 cycles must carry an explicit censoring_warning")
        if self.cumulative_uncertainty_ah < 0.0 or not math.isfinite(self.cumulative_uncertainty_ah):
            raise ValueError("cumulative_uncertainty_ah must be finite and nonnegative")
        if not (self.q_lower_ah <= self.q_mean_ah + 1e-12 and self.q_mean_ah <= self.q_upper_ah + 1e-12):
            raise ValueError("capacity forecast bounds must bracket q_mean_ah")
        if not (self.soh_lower <= self.soh_mean + 1e-12 and self.soh_mean <= self.soh_upper + 1e-12):
            raise ValueError("SOH forecast bounds must bracket soh_mean")
        object.__setattr__(self, "transition_metadata", MappingProxyType(dict(self.transition_metadata)))

    def to_dict(self) -> dict[str, Any]:
        return {
            "cycle": self.cycle,
            "action": self.action,
            "q_mean_ah": self.q_mean_ah,
            "soh_mean": self.soh_mean,
            "q_lower_ah": self.q_lower_ah,
            "q_upper_ah": self.q_upper_ah,
            "soh_lower": self.soh_lower,
            "soh_upper": self.soh_upper,
            "cumulative_uncertainty_ah": self.cumulative_uncertainty_ah,
            "uncertainty_std_ah": self.uncertainty_std_ah,
            "within_observed_500_cycle_domain": self.within_observed_500_cycle_domain,
            "censoring_warning": self.censoring_warning,
            "rul_estimate_status": self.rul_estimate_status,
            "real_observation_reset": self.real_observation_reset,
            "simulated_prediction_only": self.simulated_prediction_only,
            "pre_assimilation_q_mean_ah": self.pre_assimilation_q_mean_ah,
            "pre_assimilation_uncertainty_std_ah": self.pre_assimilation_uncertainty_std_ah,
            "transition_metadata": dict(self.transition_metadata),
        }


@dataclass(frozen=True)
class MultiIntervalPropagationResult:
    """Complete multi-interval propagation output across an action sequence."""

    regime: PropagationRegime
    soh_definition: SOHDefinition
    reference_capacity_ah: float
    max_observed_cycle: int
    confidence_level: float
    forecasts: tuple[MultiIntervalSOHForecast, ...]
    horizon_soh_at_500: float | None
    horizon_soh_lower_at_500: float | None
    any_beyond_observed_500_domain: bool
    reset_ledger: tuple[Mapping[str, Any], ...]
    simulated_prediction_only: bool = True
    real_cell_lifetime_gain_verified: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "regime": self.regime.value,
            "soh_definition": self.soh_definition.value,
            "reference_capacity_ah": self.reference_capacity_ah,
            "max_observed_cycle": self.max_observed_cycle,
            "confidence_level": self.confidence_level,
            "horizon_soh_at_500": self.horizon_soh_at_500,
            "horizon_soh_lower_at_500": self.horizon_soh_lower_at_500,
            "any_beyond_observed_500_domain": self.any_beyond_observed_500_domain,
            "reset_ledger": [dict(item) for item in self.reset_ledger],
            "forecasts": [item.to_dict() for item in self.forecasts],
            "simulated_prediction_only": self.simulated_prediction_only,
            "real_cell_lifetime_gain_verified": self.real_cell_lifetime_gain_verified,
        }


def _confidence_z_score(confidence_level: float) -> float:
    level = float(confidence_level)
    if not math.isfinite(level) or not 0.0 < level < 1.0:
        raise ValueError("confidence_level must lie strictly in (0, 1)")
    return float(NormalDist().inv_cdf(0.5 + 0.5 * level))


def _propagate_single_step(
    *,
    current_q_ah: float,
    cum_var_ah2: float,
    current_cycle: int,
    step_index: int,
    action: TwinControlAction,
    executed_actions: tuple[str, ...],
    prior_fade_ah: float | None,
    regime: PropagationRegime,
    transition_fn: TransitionCallable,
    reference_capacity_ah: float,
    interval_cycles: int,
    max_observed_cycle: int,
    z_score: float,
    open_loop_correlation: float,
    online_uncertainty_scale: float,
    online_correlation: float,
    rpt_update_period_intervals: int,
    observed_rpt_capacities_ah: Mapping[int, float] | None,
    measurement_noise_std_ah: float,
    context: Mapping[str, Any],
    real_observation_history: TwinObservationHistory | None = None,
    execution_history: TwinObservationHistory | None = None,
    require_decision_eligible: bool = False,
    belief_state: TwinBeliefState | None = None,
) -> tuple[MultiIntervalSOHForecast, float, float, dict[str, Any] | None]:
    """Advance one ageing interval and update capacity mean and uncertainty."""
    next_cycle = current_cycle + interval_cycles
    domain_limit = min(max_observed_cycle, DEFAULT_MAX_OBSERVED_CYCLE)
    within_domain = next_cycle <= domain_limit

    step_input = IntervalStepInput(
        current_q_ah=current_q_ah,
        action=action,
        start_cycle=current_cycle,
        end_cycle=next_cycle,
        step_index=step_index,
        regime=regime,
        executed_actions=executed_actions,
        prior_fade_ah=prior_fade_ah,
        context=context,
        belief_state=belief_state,
        issued_at_cycle=current_cycle + 50 if regime is PropagationRegime.NOMINAL_K50_STAGE1_REPLAY else current_cycle,
    )
    default_std = DEFAULT_INTERVAL_STD_AH_BY_K[0]
    pred = _normalize_step_prediction(transition_fn(step_input), default_std_ah=default_std)
    if require_decision_eligible and (
        pred.metadata.get("decision_eligible") is not True or pred.metadata.get("ranking_eligible") is False
    ):
        diagnostics = pred.metadata.get("action_support", {})
        if not isinstance(diagnostics, Mapping):
            diagnostics = {}
        rejected = dict(diagnostics)
        rejected.setdefault(
            "reason",
            "transition requires affirmative decision eligibility to enter policy ranking",
        )
        rejected.setdefault("candidate_action", action.code)
        rejected.setdefault("executed_prefix", executed_actions)
        raise ActionSupportRejected(rejected)

    step_std = pred.interval_uncertainty_std_ah
    transition_metadata = pred.metadata
    accepted_history = pred.accepted_observation_history
    if regime is PropagationRegime.HYPOTHETICAL_ONLINE_UNCERTAINTY and within_domain:
        step_std *= online_uncertainty_scale
        rho = online_correlation
        transition_metadata = {
            **pred.metadata, "uncertainty_assumption_only": True,
            "assimilation": {"real_observation_assimilated": False, "regime": regime.value},
        }
    elif within_domain and (
        regime is PropagationRegime.NOMINAL_K50_STAGE1_REPLAY and pred.regime_adjusted
        or regime is PropagationRegime.ONLINE_CAUSAL_ASSIMILATION_K20_K50 and accepted_history is not None
    ):
        rho = online_correlation
    elif (regime is PropagationRegime.PERIODIC_REAL_RPT_UPDATE and within_domain
          and observed_rpt_capacities_ah is not None and real_observation_history is not None):
        # Keep the archived nominal replay's prescribed independent interval errors.
        rho = 0.0
    else:
        rho = open_loop_correlation

    prev_std = math.sqrt(max(cum_var_ah2, 0.0))
    next_var = max(0.0, cum_var_ah2 + step_std**2 + 2.0 * rho * prev_std * step_std)
    next_std = math.sqrt(next_var)
    q_mean_next = max(1e-6, current_q_ah - pred.predicted_fade_ah)
    predicted_fade = current_q_ah - q_mean_next
    pre_assim_q = q_mean_next
    pre_assim_std = next_std

    reset_entry: dict[str, Any] | None = None
    real_reset = False
    if (
        regime is PropagationRegime.PERIODIC_REAL_RPT_UPDATE
        and within_domain
        and step_index % rpt_update_period_intervals == 0
    ):
        replay_reset = observed_rpt_capacities_ah is not None and next_cycle in observed_rpt_capacities_ah
        typed_reset = (
            observed_rpt_capacities_ah is None and real_observation_history is not None
            and next_cycle in real_observation_history.qv_observations
        )
        if replay_reset or typed_reset:
            # The bare RPT capacity dict is a nominal-replay-only adapter: it must be
            # bound to a same-identity real observation and an executed history whose
            # action in the interval matches the propagated candidate. This forbids
            # injecting one branch's real endpoint into a counterfactual action path.
            if real_observation_history is None or execution_history is None or belief_state is None:
                raise ValueError(
                    "RPT updates require an initial belief, real_observation_history and execution_history"
                )
            if real_observation_history.cell_id is None or real_observation_history.trajectory_id is None:
                raise ValueError("real observation history must carry cell_id and trajectory_id")
            if execution_history.causal_slice(current_cycle).executed_protocol_history != executed_actions:
                raise ValueError("RPT replay prefix differs from the executed trajectory")
            causal = validate_real_observation_window(
                real_observation_history,
                cell_id=belief_state.cell_id,
                trajectory_id=belief_state.trajectory_id,
                counterfactual=belief_state.counterfactual,
                start_cycle=current_cycle,
                end_cycle=next_cycle,
                proposed_action=action.code,
                executed_history=execution_history,
            )
            q_obs = float(causal.qv_observations[next_cycle].endpoint_capacity_ah)
            if not math.isfinite(q_obs) or q_obs <= 0.0:
                raise ValueError(f"invalid observed RPT capacity at cycle {next_cycle}: {q_obs!r}")
            if replay_reset and not math.isclose(
                q_obs, float(observed_rpt_capacities_ah[next_cycle]), rel_tol=0.0, abs_tol=1e-9
            ):
                raise ValueError(f"bare RPT capacity at cycle {next_cycle} differs from the validated real endpoint")
            residual = q_obs - q_mean_next
            observed_start = causal.qv_observations.get(current_cycle)
            observed_fade = (float(observed_start.endpoint_capacity_ah) - q_obs
                             if observed_start is not None and observed_start.available else None)
            reset_entry = {
                "cycle": next_cycle,
                "reset_mode": "observed_rpt_capacity_reset",
                "pre_update_predicted_q_ah": q_mean_next,
                "observed_q_ah": q_obs,
                "observed_interval_fade_ah": observed_fade,
                "predicted_interval_fade_ah": predicted_fade,
                "assimilation_residual_ah": residual,
                "pre_reset_std_ah": next_std,
                "post_reset_std_ah": measurement_noise_std_ah,
            }
            q_mean_next = q_obs
            next_var = measurement_noise_std_ah**2
            next_std = measurement_noise_std_ah
            real_reset = True
            accepted_history = causal

    half_width = z_score * next_std
    q_lower = max(0.0, q_mean_next - half_width)
    q_upper = q_mean_next + half_width
    soh_mean = q_mean_next / reference_capacity_ah
    soh_lower = q_lower / reference_capacity_ah
    soh_upper = q_upper / reference_capacity_ah

    if within_domain:
        rul_status = WITHIN_500_DOMAIN_STATUS
        warning = None
    else:
        rul_status = CENSORED_BEYOND_500_STATUS
        warning = (
            f"Cycle {next_cycle} exceeds observed {domain_limit}-cycle Joule retention domain; "
            "forecast is unverified extrapolation and not an observed RUL label."
        )

    forecast = MultiIntervalSOHForecast(
        cycle=next_cycle,
        action=action.code,
        q_mean_ah=q_mean_next,
        soh_mean=soh_mean,
        q_lower_ah=q_lower,
        q_upper_ah=q_upper,
        soh_lower=soh_lower,
        soh_upper=soh_upper,
        cumulative_uncertainty_ah=half_width,
        within_observed_500_cycle_domain=within_domain,
        censoring_warning=warning,
        rul_estimate_status=rul_status,
        uncertainty_std_ah=next_std,
        real_observation_reset=real_reset,
        simulated_prediction_only=True,
        pre_assimilation_q_mean_ah=pre_assim_q,
        pre_assimilation_uncertainty_std_ah=pre_assim_std,
        transition_metadata={
            **transition_metadata, "decision_cycle": current_cycle,
            "issued_at_cycle": step_input.issued_at_cycle, "target_cycle": next_cycle,
        },
        accepted_observation_history=accepted_history,
    )
    return forecast, next_var, predicted_fade, reset_entry


def _validate_observed_rpt_anchor(belief: TwinBeliefState, q_ah: float) -> None:
    history = belief.observation_history
    if history is None:
        return
    observed = history.qv_observations.get(belief.current_cycle)
    if (
        observed is not None and observed.available and observed.source is ObservationSource.REAL
        and not math.isclose(q_ah, float(observed.endpoint_capacity_ah), rel_tol=0.0, abs_tol=1e-9)
    ):
        raise ValueError("initial_q_ah differs from the initial belief's observed RPT capacity")


def _advance_proxy_belief(
    belief: TwinBeliefState, forecast: MultiIntervalSOHForecast, executed_actions: tuple[str, ...],
    *, nominal_replay: bool = False,
) -> TwinBeliefState:
    accepted_history = forecast.accepted_observation_history
    # A nominal replay may defer an observed update. Each later window still
    # checks identity and the full executed prefix before using any real data.
    return replace(
        belief,
        physical_state_ref=None,
        checkpoint_ref=None,
        current_cycle=forecast.cycle,
        model_time_s=None,
        observation_history=accepted_history or belief.observation_history,
        counterfactual=belief.counterfactual or (not nominal_replay and accepted_history is None),
        simulated_history=TwinObservationHistory(
            executed_actions, {}, {}, {}, frozenset(), forecast.cycle,
            cell_id=belief.cell_id, trajectory_id=belief.trajectory_id,
        ),
        prediction_uncertainty_ah=forecast.uncertainty_std_ah,
        parameter_support={"status": "native_anchor_only"} if (
            belief.eleven_d_coordinates or belief.seven_d_log10
        ) else {},
        parameter_truth_available=False,
        verdict_emitted=False,
    )


def propagate_multi_interval_soh(
    *,
    initial_q_ah: float,
    start_cycle: int,
    action_sequence: Sequence[str | TwinControlAction],
    transition_fn: TransitionCallable,
    initial_action_history: Sequence[str] = (),
    regime: PropagationRegime | str = PropagationRegime.FULLY_OPEN_LOOP_K0,
    soh_definition: SOHDefinition | str = SOHDefinition.Q0P1C_OVER_NOMINAL_3P5AH,
    reference_capacity_ah: float = NOMINAL_CAPACITY_AH,
    interval_cycles: int = 100,
    max_observed_cycle: int = DEFAULT_MAX_OBSERVED_CYCLE,
    initial_uncertainty_std_ah: float = 0.0,
    initial_prior_fade_ah: float | None = None,
    confidence_level: float = 0.90,
    open_loop_correlation: float = 0.65,
    online_uncertainty_scale: float = 0.55,
    online_correlation: float = 0.30,
    rpt_update_period_intervals: int = 1,
    observed_rpt_capacities_ah: Mapping[int, float] | None = None,
    measurement_noise_std_ah: float = 0.001,
    context: Mapping[str, Any] | None = None,
    real_observation_history: TwinObservationHistory | None = None,
    execution_history: TwinObservationHistory | None = None,
    initial_belief: TwinBeliefState | None = None,
) -> MultiIntervalPropagationResult:
    """Propagate mean SOH and uncertainty across multiple intervals under a chosen regime."""
    q0 = float(initial_q_ah)
    ref = float(reference_capacity_ah)
    if not math.isfinite(q0) or q0 <= 0.0:
        raise ValueError("initial_q_ah must be finite and positive")
    if not math.isfinite(ref) or ref <= 0.0:
        raise ValueError("reference_capacity_ah must be finite and positive")
    if isinstance(start_cycle, bool) or not isinstance(start_cycle, int) or start_cycle < 0:
        raise ValueError("start_cycle must be a nonnegative integer")
    if isinstance(interval_cycles, bool) or not isinstance(interval_cycles, int) or interval_cycles <= 0:
        raise ValueError("interval_cycles must be a positive integer")
    if (
        isinstance(rpt_update_period_intervals, bool)
        or not isinstance(rpt_update_period_intervals, int)
        or rpt_update_period_intervals <= 0
    ):
        raise ValueError("rpt_update_period_intervals must be a positive integer")
    init_std = float(initial_uncertainty_std_ah)
    if not math.isfinite(init_std) or init_std < 0.0:
        raise ValueError("initial_uncertainty_std_ah must be finite and nonnegative")
    if not 0.0 <= float(open_loop_correlation) <= 1.0 or not 0.0 <= float(online_correlation) <= 1.0:
        raise ValueError("correlation parameters must lie in [0, 1]")
    if not 0.0 < float(online_uncertainty_scale) <= 1.0:
        raise ValueError("online_uncertainty_scale must lie in (0, 1]")

    regime_enum = PropagationRegime(regime)
    if observed_rpt_capacities_ah is not None and regime_enum is not PropagationRegime.PERIODIC_REAL_RPT_UPDATE:
        raise ValueError("bare RPT capacities require the periodic nominal replay mode")
    if regime_enum is PropagationRegime.NOMINAL_K50_STAGE1_REPLAY or any(
        item is not None for item in (real_observation_history, execution_history, observed_rpt_capacities_ah)
    ):
        if initial_belief is None or initial_belief.cell_id is None or initial_belief.trajectory_id is None:
            raise ValueError("real_observation_history or RPT replay requires an independently identified initial_belief")
    if initial_belief is not None:
        initial_belief._validate_native_reference()
        if initial_belief.current_cycle != start_cycle:
            raise ValueError("initial_belief current_cycle differs from start_cycle")
        if regime_enum in (PropagationRegime.NOMINAL_K50_STAGE1_REPLAY, PropagationRegime.PERIODIC_REAL_RPT_UPDATE):
            _validate_observed_rpt_anchor(initial_belief, q0)
    soh_def = SOHDefinition(soh_definition)
    z_score = _confidence_z_score(confidence_level)
    ctx = MappingProxyType(dict(context or {}))
    actions = tuple(TwinControlAction.from_value(item) for item in action_sequence)
    executed = [TwinControlAction.from_value(item).code for item in initial_action_history]
    if len(executed) != start_cycle // 100:
        raise ValueError(
            "initial_action_history must be the complete absolute prefix through start_cycle "
            f"({len(executed)} != {start_cycle // 100})"
        )
    if initial_belief is not None and initial_belief.observation_history is not None:
        known_prefix = initial_belief.observation_history.executed_protocol_history
        if tuple(executed[:len(known_prefix)]) != known_prefix:
            raise ValueError("initial_action_history differs from the initial belief's history")

    init_half = z_score * init_std
    domain_limit = min(max_observed_cycle, DEFAULT_MAX_OBSERVED_CYCLE)
    start_within = start_cycle <= domain_limit
    init_forecast = MultiIntervalSOHForecast(
        cycle=start_cycle,
        action=None,
        q_mean_ah=q0,
        soh_mean=q0 / ref,
        q_lower_ah=max(0.0, q0 - init_half),
        q_upper_ah=q0 + init_half,
        soh_lower=max(0.0, q0 - init_half) / ref,
        soh_upper=(q0 + init_half) / ref,
        cumulative_uncertainty_ah=init_half,
        within_observed_500_cycle_domain=start_within,
        censoring_warning=(
            None
            if start_within
            else f"Start cycle {start_cycle} exceeds observed {domain_limit}-cycle Joule domain."
        ),
        rul_estimate_status=WITHIN_500_DOMAIN_STATUS if start_within else CENSORED_BEYOND_500_STATUS,
        uncertainty_std_ah=init_std,
        real_observation_reset=False,
        simulated_prediction_only=True,
    )

    forecasts: list[MultiIntervalSOHForecast] = [init_forecast]
    reset_ledger: list[dict[str, Any]] = []
    cum_var = init_std**2
    curr_q = q0
    curr_cycle = start_cycle
    current_belief = initial_belief
    nominal_replay = regime_enum in (
        PropagationRegime.NOMINAL_K50_STAGE1_REPLAY, PropagationRegime.PERIODIC_REAL_RPT_UPDATE,
    )
    prior_fade = initial_prior_fade_ah

    for idx, act in enumerate(actions, start=1):
        fc, cum_var, prior_fade, reset_entry = _propagate_single_step(
            current_q_ah=curr_q,
            cum_var_ah2=cum_var,
            current_cycle=curr_cycle,
            step_index=idx,
            action=act,
            executed_actions=tuple(executed),
            prior_fade_ah=prior_fade,
            regime=regime_enum,
            transition_fn=transition_fn,
            reference_capacity_ah=ref,
            interval_cycles=interval_cycles,
            max_observed_cycle=max_observed_cycle,
            z_score=z_score,
            open_loop_correlation=float(open_loop_correlation),
            online_uncertainty_scale=float(online_uncertainty_scale),
            online_correlation=float(online_correlation),
            rpt_update_period_intervals=rpt_update_period_intervals,
            observed_rpt_capacities_ah=observed_rpt_capacities_ah,
            measurement_noise_std_ah=float(measurement_noise_std_ah),
            context=ctx,
            real_observation_history=real_observation_history,
            execution_history=execution_history,
            belief_state=current_belief,
        )
        if reset_entry is not None and reset_entry["observed_interval_fade_ah"] is not None:
            prior_fade = reset_entry["observed_interval_fade_ah"]
        executed.append(act.code)
        if current_belief is not None and idx < len(actions):
            current_belief = _advance_proxy_belief(current_belief, fc, tuple(executed), nominal_replay=nominal_replay)
        forecasts.append(fc)
        curr_q = fc.q_mean_ah
        curr_cycle = fc.cycle
        if reset_entry is not None:
            reset_ledger.append(reset_entry)

    f500 = next((item for item in forecasts if item.cycle == DEFAULT_MAX_OBSERVED_CYCLE), None)
    return MultiIntervalPropagationResult(
        regime=regime_enum,
        soh_definition=soh_def,
        reference_capacity_ah=ref,
        max_observed_cycle=max_observed_cycle,
        confidence_level=float(confidence_level),
        forecasts=tuple(forecasts),
        horizon_soh_at_500=None if f500 is None else f500.soh_mean,
        horizon_soh_lower_at_500=None if f500 is None else f500.soh_lower,
        any_beyond_observed_500_domain=any(not item.within_observed_500_cycle_domain for item in forecasts),
        reset_ledger=tuple(MappingProxyType(entry) for entry in reset_ledger),
        simulated_prediction_only=True,
        real_cell_lifetime_gain_verified=False,
    )


@dataclass(frozen=True)
class TwinSafetyConstraints:
    """Safety and validity guardrails for the digital twin control environment.

    ``isothermal_25c_model_only=True`` and ``thermal_safety_verified=False`` are
    immutable scientific disclosures and cannot be overridden.
    """

    min_soh_lower_bound: float = 0.80
    max_single_interval_fade_ah: float = 0.25
    reject_ood_actions: bool = True
    max_cycle_horizon: int = DEFAULT_MAX_OBSERVED_CYCLE
    isothermal_25c_model_only: bool = True
    thermal_safety_verified: bool = False

    def __post_init__(self) -> None:
        if self.isothermal_25c_model_only is not True:
            raise ValueError(
                "isothermal_25c_model_only cannot be overridden to False; model is strictly 25C isothermal"
            )
        if self.thermal_safety_verified is not False:
            raise ValueError(
                "thermal_safety_verified cannot be overridden to True; 25C isothermal model is not a thermal safety proof"
            )
        min_lb = float(self.min_soh_lower_bound)
        if not math.isfinite(min_lb) or not 0.0 < min_lb < 1.0:
            raise ValueError("min_soh_lower_bound must lie in (0, 1)")
        max_fade = float(self.max_single_interval_fade_ah)
        if not math.isfinite(max_fade) or max_fade <= 0.0:
            raise ValueError("max_single_interval_fade_ah must be finite and positive")
        if (
            isinstance(self.max_cycle_horizon, bool)
            or not isinstance(self.max_cycle_horizon, int)
            or self.max_cycle_horizon <= 0
        ):
            raise ValueError("max_cycle_horizon must be a positive integer")
        object.__setattr__(self, "min_soh_lower_bound", min_lb)
        object.__setattr__(self, "max_single_interval_fade_ah", max_fade)


@dataclass(frozen=True)
class TwinRewardSpec:
    """Configurable trade-off weights between charging speed, fade, uncertainty, and constraints."""

    charge_speed_weight: float = 1.0
    fade_penalty_weight: float = 20.0
    uncertainty_penalty_weight: float = 2.0
    constraint_violation_penalty: float = 5.0
    ood_action_penalty: float = 10.0

    def __post_init__(self) -> None:
        for attr in (
            "charge_speed_weight",
            "fade_penalty_weight",
            "uncertainty_penalty_weight",
            "constraint_violation_penalty",
            "ood_action_penalty",
        ):
            val = float(getattr(self, attr))
            if not math.isfinite(val) or val < 0.0:
                raise ValueError(f"{attr} must be finite and nonnegative")
            object.__setattr__(self, attr, val)

    def compute(
        self,
        *,
        action: TwinControlAction,
        fade_ah: float,
        cumulative_uncertainty_ah: float,
        reference_capacity_ah: float,
        violation_count: int = 0,
    ) -> float:
        speed_term = self.charge_speed_weight * action.relative_speed_score
        fade_term = self.fade_penalty_weight * (fade_ah / reference_capacity_ah)
        uncertainty_term = self.uncertainty_penalty_weight * (cumulative_uncertainty_ah / reference_capacity_ah)
        violation_term = self.constraint_violation_penalty * float(violation_count)
        return float(speed_term - fade_term - uncertainty_term - violation_term)


@dataclass(frozen=True)
class TwinControlState:
    """Immutable control state wrapping ``TwinBeliefState`` for MPC/RL callers."""

    belief_state: TwinBeliefState
    current_cycle: int
    current_q_ah: float
    current_soh_mean: float
    current_soh_lower: float
    current_soh_upper: float
    cumulative_uncertainty_ah: float
    executed_action_history: tuple[str, ...]
    remaining_planning_steps: int
    soh_definition: SOHDefinition = SOHDefinition.Q0P1C_OVER_NOMINAL_3P5AH
    reference_capacity_ah: float = NOMINAL_CAPACITY_AH
    within_observed_500_cycle_domain: bool = True
    prior_fade_ah: float | None = None

    def __post_init__(self) -> None:
        if self.belief_state.current_cycle != self.current_cycle:
            raise ValueError("TwinControlState.current_cycle must match belief_state.current_cycle")
        if self.remaining_planning_steps < 0:
            raise ValueError("remaining_planning_steps must be nonnegative")


class TwinChargingControlEnv:
    """Minimal Gymnasium-like discrete M/D/H control environment over the twin model."""

    def __init__(
        self,
        *,
        transition_fn: TransitionCallable,
        safety_constraints: TwinSafetyConstraints | None = None,
        reward_spec: TwinRewardSpec | None = None,
        regime: PropagationRegime | str = PropagationRegime.FULLY_OPEN_LOOP_K0,
        soh_definition: SOHDefinition | str = SOHDefinition.Q0P1C_OVER_NOMINAL_3P5AH,
        reference_capacity_ah: float = NOMINAL_CAPACITY_AH,
        interval_cycles: int = 100,
        confidence_level: float = 0.90,
        open_loop_correlation: float = 0.65,
        online_uncertainty_scale: float = 0.55,
        online_correlation: float = 0.30,
        rpt_update_period_intervals: int = 1,
        measurement_noise_std_ah: float = 0.001,
    ) -> None:
        self.transition_fn = transition_fn
        self.safety_constraints = safety_constraints or TwinSafetyConstraints()
        self.reward_spec = reward_spec or TwinRewardSpec()
        self.regime = PropagationRegime(regime)
        self.soh_definition = SOHDefinition(soh_definition)
        self.reference_capacity_ah = float(reference_capacity_ah)
        if not math.isfinite(self.reference_capacity_ah) or self.reference_capacity_ah <= 0.0:
            raise ValueError("reference_capacity_ah must be finite and positive")
        if isinstance(interval_cycles, bool) or not isinstance(interval_cycles, int) or interval_cycles <= 0:
            raise ValueError("interval_cycles must be a positive integer")
        self.interval_cycles = interval_cycles
        self.confidence_level = float(confidence_level)
        self._z_score = _confidence_z_score(self.confidence_level)
        self.open_loop_correlation = float(open_loop_correlation)
        self.online_uncertainty_scale = float(online_uncertainty_scale)
        self.online_correlation = float(online_correlation)
        self.rpt_update_period_intervals = int(rpt_update_period_intervals)
        self.measurement_noise_std_ah = float(measurement_noise_std_ah)

        self._state: TwinControlState | None = None
        self._cum_var_ah2: float = 0.0
        self._step_index: int = 0
        self._terminated: bool = False
        self._observed_rpt_capacities_ah: Mapping[int, float] | None = None
        self._real_observation_history: TwinObservationHistory | None = None
        self._execution_history: TwinObservationHistory | None = None
        self._context: Mapping[str, Any] = MappingProxyType({})

    def _disclaimer_fields(self) -> dict[str, Any]:
        return {
            "simulated_model_prediction_only": True,
            "real_cell_lifetime_gain_verified": False,
            "isothermal_25c_model_only": self.safety_constraints.isothermal_25c_model_only,
            "thermal_safety_verified": self.safety_constraints.thermal_safety_verified,
            "parameter_truth_available": False,
            "verdict_emitted": False,
        }

    def reset(
        self,
        *,
        initial_q_ah: float,
        start_cycle: int = 100,
        horizon_intervals: int = 3,
        belief_state: TwinBeliefState | None = None,
        initial_action_history: Sequence[str] = (),
        initial_prior_fade_ah: float | None = None,
        initial_uncertainty_std_ah: float = 0.0,
        observed_rpt_capacities_ah: Mapping[int, float] | None = None,
        context: Mapping[str, Any] | None = None,
        real_observation_history: TwinObservationHistory | None = None,
        execution_history: TwinObservationHistory | None = None,
    ) -> tuple[TwinControlState, dict[str, Any]]:
        q0 = float(initial_q_ah)
        if not math.isfinite(q0) or q0 <= 0.0:
            raise ValueError("initial_q_ah must be finite and positive")
        if isinstance(start_cycle, bool) or not isinstance(start_cycle, int) or start_cycle < 0:
            raise ValueError("start_cycle must be a nonnegative integer")
        if isinstance(horizon_intervals, bool) or not isinstance(horizon_intervals, int) or horizon_intervals <= 0:
            raise ValueError("horizon_intervals must be a positive integer")
        init_std = float(initial_uncertainty_std_ah)
        if not math.isfinite(init_std) or init_std < 0.0:
            raise ValueError("initial_uncertainty_std_ah must be finite and nonnegative")
        if observed_rpt_capacities_ah is not None:
            raise ValueError("bare RPT capacities are restricted to standalone nominal replay")
        if (self.regime is PropagationRegime.NOMINAL_K50_STAGE1_REPLAY
            or real_observation_history is not None or execution_history is not None) and (
            belief_state is None or belief_state.cell_id is None or belief_state.trajectory_id is None
        ):
            raise ValueError("control observation updates require an independently identified initial belief_state")

        history_codes = tuple(TwinControlAction.from_value(c).code for c in initial_action_history)
        if start_cycle % 100 or len(history_codes) != start_cycle // 100:
            raise ValueError(
                "initial_action_history must be the complete absolute prefix through start_cycle "
                f"({len(history_codes)} != {start_cycle // 100})"
            )
        if belief_state is None:
            belief = TwinBeliefState(
                physical_state_ref=None,
                checkpoint_ref=None,
                current_cycle=start_cycle,
                model_time_s=None,
                parameter_truth_available=False,
                verdict_emitted=False,
            )
        else:
            if belief_state.current_cycle != start_cycle:
                raise ValueError("control start_cycle differs from the supplied belief")
            if self.regime in (PropagationRegime.NOMINAL_K50_STAGE1_REPLAY, PropagationRegime.PERIODIC_REAL_RPT_UPDATE):
                _validate_observed_rpt_anchor(belief_state, q0)
            known_history = belief_state.simulated_history or belief_state.observation_history
            if known_history is not None:
                known_prefix = known_history.executed_protocol_history
                if history_codes[:len(known_prefix)] != known_prefix:
                    raise ValueError("initial_action_history differs from the supplied belief's history")
            belief = replace(
                belief_state,
                current_cycle=start_cycle,
                parameter_truth_available=False,
                verdict_emitted=False,
            )

        half = self._z_score * init_std
        ref = self.reference_capacity_ah
        within_domain = start_cycle <= min(self.safety_constraints.max_cycle_horizon, DEFAULT_MAX_OBSERVED_CYCLE)
        state = TwinControlState(
            belief_state=belief,
            current_cycle=start_cycle,
            current_q_ah=q0,
            current_soh_mean=q0 / ref,
            current_soh_lower=max(0.0, q0 - half) / ref,
            current_soh_upper=(q0 + half) / ref,
            cumulative_uncertainty_ah=half,
            executed_action_history=history_codes,
            remaining_planning_steps=horizon_intervals,
            soh_definition=self.soh_definition,
            reference_capacity_ah=ref,
            within_observed_500_cycle_domain=within_domain,
            prior_fade_ah=initial_prior_fade_ah,
        )
        self._state = state
        self._cum_var_ah2 = init_std**2
        self._step_index = 0
        self._terminated = False
        self._observed_rpt_capacities_ah = (
            None if observed_rpt_capacities_ah is None else MappingProxyType(dict(observed_rpt_capacities_ah))
        )
        self._real_observation_history = real_observation_history
        self._execution_history = execution_history
        self._context = MappingProxyType(dict(context or {}))
        info = {
            "termination_reason": None,
            "within_observed_500_cycle_domain": within_domain,
            **self._disclaimer_fields(),
        }
        return state, info

    def step(
        self, action: TwinControlAction | str
    ) -> tuple[TwinControlState, float, bool, bool, dict[str, Any]]:
        if self._state is None:
            raise RuntimeError("environment must be reset() before calling step()")
        if self._terminated:
            raise RuntimeError("episode has terminated; call reset() before stepping again")

        state = self._state
        try:
            act = TwinControlAction.from_value(action)
        except ValueError as exc:
            if self.safety_constraints.reject_ood_actions:
                raise
            self._terminated = True
            info = {
                "termination_reason": "ood_action_rejected",
                "constraint_violations": ["ood_action_rejected"],
                "ood_rejection_error": str(exc),
                "done": True,
                "truncated": False,
                "within_observed_500_cycle_domain": state.within_observed_500_cycle_domain,
                **self._disclaimer_fields(),
            }
            return state, -self.reward_spec.ood_action_penalty, True, False, info

        next_step = self._step_index + 1
        forecast, next_var, predicted_fade, reset_entry = _propagate_single_step(
            current_q_ah=state.current_q_ah,
            cum_var_ah2=self._cum_var_ah2,
            current_cycle=state.current_cycle,
            step_index=next_step,
            action=act,
            executed_actions=state.executed_action_history,
            prior_fade_ah=state.prior_fade_ah,
            regime=self.regime,
            transition_fn=self.transition_fn,
            reference_capacity_ah=self.reference_capacity_ah,
            interval_cycles=self.interval_cycles,
            max_observed_cycle=self.safety_constraints.max_cycle_horizon,
            z_score=self._z_score,
            open_loop_correlation=self.open_loop_correlation,
            online_uncertainty_scale=self.online_uncertainty_scale,
            online_correlation=self.online_correlation,
            rpt_update_period_intervals=self.rpt_update_period_intervals,
            observed_rpt_capacities_ah=self._observed_rpt_capacities_ah,
            measurement_noise_std_ah=self.measurement_noise_std_ah,
            context=self._context,
            real_observation_history=self._real_observation_history,
            execution_history=self._execution_history,
            require_decision_eligible=self.regime is PropagationRegime.FULLY_OPEN_LOOP_K0,
            belief_state=state.belief_state,
        )

        # The candidate becomes part of the absolute history only after the
        # transition has passed the statistical support gate.
        new_actions = (*state.executed_action_history, act.code)

        violations: list[str] = []
        if forecast.soh_lower < self.safety_constraints.min_soh_lower_bound:
            violations.append("min_soh_lower_bound_violated")
        if predicted_fade > self.safety_constraints.max_single_interval_fade_ah:
            violations.append("max_single_interval_fade_exceeded")

        exceeds_horizon = forecast.cycle > self.safety_constraints.max_cycle_horizon
        remaining = max(0, state.remaining_planning_steps - 1)
        done = len(violations) > 0
        truncated = (not done) and (exceeds_horizon or remaining == 0)

        if done:
            reason = "safety_constraint_violated"
        elif exceeds_horizon:
            reason = "max_cycle_horizon_exceeded"
        elif remaining == 0:
            reason = "planning_horizon_complete"
        else:
            reason = None

        reward = self.reward_spec.compute(
            action=act,
            fade_ah=predicted_fade,
            cumulative_uncertainty_ah=forecast.cumulative_uncertainty_ah,
            reference_capacity_ah=self.reference_capacity_ah,
            violation_count=len(violations) + (1 if exceeds_horizon else 0),
        )

        next_belief = _advance_proxy_belief(state.belief_state, forecast, new_actions)
        next_state = TwinControlState(
            belief_state=next_belief,
            current_cycle=forecast.cycle,
            current_q_ah=forecast.q_mean_ah,
            current_soh_mean=forecast.soh_mean,
            current_soh_lower=forecast.soh_lower,
            current_soh_upper=forecast.soh_upper,
            cumulative_uncertainty_ah=forecast.cumulative_uncertainty_ah,
            executed_action_history=new_actions,
            remaining_planning_steps=remaining,
            soh_definition=self.soh_definition,
            reference_capacity_ah=self.reference_capacity_ah,
            within_observed_500_cycle_domain=forecast.within_observed_500_cycle_domain,
            prior_fade_ah=(reset_entry["observed_interval_fade_ah"] if reset_entry is not None
                           and reset_entry["observed_interval_fade_ah"] is not None else predicted_fade),
        )

        self._state = next_state
        self._cum_var_ah2 = next_var
        self._step_index = next_step
        self._terminated = bool(done or truncated)

        info = {
            "action": act.code,
            "nominal_charge_time_proxy_min": act.nominal_charge_time_proxy_min,
            "predicted_fade_ah": predicted_fade,
            "forecast": forecast.to_dict(),
            "action_support": forecast.transition_metadata.get("action_support"),
            "uncertainty_estimate": forecast.transition_metadata.get("uncertainty_estimate"),
            "reset_entry": reset_entry,
            "constraint_violations": violations,
            "done": done,
            "truncated": truncated,
            "termination_reason": reason,
            "within_observed_500_cycle_domain": forecast.within_observed_500_cycle_domain,
            "censoring_warning": forecast.censoring_warning,
            "rul_estimate_status": forecast.rul_estimate_status,
            **self._disclaimer_fields(),
        }
        return next_state, reward, done, truncated, info


@dataclass(frozen=True)
class PolicyEvaluationRecord:
    """Simulated rollout metrics for one M/D/H action sequence or adaptive rule."""

    policy_id: str
    policy_type: str
    action_sequence: tuple[str, ...]
    total_reward: float
    mean_charge_time_proxy_min: float
    total_charge_time_proxy_min: float
    terminal_q_mean_ah: float
    terminal_q_lower_ah: float
    terminal_soh_mean: float
    terminal_soh_lower: float
    total_fade_ah: float
    constraint_satisfied: bool
    termination_reason: str
    steps_completed: int
    pareto_optimal: bool = False
    simulated_model_ranking_only: bool = True
    real_cell_lifetime_gain_verified: bool = False
    isothermal_25c_model_only: bool = True
    thermal_safety_verified: bool = False
    action_support_diagnostics: tuple[Mapping[str, Any], ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "policy_id": self.policy_id,
            "policy_type": self.policy_type,
            "action_sequence": list(self.action_sequence),
            "total_reward": self.total_reward,
            "mean_charge_time_proxy_min": self.mean_charge_time_proxy_min,
            "total_charge_time_proxy_min": self.total_charge_time_proxy_min,
            "terminal_q_mean_ah": self.terminal_q_mean_ah,
            "terminal_q_lower_ah": self.terminal_q_lower_ah,
            "terminal_soh_mean": self.terminal_soh_mean,
            "terminal_soh_lower": self.terminal_soh_lower,
            "total_fade_ah": self.total_fade_ah,
            "constraint_satisfied": self.constraint_satisfied,
            "termination_reason": self.termination_reason,
            "steps_completed": self.steps_completed,
            "pareto_optimal": self.pareto_optimal,
            "simulated_model_ranking_only": self.simulated_model_ranking_only,
            "real_cell_lifetime_gain_verified": self.real_cell_lifetime_gain_verified,
            "isothermal_25c_model_only": self.isothermal_25c_model_only,
            "thermal_safety_verified": self.thermal_safety_verified,
            "action_support_diagnostics": [dict(item) for item in self.action_support_diagnostics],
        }


@dataclass(frozen=True)
class PolicyRejectionRecord:
    """Attempted policy excluded because one candidate lacked model support."""

    policy_id: str
    policy_type: str
    proposed_action_sequence: tuple[str, ...]
    accepted_action_prefix: tuple[str, ...]
    candidate_action: str
    steps_completed: int
    reason: str
    support_diagnostics: Mapping[str, Any]

    def __post_init__(self) -> None:
        object.__setattr__(self, "support_diagnostics", MappingProxyType(dict(self.support_diagnostics)))

    def to_dict(self) -> dict[str, Any]:
        diagnostics = dict(self.support_diagnostics)
        return {
            "policy_id": self.policy_id,
            "policy_type": self.policy_type,
            "proposed_action_sequence": list(self.proposed_action_sequence),
            "accepted_action_prefix": list(self.accepted_action_prefix),
            "candidate_action": self.candidate_action,
            "steps_completed": self.steps_completed,
            "reason": self.reason,
            "support_diagnostics": diagnostics,
        }


@dataclass(frozen=True)
class MDHPolicyComparisonResult:
    """Homologous counterfactual comparison of enumerated M/D/H sequences vs rule baselines."""

    horizon_intervals: int
    enumerated_policies: tuple[PolicyEvaluationRecord, ...]
    rule_baselines: tuple[PolicyEvaluationRecord, ...]
    pareto_front: tuple[PolicyEvaluationRecord, ...]
    best_reward_policy: PolicyEvaluationRecord | None
    simulated_model_ranking_only: bool = True
    real_cell_lifetime_gain_verified: bool = False
    isothermal_25c_model_only: bool = True
    thermal_safety_verified: bool = False
    rejected_policies: tuple[PolicyRejectionRecord, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "horizon_intervals": self.horizon_intervals,
            "enumerated_policy_count": len(self.enumerated_policies),
            "rule_baseline_count": len(self.rule_baselines),
            "pareto_front_count": len(self.pareto_front),
            "best_reward_policy": None if self.best_reward_policy is None else self.best_reward_policy.to_dict(),
            "pareto_front": [p.to_dict() for p in self.pareto_front],
            "rule_baselines": [p.to_dict() for p in self.rule_baselines],
            "enumerated_policies": [p.to_dict() for p in self.enumerated_policies],
            "rejected_policy_count": len(self.rejected_policies),
            "rejected_policies": [p.to_dict() for p in self.rejected_policies],
            "simulated_model_ranking_only": self.simulated_model_ranking_only,
            "real_cell_lifetime_gain_verified": self.real_cell_lifetime_gain_verified,
            "isothermal_25c_model_only": self.isothermal_25c_model_only,
            "thermal_safety_verified": self.thermal_safety_verified,
        }


def default_health_aware_policy(
    state: TwinControlState,
    *,
    safety_constraints: TwinSafetyConstraints,
) -> str:
    """Select H when healthy with margin, D at moderate margin, and M near safety bounds."""
    margin = state.current_soh_lower - safety_constraints.min_soh_lower_bound
    prior_fade = state.prior_fade_ah if state.prior_fade_ah is not None else 0.0
    if margin >= 0.055 and prior_fade <= 0.070:
        return "H"
    if margin >= 0.030 and prior_fade <= 0.095:
        return "D"
    return "M"


def _assert_proxy_open_loop_env(env: TwinChargingControlEnv) -> None:
    """Policy enumeration is a counterfactual comparison; it must never borrow an
    environment bound to real observations (nominal replay or real online)."""
    if env.regime is not PropagationRegime.FULLY_OPEN_LOOP_K0:
        raise ValueError(
            "policy enumeration requires a fully-open-loop proxy environment; "
            f"got regime {env.regime.value!r}"
        )
    if env._observed_rpt_capacities_ah is not None:
        raise ValueError(
            "policy enumeration cannot borrow a nominal-replay environment with observed RPT capacities"
        )
    if env._real_observation_history is not None or env._execution_history is not None:
        raise ValueError(
            "policy enumeration cannot borrow a real-observation-bound environment"
        )


def _rollout_env_policy(
    env_factory: Callable[[], tuple[TwinChargingControlEnv, TwinControlState]],
    *,
    policy_id: str,
    policy_type: str,
    horizon_intervals: int,
    action_selector: Callable[[TwinControlState, int], str],
    reward_spec: TwinRewardSpec,
    safety_constraints: TwinSafetyConstraints,
) -> PolicyEvaluationRecord | PolicyRejectionRecord:
    env, init_state = env_factory()
    _assert_proxy_open_loop_env(env)
    env.reward_spec = reward_spec
    env.safety_constraints = safety_constraints

    state = init_state
    total_reward = 0.0
    total_time_min = 0.0
    actions_taken: list[str] = []
    action_support_diagnostics: list[Mapping[str, Any]] = []
    done = False
    truncated = False
    termination_reason = "incomplete"
    constraint_satisfied = True

    for step_idx in range(horizon_intervals):
        if done or truncated:
            break
        code = TwinControlAction.from_value(action_selector(state, step_idx)).code
        try:
            state, reward, done, truncated, info = env.step(code)
        except ActionSupportRejected as exc:
            return PolicyRejectionRecord(
                policy_id=policy_id,
                policy_type=policy_type,
                proposed_action_sequence=tuple((*actions_taken, code)),
                accepted_action_prefix=state.executed_action_history,
                candidate_action=code,
                steps_completed=len(actions_taken),
                reason=str(exc),
                support_diagnostics=exc.support_diagnostics,
            )
        actions_taken.append(code)
        support_report = info.get("action_support")
        if isinstance(support_report, Mapping):
            action_support_diagnostics.append(
                {
                    **dict(support_report),
                    "uncertainty_estimate": info.get("uncertainty_estimate"),
                }
            )
        total_reward += reward
        total_time_min += float(info["nominal_charge_time_proxy_min"])
        if info.get("constraint_violations"):
            constraint_satisfied = False
        if info.get("termination_reason"):
            termination_reason = str(info["termination_reason"])

    if not done and not truncated:
        termination_reason = "horizon_evaluated"

    steps = len(actions_taken)
    mean_time = total_time_min / steps if steps > 0 else 0.0
    return PolicyEvaluationRecord(
        policy_id=policy_id,
        policy_type=policy_type,
        action_sequence=tuple(actions_taken),
        total_reward=float(total_reward),
        mean_charge_time_proxy_min=float(mean_time),
        total_charge_time_proxy_min=float(total_time_min),
        terminal_q_mean_ah=float(state.current_q_ah),
        terminal_q_lower_ah=float(state.current_soh_lower * state.reference_capacity_ah),
        terminal_soh_mean=float(state.current_soh_mean),
        terminal_soh_lower=float(state.current_soh_lower),
        total_fade_ah=float(init_state.current_q_ah - state.current_q_ah),
        constraint_satisfied=constraint_satisfied,
        termination_reason=termination_reason,
        steps_completed=steps,
        pareto_optimal=False,
        simulated_model_ranking_only=True,
        real_cell_lifetime_gain_verified=False,
        isothermal_25c_model_only=safety_constraints.isothermal_25c_model_only,
        thermal_safety_verified=safety_constraints.thermal_safety_verified,
        action_support_diagnostics=tuple(action_support_diagnostics),
    )


def _mark_pareto_front(records: Sequence[PolicyEvaluationRecord]) -> tuple[PolicyEvaluationRecord, ...]:
    """Identify non-dominated feasible policies (min charge time, max SOH mean & lower bound)."""
    feasible = [rec for rec in records if rec.constraint_satisfied]
    pareto_ids: set[str] = set()
    for cand in feasible:
        dominated = False
        for other in feasible:
            if other.policy_id == cand.policy_id:
                continue
            no_worse = (
                other.mean_charge_time_proxy_min <= cand.mean_charge_time_proxy_min + 1e-12
                and other.terminal_soh_mean >= cand.terminal_soh_mean - 1e-12
                and other.terminal_soh_lower >= cand.terminal_soh_lower - 1e-12
            )
            strictly_better = (
                other.mean_charge_time_proxy_min < cand.mean_charge_time_proxy_min - 1e-12
                or other.terminal_soh_mean > cand.terminal_soh_mean + 1e-12
                or other.terminal_soh_lower > cand.terminal_soh_lower + 1e-12
            )
            if no_worse and strictly_better:
                dominated = True
                break
        if not dominated:
            pareto_ids.add(cand.policy_id)
    return tuple(replace(rec, pareto_optimal=(rec.policy_id in pareto_ids)) for rec in records)


def enumerate_mdh_policies(
    env_factory: Callable[[], tuple[TwinChargingControlEnv, TwinControlState]],
    *,
    horizon_intervals: int,
    reward_spec: TwinRewardSpec | None = None,
    safety_constraints: TwinSafetyConstraints | None = None,
    health_aware_rule_fn: Callable[[TwinControlState], str] | None = None,
) -> MDHPolicyComparisonResult:
    """Exhaustively evaluate all 3^H discrete M/D/H sequences and compare against rule baselines."""
    if isinstance(horizon_intervals, bool) or not isinstance(horizon_intervals, int) or not 1 <= horizon_intervals <= 5:
        raise ValueError("horizon_intervals must be an integer in [1, 5]")
    r_spec = reward_spec or TwinRewardSpec()
    s_const = safety_constraints or TwinSafetyConstraints()

    enumerated_raw: list[PolicyEvaluationRecord] = []
    rejected: list[PolicyRejectionRecord] = []
    for seq in product(("M", "D", "H"), repeat=horizon_intervals):
        seq_str = "".join(seq)
        rec = _rollout_env_policy(
            env_factory,
            policy_id=f"seq_{seq_str}",
            policy_type="enumerated",
            horizon_intervals=horizon_intervals,
            action_selector=lambda _st, idx, s=seq: s[idx],
            reward_spec=r_spec,
            safety_constraints=s_const,
        )
        if isinstance(rec, PolicyRejectionRecord):
            rejected.append(rec)
        else:
            enumerated_raw.append(rec)

    rule_raw: list[PolicyEvaluationRecord] = []
    for code in ("M", "D", "H"):
        rec = _rollout_env_policy(
                env_factory,
                policy_id=f"always_{code}",
                policy_type="rule_baseline",
                horizon_intervals=horizon_intervals,
                action_selector=lambda _st, _idx, c=code: c,
                reward_spec=r_spec,
                safety_constraints=s_const,
            )
        if isinstance(rec, PolicyRejectionRecord):
            rejected.append(rec)
        else:
            rule_raw.append(rec)

    adaptive_fn = health_aware_rule_fn or (
        lambda st: default_health_aware_policy(st, safety_constraints=s_const)
    )
    health_aware = _rollout_env_policy(
            env_factory,
            policy_id="health_aware_rule",
            policy_type="rule_baseline",
            horizon_intervals=horizon_intervals,
            action_selector=lambda st, _idx: adaptive_fn(st),
            reward_spec=r_spec,
            safety_constraints=s_const,
        )
    if isinstance(health_aware, PolicyRejectionRecord):
        rejected.append(health_aware)
    else:
        rule_raw.append(health_aware)

    marked_enum = _mark_pareto_front(enumerated_raw)
    pareto = tuple(
        sorted(
            (rec for rec in marked_enum if rec.pareto_optimal),
            key=lambda item: (item.mean_charge_time_proxy_min, -item.terminal_soh_mean),
        )
    )
    best_reward = max(
        marked_enum,
        key=lambda item: (item.constraint_satisfied, item.total_reward, item.terminal_soh_lower),
        default=None,
    )

    return MDHPolicyComparisonResult(
        horizon_intervals=horizon_intervals,
        enumerated_policies=marked_enum,
        rule_baselines=tuple(rule_raw),
        pareto_front=pareto,
        best_reward_policy=best_reward,
        simulated_model_ranking_only=True,
        real_cell_lifetime_gain_verified=False,
        isothermal_25c_model_only=s_const.isothermal_25c_model_only,
        thermal_safety_verified=s_const.thermal_safety_verified,
        rejected_policies=tuple(rejected),
    )


# ---------------------------------------------------------------------------
# Frozen 7D-E v7 Counterfactual Adapter & Pure dev57 Offline Benchmark Runner
# ---------------------------------------------------------------------------


def make_frozen_7de_transition(
    *,
    model: Any,
    base_history: TwinObservationHistory,
    base_start_cycle: int,
    interval_std_ah_k0: float = DEFAULT_INTERVAL_STD_AH_BY_K[0],
    interval_std_ah_k20: float = DEFAULT_INTERVAL_STD_AH_BY_K[20],
    interval_std_ah_k50: float = DEFAULT_INTERVAL_STD_AH_BY_K[50],
    interval_std_ah_rpt100: float = DEFAULT_RPT100_INTERVAL_STD_AH,
    support_domain: Any | None = None,
    allow_unsupported_diagnostic: bool = False,
    observation_history: TwinObservationHistory | None = None,
    execution_history: TwinObservationHistory | None = None,
    online_horizon_k: int = 50,
) -> TransitionCallable:
    """Create a support-gated frozen 7D-E transition (zero DFN).

    Production calls require complete action and prefix evidence. The explicit
    diagnostic mode can retain legacy open predictions, but marks them
    non-rankable so the control environment refuses to use them.

    When ``observation_history`` / ``execution_history`` are supplied, the
    ``ONLINE_CAUSAL_ASSIMILATION_K20_K50`` regime performs genuine real-observation
    assimilation: it validates the K-cycle window (same cell/trajectory, actually
    executed action) and recomputes the Stage-1 prediction from that window. Without
    a validated real observation the online regime falls back to the open-loop K=0
    prediction and does **not** shrink the interval.
    """
    from identification_7d.cccv_interval_model import (
        STAGE1_7DC_FEATURE_NAMES,
        compute_cccv_7dc_start_features_from_history,
        compute_cccv_7de_online_features_from_history,
        compute_cccv_7de_rpt100_features_from_history,
    )
    from identification_7d.action_conditioned_degradation import (
        POLICY_OK,
        ActionSupportDomain,
    )

    if base_start_cycle not in (100, 200, 300, 400):
        raise ValueError("base_start_cycle must be 100, 200, 300, or 400")
    if base_history.as_of_cycle < base_start_cycle:
        raise ValueError("base_history ends before base_start_cycle")
    base_history = base_history.causal_slice(base_start_cycle)
    if len(base_history.executed_protocol_history) != base_start_cycle // 100:
        raise ValueError("base_history must carry the complete executed prefix at base_start_cycle")
    if support_domain is not None and not isinstance(support_domain, ActionSupportDomain):
        raise TypeError("support_domain must be an ActionSupportDomain or None")
    if isinstance(online_horizon_k, bool) or online_horizon_k not in (20, 50):
        raise ValueError("online_horizon_k must be 20 or 50")

    sev_map = {"M": 0.0, "D": 1.0, "H": 2.0}
    anchor_features = (
        compute_cccv_7dc_start_features_from_history(
            base_history, start_rpt_cycle=base_start_cycle, proposed_protocol_code="M",
        )
        if base_start_cycle >= 200 else None
    )

    def assess_support(step: IntervalStepInput, features: Mapping[str, float]) -> dict[str, Any]:
        prefix = tuple(step.executed_actions)
        expected_length = step.start_cycle // 100
        report: dict[str, Any] = {
            "executed_prefix": prefix,
            "expected_prefix_length": expected_length,
            "actual_prefix_length": len(prefix),
            "candidate_action": step.action.code,
            "transition_count": None,
            "prefix_count": None,
            "complete_prefix_table_available": False,
            "feature_support": {"status": "not_configured"},
        }
        if support_domain is None:
            report.update(
                {
                    "policy": "missing_action_support_domain",
                    "in_action_support": False,
                    "reason": "ActionSupportDomain is unavailable; open prediction has no action-support evidence",
                }
            )
            return report

        detector = support_domain.ood_detector
        detector_features: Mapping[str, float] | Sequence[float] | None = None
        feature_missing: tuple[str, ...] = ()
        if detector is not None:
            detector_names = tuple(detector.feature_names)
            if detector_names:
                feature_missing = tuple(name for name in detector_names if name not in features)
                if not feature_missing:
                    detector_features = {name: features[name] for name in detector_names}
            else:
                detector_features = features
            if feature_missing:
                report["feature_support"] = {
                    "status": "evidence_missing",
                    "missing_features": feature_missing,
                    "detector_feature_names": detector_names,
                }

        domain_report = support_domain.assess_action_and_feature_support(
            prefix,
            step.action.code,
            step.start_cycle,
            features=detector_features,
        )
        transition_count = domain_report.get("transition_count")
        prefix_count = domain_report.get("prefix_count")
        prefix_table_available = bool(support_domain.prefix_support_required and prefix_count is not None)
        if detector is not None and not feature_missing:
            distance = domain_report.get("mahalanobis_distance")
            threshold = domain_report.get("mahalanobis_threshold")
            if distance is None or threshold is None:
                feature_status = "evidence_missing"
            elif distance > support_domain.reject_multiplier * threshold:
                feature_status = "severe_ood"
            elif distance > threshold:
                feature_status = "ood"
            else:
                feature_status = "in_domain"
            report["feature_support"] = {
                "status": feature_status,
                "mahalanobis_distance": distance,
                "mahalanobis_threshold": threshold,
                "reject_multiplier": support_domain.reject_multiplier,
            }

        report.update(domain_report)
        report.update(
            {
                "executed_prefix": prefix,
                "expected_prefix_length": expected_length,
                "actual_prefix_length": len(prefix),
                "candidate_action": step.action.code,
                "transition_count": transition_count,
                "prefix_count": prefix_count,
                "complete_prefix_table_available": prefix_table_available,
            }
        )
        # Track D requires exact full-prefix evidence even when a caller supplied
        # a transition-only ActionSupportDomain for another use case.
        if not support_domain.prefix_support_required:
            report["policy"] = "reject_missing_prefix_support_table"
            report["reason"] = "complete full-prefix support table is unavailable"
        elif prefix_count is None:
            report["policy"] = "reject_missing_prefix_support_count"
            report["reason"] = "full-prefix support count is unavailable for this candidate"
        elif feature_missing:
            report["policy"] = "reject_missing_feature_evidence"
            report["reason"] = f"feature detector inputs are missing: {', '.join(feature_missing)}"
        elif report["feature_support"]["status"] == "evidence_missing":
            report["policy"] = "reject_missing_feature_evidence"
            report["reason"] = "feature detector could not assess the candidate features"
        elif transition_count is None:
            report["policy"] = "reject_missing_transition_evidence"
            report["reason"] = "transition support count is unavailable for this candidate"
        else:
            report["policy"] = domain_report["policy"]
            report["reason"] = domain_report["reason"]
        report["in_action_support"] = bool(
            report["policy"] == POLICY_OK
            and prefix_table_available
            and transition_count is not None
            and transition_count > 0
            and prefix_count is not None
            and prefix_count > 0
            and report["feature_support"]["status"] in ("not_configured", "in_domain")
        )
        if report["in_action_support"]:
            report["reason"] = "complete action-prefix support and configured feature checks passed"
        return report

    def _build_prediction(
        step: IntervalStepInput,
        features: Mapping[str, float],
        start_rpt_cycle: int,
        *,
        horizon_k: int,
        std_ah: float,
        source: str,
        regime_adjusted: bool,
        assimilation: Mapping[str, Any],
        accepted_history: TwinObservationHistory | None = None,
    ) -> IntervalStepPrediction:
        support_report = assess_support(step, features)
        supported = bool(support_report["in_action_support"] and not allow_unsupported_diagnostic)
        decision_eligible = supported and step.regime is PropagationRegime.FULLY_OPEN_LOOP_K0
        if not supported and not allow_unsupported_diagnostic:
            raise ActionSupportRejected(support_report)

        model_prediction = model.predict_stage1_only(
            features, start_rpt_cycle=start_rpt_cycle, horizon_k=horizon_k
        )
        fade_ah = max(1e-4, -float(model_prediction["predicted_delta_q_obs_ah"]))
        return IntervalStepPrediction(
            predicted_fade_ah=fade_ah,
            interval_uncertainty_std_ah=std_ah,
            regime_adjusted=regime_adjusted,
            accepted_observation_history=accepted_history,
            metadata={
                "stage1_source": source,
                "prediction_mode": "production_control" if decision_eligible else "conditioned_or_diagnostic_prediction",
                "diagnostic_only": allow_unsupported_diagnostic,
                "decision_eligible": decision_eligible,
                "ranking_eligible": decision_eligible,
                "decision_cycle": step.start_cycle,
                "issued_at_cycle": step.issued_at_cycle,
                "target_cycle": step.end_cycle,
                "action_support": support_report,
                "assimilation": dict(assimilation),
                "uncertainty_estimate": {
                    "std_ah": std_ah,
                    "source": "registered_track_d_interval_rmse",
                    "confidence_interval_calibrated": False,
                },
            },
        )

    def predict(step: IntervalStepInput, features: Mapping[str, float], start_rpt_cycle: int) -> IntervalStepPrediction:
        if step.start_cycle == 100:
            std_ah = interval_std_ah_rpt100
            source = "7de_v7_rpt100_k0"
        else:
            std_ah = interval_std_ah_k0
            source = "7de_v7_k0"
        return _build_prediction(
            step,
            features,
            start_rpt_cycle,
            horizon_k=0,
            std_ah=std_ah,
            source=source,
            regime_adjusted=False,
            assimilation={"real_observation_assimilated": False, "horizon_k": None, "regime": "autonomous_open_loop"},
        )

    def _predict_online_real(step: IntervalStepInput) -> IntervalStepPrediction | None:
        if observation_history is None or execution_history is None:
            return None
        # Real assimilation must bind to the controlled trajectory's identity:
        # the observation and executed log must both belong to base_history's cell.
        if (
            base_history.cell_id is None
            or base_history.trajectory_id is None
            or observation_history.cell_id is None
            or observation_history.trajectory_id is None
        ):
            return None
        belief = step.belief_state
        if (
            belief is None or belief.counterfactual or belief.cell_id != base_history.cell_id
            or belief.trajectory_id != base_history.trajectory_id
        ):
            return None
        end_cycle = step.start_cycle + online_horizon_k
        if step.issued_at_cycle < end_cycle:
            return None
        if step.regime is PropagationRegime.ONLINE_CAUSAL_ASSIMILATION_K20_K50:
            if belief is None or belief.current_cycle != end_cycle:
                return None
            belief._validate_native_reference()
        try:
            if execution_history.causal_slice(step.start_cycle).executed_protocol_history != step.executed_actions:
                return None
            causal = validate_real_observation_window(
                observation_history,
                cell_id=base_history.cell_id,
                trajectory_id=base_history.trajectory_id,
                counterfactual=False,
                start_cycle=step.start_cycle,
                end_cycle=end_cycle,
                proposed_action=step.action.code,
                executed_history=execution_history,
            )
            feats = compute_cccv_7de_online_features_from_history(
                causal,
                start_rpt_cycle=step.start_cycle,
                proposed_protocol_code=step.action.code,
                horizon_k=online_horizon_k,
            )
        except ValueError:
            # Cross-cell / cross-action / missing observation: no valid real
            # assimilation window, so fall back to open loop without shrinking.
            return None
        std_ah = interval_std_ah_k20 if online_horizon_k == 20 else interval_std_ah_k50
        replay = step.regime is PropagationRegime.NOMINAL_K50_STAGE1_REPLAY
        source = f"7de_v7_k{online_horizon_k}_{'nominal_replay' if replay else 'real_assimilation'}"
        return _build_prediction(
            step,
            feats,
            min(step.start_cycle, 400),
            horizon_k=online_horizon_k,
            std_ah=std_ah,
            source=source,
            regime_adjusted=True,
            accepted_history=causal,
            assimilation={
                "real_observation_assimilated": True,
                "horizon_k": online_horizon_k,
                "regime": step.regime.value if replay else "real_observation_assimilation",
            },
        )

    def transition(step: IntervalStepInput) -> IntervalStepPrediction:
        full_prefix = tuple(step.executed_actions)
        if step.start_cycle < base_start_cycle:
            raise ValueError("transition cannot precede its causal base history")
        base_prefix = tuple(base_history.executed_protocol_history[: base_start_cycle // 100])
        if full_prefix[: len(base_prefix)] != base_prefix:
            raise ActionSupportRejected(
                {
                    "policy": "reject_prefix_does_not_match_base_history",
                    "reason": "executed prefix differs from the transition's causal base history",
                    "executed_prefix": full_prefix,
                    "expected_base_prefix": base_prefix,
                    "candidate_action": step.action.code,
                    "transition_count": None,
                    "prefix_count": None,
                    "feature_support": {"status": "not_assessed"},
                }
            )
        prev_proto = full_prefix[-1]

        if (
            step.regime in (PropagationRegime.ONLINE_CAUSAL_ASSIMILATION_K20_K50, PropagationRegime.NOMINAL_K50_STAGE1_REPLAY)
            and step.start_cycle in (200, 300, 400)
            and step.end_cycle <= 500
        ):
            online_pred = _predict_online_real(step)
            if online_pred is not None:
                return online_pred
            # No validated real K-cycle observation: fall through to the open-loop
            # K=0 anchor path below (no interval shrinkage).

        if step.start_cycle == 100:
            feats = compute_cccv_7de_rpt100_features_from_history(
                base_history,
                proposed_protocol_code=step.action.code,
                horizon_k=0,
            )
            return predict(step, feats, 100)

        if step.start_cycle == base_start_cycle and base_start_cycle in (200, 300, 400):
            feats = compute_cccv_7dc_start_features_from_history(
                base_history,
                start_rpt_cycle=base_start_cycle,
                proposed_protocol_code=step.action.code,
            )
        else:
            # Recursive counterfactual rollout past anchor: update dynamic state & protocol
            # features while holding unobserved future Q-V/1C fine features at the causal anchor.
            if anchor_features is None:
                # Transition from RPT100->200 into 200->300+: build causal anchor from RPT100 stats.
                q1c_100 = float(base_history.retention_1c_ah[100])
                q_100 = float(base_history.qv_observations[100].endpoint_capacity_ah)
                fade_1 = float(step.prior_fade_ah if step.prior_fade_ah is not None else (q_100 - step.current_q_ah))
                feats = {name: 0.0 for name in STAGE1_7DC_FEATURE_NAMES}
                feats["r1c_next_fade_linear"] = fade_1
                feats["r1c_next_fade_quad"] = fade_1
                feats["r1c_next_fade_tail"] = fade_1
                feats["r1c_pol_gap_r"] = max(0.0, q_100 - q1c_100)
            else:
                feats = dict(anchor_features)
            prior_fade = float(step.prior_fade_ah) if step.prior_fade_ah is not None else (
                feats["prior_fade_rate"] * NOMINAL_CAPACITY_AH
            )
            prior_fade_rate = prior_fade / NOMINAL_CAPACITY_AH
            prior_fade_mah = prior_fade * 1000.0
            sev_delta = sev_map[step.action.code] - sev_map[prev_proto]
            consec = 0
            for code in reversed(full_prefix):
                if code != step.action.code:
                    break
                consec += 1
            feats["is_protocol_D"] = float(step.action.code == "D")
            feats["is_protocol_H"] = float(step.action.code == "H")
            feats["start_rpt_cycle"] = float(min(step.start_cycle, 400))
            feats["prior_fade_rate"] = float(prior_fade_rate)
            feats["prev_is_D"] = float(prev_proto == "D")
            feats["prev_is_H"] = float(prev_proto == "H")
            feats["sev_delta"] = float(sev_delta)
            feats["consec_same_curr_proto"] = float(consec)
            feats["prev_H_prior_fade"] = float(prev_proto == "H") * prior_fade_mah
            feats["sev_delta_prior_fade"] = float(sev_delta * prior_fade_mah)
        return predict(step, feats, min(step.start_cycle, 400))

    return transition


def _load_dev57_split(root: Path) -> tuple[int, ...]:
    split_path = root / "configs" / "internal" / "sbi_0p1c_real_split.json"
    payload = json.loads(split_path.read_text(encoding="utf-8"))
    dev_ids = tuple(int(c) for c in payload["cell_ids"]["development"])
    if len(dev_ids) != 57:
        raise RuntimeError(f"expected 57 development cells, got {len(dev_ids)}")
    return dev_ids


def _aggregate_policy_records(records: Sequence[PolicyEvaluationRecord]) -> dict[str, Any]:
    n = len(records)
    return {
        "n_cells": n,
        "mean_reward": float(np.mean([r.total_reward for r in records])),
        "mean_charge_time_proxy_min": float(np.mean([r.mean_charge_time_proxy_min for r in records])),
        "mean_terminal_soh_mean": float(np.mean([r.terminal_soh_mean for r in records])),
        "mean_terminal_soh_lower_90": float(np.mean([r.terminal_soh_lower for r in records])),
        "min_terminal_soh_lower_90": float(np.min([r.terminal_soh_lower for r in records])),
        "mean_total_fade_mah": float(np.mean([r.total_fade_ah * 1000.0 for r in records])),
        "constraint_satisfaction_rate": float(np.mean([1.0 if r.constraint_satisfied else 0.0 for r in records])),
    }


def run_dev57_track_d_baseline_report(
    *,
    output_dir: str | Path,
    data_dir: str | Path | None = None,
    model_path: str | Path | None = None,
    min_soh_lower_bound: float = 0.80,
) -> dict[str, Any]:
    """Run pure dev57 EOL audit, multi-interval SOH propagation, and M/D/H baseline comparison."""
    from identification_7d.action_conditioned_degradation import ActionSupportDomain, MahalanobisOODDetector
    from identification_7d.cccv_interval_model import (
        compute_cccv_7dc_start_features_from_history,
        compute_cccv_7de_online_features_from_history,
        load_cccv_interval_7d_model,
    )

    repo_root = Path(__file__).resolve().parents[2]
    resolved_data = Path(
        data_dir or os.environ.get("BETABATTERY_DATA_DIR", str(repo_root / "data"))
    ).expanduser().resolve()
    resolved_results = Path(
        os.environ.get("BETABATTERY_RESULTS_DIR", str(repo_root / "results"))
    ).expanduser().resolve()
    resolved_model = Path(
        model_path
        or str(resolved_results / "CCCV" / "stage_a_wave7" / "model_7de_v7_fit" / "joule_mj1_cccv_interval_model.json")
    ).expanduser().resolve()
    out_path = Path(output_dir).expanduser().resolve()
    out_path.mkdir(parents=True, exist_ok=True)
    if any((out_path / name).exists() for name in ("baseline_comparison.json", "summary.md")):
        raise FileExistsError(f"Track D evidence already exists in {out_path}")

    dev_ids = _load_dev57_split(repo_root)
    model = load_cccv_interval_7d_model(resolved_model)

    # Load only dev57 histories through cycle 500 (0 validation/test cells read).
    histories: dict[int, TwinObservationHistory] = {}
    missing_rpt100_cells: list[int] = []
    for cid in dev_ids:
        try:
            histories[cid] = load_joule_observation_history(cell_id=cid, as_of_cycle=500, data_dir=resolved_data)
        except ValueError:
            # e.g. cell_75 has source_curve_not_encodable at RPT100; keep RPT200..500 + Retention.csv.
            missing_rpt100_cells.append(cid)
            hist_fallback = load_joule_observation_history(
                cell_id=cid,
                as_of_cycle=500,
                data_dir=resolved_data,
                include_qv_cycles=(200, 300, 400, 500),
            )
            histories[cid] = replace(
                hist_fallback, missing_cycles=hist_fallback.missing_cycles | frozenset({100}),
            )

    eligible_rpt200_ids = tuple(cid for cid in dev_ids if cid not in missing_rpt100_cells)

    q01_series: dict[int, dict[int, float]] = {}
    q01_rpt100_ref: dict[int, float] = {}
    q1c_series: dict[int, dict[int, float]] = {}
    for cid, hist in histories.items():
        q01_series[cid] = {
            cyc: float(rec.endpoint_capacity_ah)
            for cyc, rec in hist.qv_observations.items()
            if rec.available and rec.endpoint_capacity_ah is not None
        }
        if 100 in q01_series[cid]:
            q01_rpt100_ref[cid] = q01_series[cid][100]
        q1c_series[cid] = dict(hist.retention_1c_ah)

    # 1. EOL / right-censoring audit across 3 definitions x 3 thresholds.
    eol_audits: dict[str, dict[str, Any]] = {}
    for soh_def, series_map, ref_map in (
        (SOHDefinition.Q0P1C_OVER_NOMINAL_3P5AH, q01_series, None),
        (SOHDefinition.Q0P1C_OVER_RPT100, q01_series, q01_rpt100_ref),
        (SOHDefinition.Q1C_OVER_NOMINAL_3P5AH, q1c_series, None),
    ):
        eol_audits[soh_def.value] = {}
        for thr in (0.80, 0.85, 0.90):
            res = audit_eol_label_eligibility(
                series_map,
                soh_definition=soh_def,
                eol_threshold=thr,
                max_observed_cycle=500,
                reference_capacity_by_cell=ref_map,
            )
            eol_audits[soh_def.value][f"thr_{int(round(thr * 100))}pct"] = res.to_dict()

    # 2. Multi-interval SOH propagation comparison on dev57 realized protocols (RPT200 -> RPT500).
    report_regimes = (
        PropagationRegime.FULLY_OPEN_LOOP_K0, PropagationRegime.PERIODIC_REAL_RPT_UPDATE,
        PropagationRegime.NOMINAL_K50_STAGE1_REPLAY,
    )
    regime_errors: dict[str, dict[int, list[float]]] = {
        r.value: {300: [], 400: [], 500: []} for r in report_regimes
    }
    regime_cov90: dict[str, dict[int, list[bool]]] = {
        r.value: {300: [], 400: [], 500: []} for r in report_regimes
    }
    regime_width90_mah: dict[str, dict[int, list[float]]] = {
        r.value: {300: [], 400: [], 500: []} for r in report_regimes
    }

    for cid in eligible_rpt200_ids:
        hist = histories[cid]
        causal_200 = hist.causal_slice(200)
        q200 = q01_series[cid][200]
        q100 = q01_series[cid].get(100)
        prior_fade_200 = (q100 - q200) if q100 is not None else None
        realized_seq = tuple(hist.executed_protocol_history[2:5])  # stages 3,4,5 (200->500)

        # K=0 open-loop transition
        t_k0 = make_frozen_7de_transition(
            model=model, base_history=causal_200, base_start_cycle=200, allow_unsupported_diagnostic=True,
        )

        # Historical nominal replay refreshes the actual start features and uses Stage1 K50.
        def t_nominal_k50(step: IntervalStepInput, h_full: TwinObservationHistory = hist) -> IntervalStepPrediction:
            if step.end_cycle <= 500:
                causal = validate_real_observation_window(
                    h_full, cell_id=h_full.cell_id, trajectory_id=h_full.trajectory_id,
                    counterfactual=False, start_cycle=step.start_cycle, end_cycle=step.start_cycle + 50,
                    proposed_action=step.action.code, executed_history=h_full,
                )
                feats_k50 = compute_cccv_7de_online_features_from_history(
                    causal,
                    start_rpt_cycle=step.start_cycle,
                    proposed_protocol_code=step.action.code,
                    horizon_k=50,
                )
                pred_k50 = model.predict_stage1_only(feats_k50, start_rpt_cycle=step.start_cycle, horizon_k=50)
                return IntervalStepPrediction(
                    predicted_fade_ah=max(1e-4, -float(pred_k50["predicted_delta_q_obs_ah"])),
                    interval_uncertainty_std_ah=DEFAULT_INTERVAL_STD_AH_BY_K[50],
                    regime_adjusted=True,
                    metadata={"stage1_source": "7de_v7_k50_nominal_replay", "decision_eligible": False},
                )
            return t_k0(step)

        # Periodic real RPT transition: refreshes real causal start features at RPT300/RPT400
        def t_periodic(step: IntervalStepInput, h_full: TwinObservationHistory = hist) -> IntervalStepPrediction:
            if step.start_cycle in (200, 300, 400):
                feats_k0 = compute_cccv_7dc_start_features_from_history(
                    h_full.causal_slice(step.start_cycle),
                    start_rpt_cycle=step.start_cycle,
                    proposed_protocol_code=step.action.code,
                )
                pred_k0 = model.predict_stage1_only(feats_k0, start_rpt_cycle=step.start_cycle, horizon_k=0)
                return IntervalStepPrediction(
                    predicted_fade_ah=max(1e-4, -float(pred_k0["predicted_delta_q_obs_ah"])),
                    interval_uncertainty_std_ah=DEFAULT_INTERVAL_STD_AH_BY_K[0],
                    regime_adjusted=False,
                )
            return t_k0(step)

        for regime in report_regimes:
            if regime is PropagationRegime.NOMINAL_K50_STAGE1_REPLAY:
                fn = t_nominal_k50
            elif regime is PropagationRegime.PERIODIC_REAL_RPT_UPDATE:
                fn = t_periodic
            else:
                fn = t_k0
            obs_rpts = {300: q01_series[cid][300], 400: q01_series[cid][400]} if (
                regime is PropagationRegime.PERIODIC_REAL_RPT_UPDATE
            ) else None
            prop = propagate_multi_interval_soh(
                initial_q_ah=q200,
                start_cycle=200,
                action_sequence=realized_seq,
                initial_action_history=causal_200.executed_protocol_history,
                transition_fn=fn,
                regime=regime,
                initial_prior_fade_ah=prior_fade_200,
                observed_rpt_capacities_ah=obs_rpts,
                real_observation_history=hist if obs_rpts else None,
                execution_history=hist if obs_rpts else None,
                initial_belief=TwinBeliefState(
                    None, None, 200, None, cell_id=cid, trajectory_id=causal_200.trajectory_id,
                    observation_history=causal_200,
                ) if regime is not PropagationRegime.FULLY_OPEN_LOOP_K0 else None,
            )
            z90 = _confidence_z_score(0.90)
            for fc in prop.forecasts:
                if fc.cycle in (300, 400, 500):
                    q_true = q01_series[cid][fc.cycle]
                    # Score strictly on pre-assimilation prediction (never post-overwrite observed capacity).
                    q_eval = fc.pre_assimilation_q_mean_ah if fc.pre_assimilation_q_mean_ah is not None else fc.q_mean_ah
                    std_eval = fc.pre_assimilation_uncertainty_std_ah if fc.pre_assimilation_uncertainty_std_ah is not None else fc.uncertainty_std_ah
                    hw_eval = z90 * std_eval
                    regime_errors[regime.value][fc.cycle].append(abs(q_eval - q_true) * 1000.0)
                    regime_cov90[regime.value][fc.cycle].append((q_eval - hw_eval) <= q_true <= (q_eval + hw_eval))
                    regime_width90_mah[regime.value][fc.cycle].append(2.0 * hw_eval * 1000.0)

    propagation_summary: dict[str, Any] = {}
    for regime_key in regime_errors:
        propagation_summary[regime_key] = {
            f"RPT{cyc}": {
                "mae_mah": float(np.mean(regime_errors[regime_key][cyc])),
                "rmse_mah": float(np.sqrt(np.mean(np.square(regime_errors[regime_key][cyc])))),
                "empirical_90pct_coverage": float(np.mean(regime_cov90[regime_key][cyc])),
                "mean_90pct_width_mah": float(np.mean(regime_width90_mah[regime_key][cyc])),
            }
            for cyc in (300, 400, 500)
        }

    # Explicit out-of-domain 500->600 check on first eligible dev cell to record mandatory censoring behavior.
    demo_cid = eligible_rpt200_ids[0]
    c1_hist_500 = histories[demo_cid]
    ood_demo = propagate_multi_interval_soh(
        initial_q_ah=q01_series[demo_cid][400],
        start_cycle=400,
        action_sequence=("M", "M"),
        initial_action_history=c1_hist_500.executed_protocol_history[:4],
        transition_fn=make_frozen_7de_transition(
            model=model, base_history=c1_hist_500.causal_slice(400), base_start_cycle=400,
            allow_unsupported_diagnostic=True,
        ),
        regime=PropagationRegime.FULLY_OPEN_LOOP_K0,
    )

    # 3. Homologous counterfactual M/D/H decision baseline on dev56 (RPT200 -> RPT500, 27 sequences + rules).
    safety = TwinSafetyConstraints(min_soh_lower_bound=min_soh_lower_bound, max_cycle_horizon=500)
    reward_spec = TwinRewardSpec(charge_speed_weight=1.0, fade_penalty_weight=25.0, uncertainty_penalty_weight=2.0)
    dev_features = [
        compute_cccv_7dc_start_features_from_history(
            history.causal_slice(start), start_rpt_cycle=start,
            proposed_protocol_code=history.executed_protocol_history[start // 100],
        )
        for history in histories.values()
        for start in (200, 300, 400)
        if start in history.qv_observations and start - 100 in history.qv_observations
    ]
    support_domain = ActionSupportDomain.from_histories(
        [histories[cid].executed_protocol_history for cid in eligible_rpt200_ids],
        ood_detector=MahalanobisOODDetector.fit(dev_features),
    )

    by_policy_records: dict[str, list[PolicyEvaluationRecord]] = {}
    by_policy_rejections: dict[str, list[dict[str, Any]]] = {}
    for cid in eligible_rpt200_ids:
        causal_200 = histories[cid].causal_slice(200)
        q200 = q01_series[cid][200]
        q100 = q01_series[cid].get(100)
        prior_fade_200 = (q100 - q200) if q100 is not None else None
        t_fn = make_frozen_7de_transition(
            model=model, base_history=causal_200, base_start_cycle=200, support_domain=support_domain,
        )

        def env_factory(
            q_init: float = q200,
            p_fade: float | None = prior_fade_200,
            hist_codes: tuple[str, ...] = causal_200.executed_protocol_history,
            fn: TransitionCallable = t_fn,
        ) -> tuple[TwinChargingControlEnv, TwinControlState]:
            env = TwinChargingControlEnv(
                transition_fn=fn,
                safety_constraints=safety,
                reward_spec=reward_spec,
                regime=PropagationRegime.FULLY_OPEN_LOOP_K0,
            )
            st, _ = env.reset(
                initial_q_ah=q_init,
                start_cycle=200,
                horizon_intervals=3,
                initial_action_history=hist_codes,
                initial_prior_fade_ah=p_fade,
            )
            return env, st

        comp = enumerate_mdh_policies(
            env_factory,
            horizon_intervals=3,
            reward_spec=reward_spec,
            safety_constraints=safety,
        )
        for rec in (*comp.enumerated_policies, *comp.rule_baselines):
            by_policy_records.setdefault(rec.policy_id, []).append(rec)
        for rejected in comp.rejected_policies:
            by_policy_rejections.setdefault(rejected.policy_id, []).append({"cell_id": cid, **rejected.to_dict()})

    cohort_policies: list[dict[str, Any]] = []
    for pid in sorted(by_policy_records.keys() | by_policy_rejections.keys()):
        recs = by_policy_records.get(pid, [])
        rejected = by_policy_rejections.get(pid, [])
        eligible = [record for record in recs if record.constraint_satisfied and record.steps_completed == 3]
        agg = _aggregate_policy_records(eligible) if eligible else {"n_cells": 0, "mean_reward": None}
        agg.update(
            {
                "policy_id": pid,
                "policy_type": recs[0].policy_type if recs else rejected[0]["policy_type"],
                "attempted_cells": len(eligible_rpt200_ids),
                "action_support_rejected_cells": len(rejected),
                "other_ineligible_cells": len(recs) - len(eligible),
                "constraint_satisfaction_rate": len(eligible) / len(eligible_rpt200_ids),
                "simulated_model_ranking_only": True,
                "real_cell_lifetime_gain_verified": False,
            }
        )
        cohort_policies.append(agg)

    # Mark cohort-level Pareto front across enumerated policies
    enum_agg = [p for p in cohort_policies if p["policy_type"] == "enumerated"]
    comparable_policies = [p for p in enum_agg if p["n_cells"] == len(eligible_rpt200_ids)]
    pareto_cohort: list[dict[str, Any]] = []
    for cand in comparable_policies:
        dominated = any(
            (
                other["policy_id"] != cand["policy_id"]
                and other["mean_charge_time_proxy_min"] <= cand["mean_charge_time_proxy_min"] + 1e-12
                and other["mean_terminal_soh_mean"] >= cand["mean_terminal_soh_mean"] - 1e-12
                and other["mean_terminal_soh_lower_90"] >= cand["mean_terminal_soh_lower_90"] - 1e-12
                and (
                    other["mean_charge_time_proxy_min"] < cand["mean_charge_time_proxy_min"] - 1e-12
                    or other["mean_terminal_soh_mean"] > cand["mean_terminal_soh_mean"] + 1e-12
                    or other["mean_terminal_soh_lower_90"] > cand["mean_terminal_soh_lower_90"] + 1e-12
                )
            )
            for other in comparable_policies
        )
        cand["pareto_optimal"] = not dominated
        if cand["pareto_optimal"]:
            pareto_cohort.append(cand)
    pareto_cohort.sort(key=lambda item: item["mean_charge_time_proxy_min"])

    rule_agg = {p["policy_id"]: p for p in cohort_policies if p["policy_type"] == "rule_baseline"}
    best_reward_cohort = max(comparable_policies, key=lambda item: item["mean_reward"], default=None)

    # Also evaluate health_aware_rule action distribution across the 57 dev cells
    ha_sequences: dict[str, int] = {}
    for rec in by_policy_records.get("health_aware_rule", ()):
        seq_key = "".join(rec.action_sequence)
        ha_sequences[seq_key] = ha_sequences.get(seq_key, 0) + 1

    report = {
        "schema_version": 2,
        "track": "issue33_track_d_early_rul_and_control",
        "scope": "dev57_only",
        "dev_cells_only": True,
        "development_cell_count": len(dev_ids),
        "eligible_rpt200_rollout_cell_count": len(eligible_rpt200_ids),
        "excluded_rpt100_missing_qv_cells": missing_rpt100_cells,
        "validation_cells_read": 0,
        "test_cells_read": 0,
        "zero_new_dfn_solves": True,
        "model_artifact": str(resolved_model),
        "simulated_model_ranking_only": True,
        "real_cell_lifetime_gain_verified": False,
        "isothermal_25c_model_only": True,
        "thermal_safety_verified": False,
        "parameter_truth_available": False,
        "verdict_emitted": False,
        "eol_censoring_audits": eol_audits,
        "multi_interval_propagation_rpt200_to_500": propagation_summary,
        "beyond_500_cycle_censoring_demo": ood_demo.to_dict(),
        "mdh_counterfactual_decision_rpt200_to_500": {
            "horizon_intervals": 3,
            "safety_constraints": {
                "min_soh_lower_bound": safety.min_soh_lower_bound,
                "max_single_interval_fade_ah": safety.max_single_interval_fade_ah,
                "max_cycle_horizon": safety.max_cycle_horizon,
                "isothermal_25c_model_only": safety.isothermal_25c_model_only,
                "thermal_safety_verified": safety.thermal_safety_verified,
            },
            "reward_spec": {
                "charge_speed_weight": reward_spec.charge_speed_weight,
                "fade_penalty_weight": reward_spec.fade_penalty_weight,
                "uncertainty_penalty_weight": reward_spec.uncertainty_penalty_weight,
                "constraint_violation_penalty": reward_spec.constraint_violation_penalty,
            },
            "best_reward_enumerated_policy": best_reward_cohort,
            "pareto_front": pareto_cohort,
            "rule_baselines": rule_agg,
            "health_aware_rule_sequence_counts": dict(sorted(ha_sequences.items())),
            "all_enumerated_policies": enum_agg,
            "support_rejections": by_policy_rejections,
        },
    }

    json_path = out_path / "baseline_comparison.json"
    with json_path.open("x", encoding="utf-8") as handle:
        handle.write(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n")

    # Write concise human-readable markdown summary
    lines = [
        "# Issue #33 Track D — 纯 dev57 早期寿命口径、多区间不确定度传播与 M/D/H 决策基线报告",
        "",
        "- **合规边界**：`scope=dev57_only`（57 颗纯开发芯），`validation_cells_read=0`、`test_cells_read=0`、`zero_new_dfn_solves=true`。",
        "- **科学声明**：`simulated_model_ranking_only=true`、`real_cell_lifetime_gain_verified=false`、`isothermal_25c_model_only=true`、`thermal_safety_verified=false`、`parameter_truth_available=false`、`verdict_emitted=false`。",
        "- **严禁外推声明**：Joule `Retention.csv` 截止于 500 圈；本报告不将 500 圈外推 EOL 当作实测标签，不作为热安全证明，也不宣称未经实芯验证的寿命收益。",
        "",
        "## 1. EOL 与右删失资格核查（dev57，500 圈窗）",
        "",
        "| SOH 口径 | 阈值 | 有效芯数 | 实测达标 | 右删失率 | 监督 RUL 域支持 | 推荐合法评价域 |",
        "| --- | ---: | ---: | ---: | ---: | --- | --- |",
    ]
    for soh_key, thrs in eol_audits.items():
        for thr_key, rec in thrs.items():
            lines.append(
                f"| `{soh_key}` | {int(round(rec['eol_threshold']*100))}% | {rec['n_evaluated']} | "
                f"{rec['observed_eol_count']}/{rec['n_evaluated']} ({rec['observed_eol_rate']*100:.1f}%) | "
                f"{rec['right_censored_rate']*100:.1f}% | `{rec['supervised_rul_domain_supported']}` | "
                f"{', '.join(rec['recommended_evaluation_domains'])} |"
            )

    lines.extend(
        [
            "",
            "## 2. 多区间 SOH 预测与不确定度传播（dev56 实执行轨迹 `RPT200 → RPT500`，严格同化前评分）",
            "",
            "> 注：下表基于冻结全 dev `7D-E` v7 模型在 56 颗有 `RPT100` 锚点的开发芯上的轨迹传播对照（排除缺 `RPT100 Q-V` 的 `cell_75`；所有口径含 `periodic_real_rpt_update` 均按**同化前一步预测**评分，绝不以实测覆盖后的 `0.00 mAh` 计入误差；1C EOL 判定为单点穿越、未做噪声平滑；严格整芯 LOO 基准见 `offline_audit/summary.md`）。",
            "",
            "| 同化口径 | RPT300 MAE / 90%覆盖 / 均宽 | RPT400 MAE / 90%覆盖 / 均宽 | RPT500 MAE / 90%覆盖 / 均宽 |",
            "| --- | --- | --- | --- |",
        ]
    )
    for r_key, stats in propagation_summary.items():
        r3, r4, r5 = stats["RPT300"], stats["RPT400"], stats["RPT500"]
        lines.append(
            f"| `{r_key}` | "
            f"{r3['mae_mah']:.2f} mAh / {r3['empirical_90pct_coverage']*100:.1f}% / {r3['mean_90pct_width_mah']:.1f} mAh | "
            f"{r4['mae_mah']:.2f} mAh / {r4['empirical_90pct_coverage']*100:.1f}% / {r4['mean_90pct_width_mah']:.1f} mAh | "
            f"{r5['mae_mah']:.2f} mAh / {r5['empirical_90pct_coverage']*100:.1f}% / {r5['mean_90pct_width_mah']:.1f} mAh |"
        )

    f600 = ood_demo.forecasts[-1]
    lines.extend(
        [
            "",
            f"- **超 500 圈域外护栏验证（示例 `cell_{dev_ids[0]}` @ cycle {f600.cycle}）**："
            f"`within_observed_500_cycle_domain={f600.within_observed_500_cycle_domain}`, "
            f"`rul_estimate_status={f600.rul_estimate_status}`。",
            "",
            "## 3. 同源反事实 M/D/H 决策基线对比（dev56，`RPT200 → RPT500`，仅模型模拟排序）",
            "",
            "| 策略 | 可选／尝试 | 支持域拒绝 | 其他约束未通过 |",
            "| --- | ---: | ---: | ---: |",
        ]
    )
    for p in (*rule_agg.values(), *enum_agg):
        lines.append(
            f"| `{p['policy_id']}` | {p['n_cells']}/{p['attempted_cells']} | "
            f"{p['action_support_rejected_cells']} | {p['other_ineligible_cells']} |"
        )
    lines.extend(
        [
            "",
            f"- `health_aware_rule` 在 {len(eligible_rpt200_ids)} 芯上的自适应序列分布：`{dict(sorted(ha_sequences.items()))}`。",
            "- 队列级最优策略只从全部开发芯均可执行的候选中选择。策略评估范围是 25°C 等温代理预测。",
        ]
    )
    with (out_path / "summary.md").open("x", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")
    return report


if __name__ == "__main__":
    _repo_root = Path(__file__).resolve().parents[2]
    _results_root = Path(os.environ.get("BETABATTERY_RESULTS_DIR", str(_repo_root / "results"))).expanduser().resolve()
    default_out = _results_root / "CCCV" / "issue33_digital_twin" / "round2" / "track_d_replay"
    run_dev57_track_d_baseline_report(output_dir=default_out)
