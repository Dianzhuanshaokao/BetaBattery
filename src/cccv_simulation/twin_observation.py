"""Immutable observation, belief, action, and transition contracts for the twin.

This module contains data contracts and lightweight causal operations only. It
does not run a battery model or infer parameter truth.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from enum import Enum
import json
import math
import os
from pathlib import Path
from types import MappingProxyType
from typing import Mapping

import numpy as np


class ObservationSource(str, Enum):
    REAL = "real_observation"
    SIMULATED = "simulated_observation"
    NONE = "none"


class AssimilationMode(str, Enum):
    AUTONOMOUS_OPEN_LOOP = "autonomous_open_loop"
    REAL_OBSERVATION_ASSIMILATION = "real_observation_assimilation"
    SIMULATED_ROLLOUT = "simulated_rollout"


def _validate_cell_id(cell_id: int | None, *, owner: str) -> None:
    if cell_id is not None and (
        isinstance(cell_id, bool) or not isinstance(cell_id, int) or cell_id <= 0
    ):
        raise ValueError(f"{owner} cell_id must be a positive integer or None")


def _validate_trajectory_id(trajectory_id: str | None, *, owner: str) -> None:
    if trajectory_id is not None and (
        not isinstance(trajectory_id, str) or not trajectory_id.strip()
    ):
        raise ValueError(f"{owner} trajectory_id must be a nonempty string or None")


@dataclass(frozen=True)
class AssimilationHorizon:
    k: int
    max_observed_cycle: int

    def __post_init__(self):
        if isinstance(self.k, bool) or self.k not in (0, 20, 50):
            raise ValueError("assimilation horizon K must be 0, 20, or 50")
        if isinstance(self.max_observed_cycle, bool) or not isinstance(self.max_observed_cycle, int) or self.max_observed_cycle < 0:
            raise ValueError("max_observed_cycle must be a nonnegative integer")


@dataclass(frozen=True)
class QVObsRecord:
    qv: np.ndarray | None
    endpoint_capacity_ah: float | None
    rpt_cycle: int
    source: ObservationSource | str = ObservationSource.REAL
    missing_mask: np.ndarray | None = None
    available: bool = True
    cell_id: int | None = None
    trajectory_id: str | None = None

    def __post_init__(self):
        source = ObservationSource(self.source)
        object.__setattr__(self, "source", source)
        _validate_cell_id(self.cell_id, owner="Q-V observation")
        _validate_trajectory_id(self.trajectory_id, owner="Q-V observation")
        if isinstance(self.rpt_cycle, bool) or not isinstance(self.rpt_cycle, int) or self.rpt_cycle < 0:
            raise ValueError("rpt_cycle must be a nonnegative integer")
        mask = None
        if self.missing_mask is not None:
            mask = np.array(self.missing_mask, dtype=bool, copy=True)
            if mask.shape != (100, 2):
                raise ValueError("Q-V missing_mask must have shape (100, 2)")
            mask.setflags(write=False)
        if self.available:
            if self.qv is None or self.endpoint_capacity_ah is None:
                raise ValueError("available Q-V observation requires curve and endpoint capacity")
            a = np.array(self.qv, dtype=np.float64, copy=True)
            if a.shape != (100, 2):
                raise ValueError("Q-V observation must have shape (100, 2)")
            if not np.isfinite(a[~mask] if mask is not None else a).all():
                raise ValueError("unmasked Q-V observation values must be finite")
            a.setflags(write=False)
            object.__setattr__(self, "qv", a)
            cap = float(self.endpoint_capacity_ah)
            if not math.isfinite(cap) or cap <= 0:
                raise ValueError("endpoint capacity must be finite and positive")
            object.__setattr__(self, "endpoint_capacity_ah", cap)
        elif self.qv is not None or self.endpoint_capacity_ah is not None:
            raise ValueError("unavailable Q-V record cannot carry fabricated values")
        elif mask is not None:
            raise ValueError("unavailable Q-V record cannot carry a missing_mask without a curve")
        if mask is not None:
            object.__setattr__(self, "missing_mask", mask)


@dataclass(frozen=True)
class TwinObservationHistory:
    executed_protocol_history: tuple[str, ...]
    qv_observations: Mapping[int, QVObsRecord]
    retention_1c_ah: Mapping[int, float]
    retention_1c_source: Mapping[int, str]
    missing_cycles: frozenset[int]
    as_of_cycle: int
    executed_action_by_cycle: Mapping[int, str] = field(default_factory=dict)
    cell_id: int | None = None
    trajectory_id: str | None = None

    def __post_init__(self):
        if isinstance(self.as_of_cycle, bool) or not isinstance(self.as_of_cycle, int) or self.as_of_cycle < 0:
            raise ValueError("as_of_cycle must be a nonnegative integer")
        protocols = tuple(self.executed_protocol_history)
        if any(not isinstance(code, str) or len(code) != 1 or code not in "MDH" for code in protocols):
            raise ValueError("executed protocol history must contain M/D/H codes")
        if len(protocols) > self.as_of_cycle // 100:
            raise ValueError("executed protocol history exceeds completed stages at as_of_cycle")
        _validate_cell_id(self.cell_id, owner="observation history")
        _validate_trajectory_id(self.trajectory_id, owner="observation history")
        object.__setattr__(self, "executed_protocol_history", protocols)
        qv = {int(k): v for k, v in self.qv_observations.items()}
        retention = {int(k): float(v) for k, v in self.retention_1c_ah.items()}
        sources = {int(k): v.value if isinstance(v, ObservationSource) else str(v)
                   for k, v in self.retention_1c_source.items()}
        actions_by_cycle = {int(k): str(v) for k, v in self.executed_action_by_cycle.items()}
        if (
            any(c > self.as_of_cycle for c in qv)
            or any(c > self.as_of_cycle for c in retention)
            or any(c > self.as_of_cycle for c in actions_by_cycle)
        ):
            raise ValueError("future observation or executed action exceeds as_of_cycle")
        if any(c <= 0 for c in actions_by_cycle):
            raise ValueError("executed_action_by_cycle requires positive cycle numbers")
        if any(len(code) != 1 or code not in "MDH" for code in actions_by_cycle.values()):
            raise ValueError("executed_action_by_cycle must contain single-character M/D/H codes")
        for c, record in qv.items():
            if not isinstance(record, QVObsRecord):
                raise TypeError("qv_observations values must be QVObsRecord instances")
            if record.rpt_cycle != c:
                raise ValueError("Q-V mapping key must equal record rpt_cycle")
            if self.cell_id is not None and record.cell_id is not None and record.cell_id != self.cell_id:
                raise ValueError("Q-V observation cell identity differs from its history")
            if (
                self.trajectory_id is not None and record.trajectory_id is not None
                and record.trajectory_id != self.trajectory_id
            ):
                raise ValueError("Q-V observation trajectory identity differs from its history")
            if record.source is ObservationSource.SIMULATED and sources.get(c) == ObservationSource.REAL.value:
                raise ValueError("simulated observation cannot be labelled as real")
        if any(not math.isfinite(v) or v <= 0 for v in retention.values()):
            raise ValueError("retention capacities must be finite and positive")
        if any(c > self.as_of_cycle for c in sources):
            raise ValueError("future retention source exceeds as_of_cycle")
        for cycle, code in actions_by_cycle.items():
            stage_index = (cycle - 1) // 100
            if stage_index < len(protocols) and protocols[stage_index] != code:
                raise ValueError("per-cycle executed action conflicts with completed protocol stage")
        object.__setattr__(self, "qv_observations", MappingProxyType(qv))
        object.__setattr__(self, "retention_1c_ah", MappingProxyType(retention))
        object.__setattr__(self, "retention_1c_source", MappingProxyType(sources))
        object.__setattr__(self, "executed_action_by_cycle", MappingProxyType(actions_by_cycle))
        object.__setattr__(self, "missing_cycles", frozenset(self.missing_cycles))

    def executed_action_in_window(self, start_cycle: int, end_cycle: int) -> str | None:
        """Return the single executed M/D/H code covering [start_cycle..end_cycle], or None if unknown/mixed."""
        if start_cycle < 1 or start_cycle > end_cycle or end_cycle > self.as_of_cycle:
            return None
        codes: set[str] = set()
        for cycle in range(start_cycle, end_cycle + 1):
            code = self.executed_action_by_cycle.get(cycle)
            if code is None:
                stage_idx = (cycle - 1) // 100
                if stage_idx < len(self.executed_protocol_history) and (stage_idx + 1) * 100 <= end_cycle:
                    code = self.executed_protocol_history[stage_idx]
            if code is None:
                return None
            codes.add(code)
        return next(iter(codes)) if len(codes) == 1 else None

    def causal_slice(self, as_of_cycle: int) -> "TwinObservationHistory":
        if isinstance(as_of_cycle, bool) or not isinstance(as_of_cycle, int) or not 0 <= as_of_cycle <= self.as_of_cycle:
            raise ValueError("causal slice must not extend beyond available as_of_cycle")
        qv = {c: v for c, v in self.qv_observations.items() if c <= as_of_cycle}
        retention = {c: v for c, v in self.retention_1c_ah.items() if c <= as_of_cycle}
        # Each protocol code represents one 100-cycle stage; only completed stages survive.
        protocols = self.executed_protocol_history[: as_of_cycle // 100]
        actions = {c: v for c, v in self.executed_action_by_cycle.items() if c <= as_of_cycle}
        return TwinObservationHistory(protocols, qv, retention,
            {c: s for c, s in self.retention_1c_source.items() if c <= as_of_cycle},
            frozenset(c for c in self.missing_cycles if c <= as_of_cycle), as_of_cycle,
            executed_action_by_cycle=actions, cell_id=self.cell_id,
            trajectory_id=self.trajectory_id)


@dataclass(frozen=True)
class TwinActionPlan:
    proposed_protocol_code: str | None = None
    proposed_action_sequence: tuple[str, ...] = ()

    def __post_init__(self):
        if self.proposed_protocol_code is not None and (len(self.proposed_protocol_code) != 1 or self.proposed_protocol_code not in "MDH"):
            raise ValueError("proposed protocol must be M, D, or H")
        sequence = tuple(self.proposed_action_sequence)
        if any(not isinstance(code, str) or len(code) != 1 or code not in "MDH" for code in sequence):
            raise ValueError("proposed action sequence must contain single-character M/D/H codes")
        object.__setattr__(self, "proposed_action_sequence", sequence)


@dataclass(frozen=True)
class InventoryAdjustmentLedger:
    """Numerical whole-cell closure and physically separate 11D assimilation accounting."""

    whole_cell_lithium_closure_residual_mol: float = 0.0
    assimilation_11d_lithium_delta_mol: float = 0.0
    assimilation_11d_capacity_delta_ah: float = 0.0
    m1_e0_ah: float | None = None

    @property
    def physical_evolution_lithium_delta_mol(self) -> float:
        """Legacy read-only alias for numerical closure, not lithium-pool transfer."""
        return self.whole_cell_lithium_closure_residual_mol


@dataclass(frozen=True)
class TwinBeliefState:
    physical_state_ref: object | None
    checkpoint_ref: object | None
    current_cycle: int
    model_time_s: float | None
    seven_d_log10: tuple[float, ...] = ()
    d_sei_log10: float | None = None
    parameter_truth_available: bool = False
    verdict_emitted: bool = False
    observation_history: TwinObservationHistory | None = None
    ledger: InventoryAdjustmentLedger = field(default_factory=InventoryAdjustmentLedger)
    cell_id: int | None = None
    trajectory_id: str | None = None
    counterfactual: bool = False
    simulated_history: TwinObservationHistory | None = None
    eleven_d_coordinates: tuple[float, ...] = ()
    parameter_support: Mapping[str, object] = field(default_factory=dict)
    prediction_uncertainty_ah: float | None = None

    def __post_init__(self):
        if isinstance(self.current_cycle, bool) or not isinstance(self.current_cycle, int) or self.current_cycle < 0:
            raise ValueError("current_cycle must be a nonnegative integer")
        if self.model_time_s is not None:
            if not math.isfinite(float(self.model_time_s)) or self.model_time_s < 0:
                raise ValueError("model_time_s must be finite and nonnegative or None")
        if self.seven_d_log10 and any(not math.isfinite(float(v)) for v in self.seven_d_log10):
            raise ValueError("seven_d_log10 values must be finite")
        _validate_cell_id(self.cell_id, owner="belief state")
        _validate_trajectory_id(self.trajectory_id, owner="belief state")
        if not isinstance(self.counterfactual, bool):
            raise ValueError("counterfactual must be a bool")
        if self.observation_history is not None:
            if self.cell_id is not None and self.observation_history.cell_id is not None and self.cell_id != self.observation_history.cell_id:
                raise ValueError("belief state cell identity differs from observation history")
            if (
                not self.counterfactual and self.trajectory_id is not None
                and self.observation_history.trajectory_id is not None
                and self.trajectory_id != self.observation_history.trajectory_id
            ):
                raise ValueError("belief state trajectory identity differs from observation history")
            if self.observation_history.as_of_cycle > self.current_cycle:
                raise ValueError("belief cannot carry observations later than its current cycle")
        if self.simulated_history is not None and not isinstance(self.simulated_history, TwinObservationHistory):
            raise TypeError("simulated_history must be a TwinObservationHistory or None")
        if self.simulated_history is not None:
            simulated = self.simulated_history
            if simulated.as_of_cycle > self.current_cycle:
                raise ValueError("simulated history exceeds the current belief cycle")
            if any(r.source is ObservationSource.REAL for r in simulated.qv_observations.values()) or any(
                source == ObservationSource.REAL.value for source in simulated.retention_1c_source.values()
            ):
                raise ValueError("simulated history cannot carry real observations")
        coordinates = tuple(float(value) for value in self.eleven_d_coordinates)
        if coordinates and (len(coordinates) != 11 or not all(math.isfinite(value) for value in coordinates)):
            raise ValueError("eleven_d_coordinates must contain eleven finite values when provided")
        object.__setattr__(self, "eleven_d_coordinates", coordinates)
        if not isinstance(self.parameter_support, Mapping):
            raise TypeError("parameter_support must be a mapping")
        object.__setattr__(self, "parameter_support", MappingProxyType(dict(self.parameter_support)))
        if self.prediction_uncertainty_ah is not None and (
            not math.isfinite(float(self.prediction_uncertainty_ah)) or self.prediction_uncertainty_ah < 0
        ):
            raise ValueError("prediction_uncertainty_ah must be finite and nonnegative or None")
        self._validate_native_reference()

    def _validate_native_reference(self) -> None:
        """Check source and coordinates exposed by native references."""
        for reference in (self.physical_state_ref, self.checkpoint_ref):
            if reference is None:
                continue
            metadata = getattr(reference, "metadata", None)
            if not isinstance(metadata, Mapping):
                metadata = {}
            native_cell_id = getattr(reference, "cell_id", metadata.get("cell_id"))
            if self.cell_id is not None and native_cell_id is not None and native_cell_id != self.cell_id:
                raise ValueError("belief state cell_id differs from native reference")
            native_cycle = getattr(reference, "last_accepted_cycle", None)
            if native_cycle is None:
                native_cycle = getattr(reference, "current_cycle", getattr(reference, "rpt_cycle", metadata.get("rpt_cycle")))
            if native_cycle is not None and native_cycle != self.current_cycle:
                raise ValueError("belief state current_cycle differs from native reference")
            native_time = getattr(reference, "model_time_s", None)
            if native_time is not None and (
                self.model_time_s is None
                or not math.isclose(float(native_time), self.model_time_s, rel_tol=0.0, abs_tol=1e-9)
            ):
                raise ValueError("belief state model_time_s differs from native reference")
            coordinates = getattr(reference, "log10_7d_parameters", getattr(reference, "seven_d_log10_values", None))
            if self.seven_d_log10 and coordinates is not None and tuple(coordinates) != tuple(self.seven_d_log10):
                raise ValueError("belief state 7D coordinates differ from native reference")
            provenance = getattr(reference, "state_provenance", getattr(reference, "provenance", None))
            if isinstance(provenance, Mapping) and (
                provenance.get("is_counterfactual") is True
                or provenance.get("checkpoint_origin") == "counterfactual_simulated"
            ) and not self.counterfactual:
                raise ValueError("counterfactual native reference requires a counterfactual belief")

    @property
    def state_kind(self) -> str:
        return "native_physical" if self.physical_state_ref is not None or self.checkpoint_ref is not None else "predictive_belief"


@dataclass(frozen=True)
class TwinTransitionResult:
    state: TwinBeliefState
    action_plan: TwinActionPlan
    assimilation_mode: AssimilationMode
    horizon: AssimilationHorizon
    transition_context: Mapping[str, object] = field(default_factory=dict)


def _require_history_identity(
    history: TwinObservationHistory, *, cell_id: int, trajectory_id: str, owner: str
) -> None:
    if history.cell_id != cell_id:
        raise ValueError(f"{owner} cell identity does not match requested cell_id")
    if history.trajectory_id != trajectory_id:
        raise ValueError(f"{owner} trajectory identity does not match requested trajectory_id")


def _validate_execution_prefix(
    history: TwinObservationHistory, executed_history: TwinObservationHistory, *, as_of_cycle: int
) -> None:
    if executed_history.as_of_cycle < as_of_cycle:
        raise ValueError("executed history ends before the observation prefix")
    observed = history.causal_slice(as_of_cycle)
    executed = executed_history.causal_slice(as_of_cycle)
    if observed.executed_protocol_history != executed.executed_protocol_history:
        raise ValueError("observation action prefix differs from executed path")
    for cycle, code in observed.executed_action_by_cycle.items():
        actual = executed.executed_action_by_cycle.get(cycle)
        stage = (cycle - 1) // 100
        if actual is None and stage < len(executed.executed_protocol_history):
            actual = executed.executed_protocol_history[stage]
        if actual != code:
            raise ValueError("observation per-cycle action prefix differs from executed path")


def validate_real_observation_window(
    history: TwinObservationHistory, *, cell_id: int, trajectory_id: str,
    counterfactual: bool, start_cycle: int, end_cycle: int,
    proposed_action: str, executed_history: TwinObservationHistory,
) -> TwinObservationHistory:
    """Validate real observation identity/path and return the causal prefix through end_cycle."""
    _validate_cell_id(cell_id, owner="requested observation window")
    _validate_trajectory_id(trajectory_id, owner="requested observation window")
    if not isinstance(counterfactual, bool):
        raise ValueError("counterfactual must be a bool")
    if counterfactual:
        raise ValueError("real observation window cannot be used on a counterfactual path")
    for name, cycle in (("start_cycle", start_cycle), ("end_cycle", end_cycle)):
        if isinstance(cycle, bool) or not isinstance(cycle, int) or cycle < 0:
            raise ValueError(f"{name} must be a nonnegative integer")
    if end_cycle <= start_cycle:
        raise ValueError("observation window end_cycle must exceed start_cycle")
    if not isinstance(proposed_action, str) or len(proposed_action) != 1 or proposed_action not in "MDH":
        raise ValueError("proposed_action must be M, D, or H")
    if not isinstance(history, TwinObservationHistory) or not isinstance(executed_history, TwinObservationHistory):
        raise TypeError("history and executed_history must be TwinObservationHistory instances")
    _require_history_identity(history, cell_id=cell_id, trajectory_id=trajectory_id, owner="observation history")
    _require_history_identity(executed_history, cell_id=cell_id, trajectory_id=trajectory_id, owner="executed history")
    if history.as_of_cycle < end_cycle:
        raise ValueError("observation history ends before requested window")
    if executed_history.as_of_cycle < end_cycle:
        raise ValueError("executed history ends before requested window")

    causal = history.causal_slice(end_cycle)
    executed = executed_history.causal_slice(end_cycle)
    _validate_execution_prefix(causal, executed, as_of_cycle=end_cycle)
    action = executed.executed_action_in_window(start_cycle + 1, end_cycle)
    if action is None:
        raise ValueError("executed action is unknown or mixed within observation window")
    if action != proposed_action:
        raise ValueError(
            f"real observation action {action!r} differs from proposed action {proposed_action!r}"
        )
    if any(record.source is not ObservationSource.REAL for record in causal.qv_observations.values()):
        raise ValueError("real observation window contains a non-real Q-V record")
    for cycle in causal.retention_1c_ah:
        if causal.retention_1c_source.get(cycle) != ObservationSource.REAL.value:
            raise ValueError("real observation window contains unlabelled or non-real 1C retention")
    if end_cycle % 100 == 0:
        endpoint = causal.qv_observations.get(end_cycle)
        if endpoint is None or not endpoint.available or endpoint.source is not ObservationSource.REAL:
            raise ValueError(f"real RPT{end_cycle} endpoint Q-V observation is missing")
    return causal


def assimilate_observation(state: TwinBeliefState, observation_update: TwinObservationHistory,
                           *, mode: AssimilationMode | str = AssimilationMode.REAL_OBSERVATION_ASSIMILATION,
                           horizon: AssimilationHorizon | None = None,
                           executed_history: TwinObservationHistory | None = None,
                           validated_state_update: TwinBeliefState | None = None,
                           assimilation_11d_lithium_delta_mol: float | None = None,
                           assimilation_11d_capacity_delta_ah: float | None = None,
                           m1_e0_ah: float | None = None) -> TwinBeliefState:
    """Attach a validated real-observation prefix; optional ledger values are accounting only.

    Physical/effective-parameter changes are accepted only through an explicit
    ``validated_state_update`` produced by the mapping/parameter-update layer.
    """
    mode = AssimilationMode(mode)
    state._validate_native_reference()
    if mode is not AssimilationMode.REAL_OBSERVATION_ASSIMILATION:
        raise ValueError("assimilate_observation requires real_observation_assimilation mode")
    if state.counterfactual:
        raise ValueError("real observations cannot be assimilated into a counterfactual belief state")
    if horizon is None:
        horizon = AssimilationHorizon(0, observation_update.as_of_cycle)
    if executed_history is None:
        raise ValueError("real observation assimilation requires an explicit executed_history")
    if horizon.max_observed_cycle > min(
        observation_update.as_of_cycle, executed_history.as_of_cycle, state.current_cycle
    ):
        raise ValueError("assimilation horizon includes future observations")
    causal = observation_update.causal_slice(horizon.max_observed_cycle)
    if any(r.source is not ObservationSource.REAL or not r.available for r in causal.qv_observations.values()):
        raise ValueError("simulated or unavailable observations cannot be used for real observation assimilation")
    for cycle in causal.retention_1c_ah:
        if causal.retention_1c_source.get(cycle) != ObservationSource.REAL.value:
            raise ValueError("simulated or unlabelled 1C retention cannot be used for real observation assimilation")
    if state.cell_id is None or state.trajectory_id is None:
        raise ValueError("real observation assimilation requires belief cell_id and trajectory_id")
    _require_history_identity(
        causal, cell_id=state.cell_id, trajectory_id=state.trajectory_id, owner="observation update"
    )
    _require_history_identity(
        executed_history, cell_id=state.cell_id, trajectory_id=state.trajectory_id, owner="executed history"
    )
    _validate_execution_prefix(causal, executed_history, as_of_cycle=horizon.max_observed_cycle)
    if state.observation_history is not None:
        if horizon.max_observed_cycle < state.observation_history.as_of_cycle:
            raise ValueError("assimilation cannot replace a more recent observation history")
        _require_history_identity(
            state.observation_history, cell_id=state.cell_id,
            trajectory_id=state.trajectory_id, owner="belief observation history",
        )
        prior_cut = min(state.observation_history.as_of_cycle, horizon.max_observed_cycle)
        _validate_execution_prefix(state.observation_history, executed_history, as_of_cycle=prior_cut)

    target = state
    if validated_state_update is not None:
        if not isinstance(validated_state_update, TwinBeliefState):
            raise TypeError("validated_state_update must be a TwinBeliefState")
        if validated_state_update.counterfactual:
            raise ValueError("validated state update cannot be counterfactual for real observation assimilation")
        if (
            validated_state_update.cell_id != state.cell_id
            or validated_state_update.trajectory_id != state.trajectory_id
        ):
            raise ValueError("validated state update identity differs from the current belief")
        if validated_state_update.current_cycle != state.current_cycle:
            raise ValueError("validated state update cycle differs from the current belief")
        if validated_state_update.model_time_s != state.model_time_s:
            raise ValueError("validated state update model time differs from the current belief")
        target = validated_state_update
    ledger_overrides = {
        "assimilation_11d_lithium_delta_mol": assimilation_11d_lithium_delta_mol,
        "assimilation_11d_capacity_delta_ah": assimilation_11d_capacity_delta_ah,
        "m1_e0_ah": m1_e0_ah,
    }
    ledger = replace(state.ledger, **{key: float(value) for key, value in ledger_overrides.items() if value is not None})
    return replace(target, observation_history=causal, ledger=ledger,
                   parameter_truth_available=False, verdict_emitted=False)


def build_transition_context(state: TwinBeliefState, action_plan: TwinActionPlan,
                             *, assimilation_mode: AssimilationMode | str = AssimilationMode.AUTONOMOUS_OPEN_LOOP,
                             horizon: AssimilationHorizon | None = None) -> TwinTransitionResult:
    mode = AssimilationMode(assimilation_mode)
    state._validate_native_reference()
    history = state.observation_history
    if mode is AssimilationMode.REAL_OBSERVATION_ASSIMILATION and state.counterfactual:
        raise ValueError("a counterfactual belief cannot use real assimilation")
    if history is None and state.simulated_history is None:
        raise ValueError("belief state has no observation history")
    causal_cut = min(state.current_cycle, history.as_of_cycle) if history is not None else 0
    h = horizon or AssimilationHorizon(0, causal_cut)
    if h.max_observed_cycle > causal_cut:
        raise ValueError("transition horizon includes future observations")
    causal = history.causal_slice(h.max_observed_cycle) if history is not None else None
    action = action_plan.proposed_protocol_code or (action_plan.proposed_action_sequence[0] if action_plan.proposed_action_sequence else None)
    if action is None:
        raise ValueError("transition requires an explicit proposed action")
    executed = state.simulated_history or causal
    context = MappingProxyType({"current_cycle": state.current_cycle,
        "executed_protocol_history": executed.executed_protocol_history,
        "proposed_protocol_code": action,
        "observation_history": causal})
    return TwinTransitionResult(state, action_plan, mode, h, context)


def load_joule_observation_history(*, cell_id: int, as_of_cycle: int, data_dir=None,
                                   include_qv_cycles=None, include_retention_through=None) -> TwinObservationHistory:
    """Load only real Joule observations at or before the requested causal cut."""
    if isinstance(cell_id, bool) or not isinstance(cell_id, int) or cell_id <= 0:
        raise ValueError("cell_id must be a positive integer")
    if isinstance(as_of_cycle, bool) or not isinstance(as_of_cycle, int) or as_of_cycle < 0:
        raise ValueError("as_of_cycle must be a nonnegative integer")
    root = Path(__file__).resolve().parents[2]
    data_root = Path(data_dir or os.environ.get("BETABATTERY_DATA_DIR", root / "data")).expanduser().resolve()
    obs = data_root / "LG_MJ1" / "observations"
    rpt_cycles = tuple(include_qv_cycles) if include_qv_cycles is not None else tuple(range(100, as_of_cycle + 1, 100))
    qv_records = {}
    missing = set()
    for cycle in rpt_cycles:
        if cycle > as_of_cycle:
            raise ValueError("requested Q-V cycle exceeds as_of_cycle")
        folder = obs / f"cell_{cell_id}" / f"rpt_{cycle}"
        report_path, qv_path = folder / "report.json", folder / "observation_qv.npy"
        try:
            report = json.loads(report_path.read_text(encoding="utf-8"))
            if report.get("cell_id") != cell_id or report.get("nominal_checkpoint_cycles") != cycle or report.get("status") != "encoded_not_inferred":
                raise ValueError("invalid encoded Q-V observation metadata")
            qv = np.load(qv_path, allow_pickle=False)
            qv_records[cycle] = QVObsRecord(qv, report["endpoint_capacity_ah"], cycle,
                ObservationSource.REAL, cell_id=cell_id, trajectory_id=f"joule:{cell_id}")
        except FileNotFoundError:
            missing.add(cycle)
    through = as_of_cycle if include_retention_through is None else include_retention_through
    if through > as_of_cycle:
        raise ValueError("retention horizon exceeds as_of_cycle")
    # Reuse the registered CSV parser while returning only the permitted prefix.
    from identification_7d.cccv_interval_model import _csv_field
    retention_path = data_root / "LG_MJ1" / "raw" / "retention" / "Retention.csv"
    retention = {}
    protocols = ()
    actions_by_cycle = {}
    if through > 0:
        with retention_path.open("r", encoding="utf-8-sig", newline="") as f:
            first, second = f.readline(), f.readline()
            if not first or not second or _csv_field(first, cell_id) != str(cell_id):
                raise ValueError("Retention.csv headers do not match registered cell column")
            raw_protocols = _csv_field(second, cell_id)
            needed_stages = (through - 1) // 100 + 1
            if len(raw_protocols) < needed_stages or any(code not in "MDH" for code in raw_protocols[:needed_stages]):
                raise ValueError("Retention.csv executed protocol prefix is invalid")
            protocols = tuple(raw_protocols[:through // 100])
            for expected_cycle in range(1, through + 1):
                line = f.readline()
                if not line:
                    raise ValueError(f"Retention.csv ends before cycle {expected_cycle}")
                cycle = int(_csv_field(line, 0))
                if cycle != expected_cycle:
                    raise ValueError(f"Retention.csv cycle sequence breaks at {expected_cycle}: found {cycle}")
                value = float(_csv_field(line, cell_id))
                if not math.isfinite(value) or value <= 0:
                    raise ValueError(f"invalid retention at cycle {cycle}")
                retention[cycle] = value
                actions_by_cycle[cycle] = raw_protocols[(cycle - 1) // 100]
    return TwinObservationHistory(protocols, qv_records, retention,
        {cycle: ObservationSource.REAL.value for cycle in retention}, frozenset(missing), as_of_cycle,
        executed_action_by_cycle=actions_by_cycle, cell_id=cell_id,
        trajectory_id=f"joule:{cell_id}")
