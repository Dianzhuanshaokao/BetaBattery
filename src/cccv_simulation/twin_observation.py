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

    def __post_init__(self):
        source = ObservationSource(self.source)
        object.__setattr__(self, "source", source)
        if isinstance(self.rpt_cycle, bool) or not isinstance(self.rpt_cycle, int) or self.rpt_cycle < 0:
            raise ValueError("rpt_cycle must be a nonnegative integer")
        if self.available:
            if self.qv is None or self.endpoint_capacity_ah is None:
                raise ValueError("available Q-V observation requires curve and endpoint capacity")
            a = np.array(self.qv, dtype=np.float64, copy=True)
            if a.shape != (100, 2):
                raise ValueError("Q-V observation must have shape (100, 2)")
            a.setflags(write=False)
            object.__setattr__(self, "qv", a)
            cap = float(self.endpoint_capacity_ah)
            if not math.isfinite(cap) or cap <= 0:
                raise ValueError("endpoint capacity must be finite and positive")
            object.__setattr__(self, "endpoint_capacity_ah", cap)
        elif self.qv is not None or self.endpoint_capacity_ah is not None:
            raise ValueError("unavailable Q-V record cannot carry fabricated values")
        if self.missing_mask is not None:
            mask = np.array(self.missing_mask, dtype=bool, copy=True)
            mask.setflags(write=False)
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

    def __post_init__(self):
        if isinstance(self.as_of_cycle, bool) or not isinstance(self.as_of_cycle, int) or self.as_of_cycle < 0:
            raise ValueError("as_of_cycle must be a nonnegative integer")
        protocols = tuple(self.executed_protocol_history)
        if any(code not in "MDH" or len(code) != 1 for code in protocols):
            raise ValueError("executed protocol history must contain M/D/H codes")
        object.__setattr__(self, "executed_protocol_history", protocols)
        qv = dict(self.qv_observations)
        retention = {int(k): float(v) for k, v in self.retention_1c_ah.items()}
        sources = {int(k): str(v) for k, v in self.retention_1c_source.items()}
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
            if record.rpt_cycle != c:
                raise ValueError("Q-V mapping key must equal record rpt_cycle")
            if record.source is ObservationSource.SIMULATED and sources.get(c) == ObservationSource.REAL.value:
                raise ValueError("simulated observation cannot be labelled as real")
        if any(not math.isfinite(v) or v <= 0 for v in retention.values()):
            raise ValueError("retention capacities must be finite and positive")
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
            executed_action_by_cycle=actions)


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
    physical_evolution_lithium_delta_mol: float = 0.0
    assimilation_11d_lithium_delta_mol: float = 0.0
    assimilation_11d_capacity_delta_ah: float = 0.0
    m1_e0_ah: float | None = None


@dataclass(frozen=True)
class TwinBeliefState:
    physical_state_ref: object | None
    checkpoint_ref: object | None
    current_cycle: int
    model_time_s: float
    seven_d_log10: tuple[float, ...] = ()
    d_sei_log10: float | None = None
    parameter_truth_available: bool = False
    verdict_emitted: bool = False
    observation_history: TwinObservationHistory | None = None
    ledger: InventoryAdjustmentLedger = field(default_factory=InventoryAdjustmentLedger)

    def __post_init__(self):
        if isinstance(self.current_cycle, bool) or not isinstance(self.current_cycle, int) or self.current_cycle < 0:
            raise ValueError("current_cycle must be a nonnegative integer")
        if not math.isfinite(float(self.model_time_s)) or self.model_time_s < 0:
            raise ValueError("model_time_s must be finite and nonnegative")
        if self.seven_d_log10 and any(not math.isfinite(float(v)) for v in self.seven_d_log10):
            raise ValueError("seven_d_log10 values must be finite")


@dataclass(frozen=True)
class TwinTransitionResult:
    state: TwinBeliefState
    action_plan: TwinActionPlan
    assimilation_mode: AssimilationMode
    horizon: AssimilationHorizon
    transition_context: Mapping[str, object] = field(default_factory=dict)


def assimilate_observation(state: TwinBeliefState, observation_update: TwinObservationHistory,
                           *, mode: AssimilationMode | str = AssimilationMode.REAL_OBSERVATION_ASSIMILATION,
                           horizon: AssimilationHorizon | None = None,
                           assimilation_11d_lithium_delta_mol: float = 0.0,
                           assimilation_11d_capacity_delta_ah: float = 0.0,
                           m1_e0_ah: float | None = None) -> TwinBeliefState:
    mode = AssimilationMode(mode)
    if mode is not AssimilationMode.REAL_OBSERVATION_ASSIMILATION:
        raise ValueError("assimilate_observation requires real_observation_assimilation mode")
    if horizon is None:
        horizon = AssimilationHorizon(0, observation_update.as_of_cycle)
    if horizon.max_observed_cycle > min(observation_update.as_of_cycle, state.current_cycle):
        raise ValueError("assimilation horizon includes future observations")
    causal = observation_update.causal_slice(horizon.max_observed_cycle)
    if any(r.source is not ObservationSource.REAL for r in causal.qv_observations.values()):
        raise ValueError("simulated observations cannot be used for real observation assimilation")
    for cycle in causal.retention_1c_ah:
        if causal.retention_1c_source.get(cycle) != ObservationSource.REAL.value:
            raise ValueError("simulated or unlabelled 1C retention cannot be used for real observation assimilation")
    ledger = replace(state.ledger,
        assimilation_11d_lithium_delta_mol=float(assimilation_11d_lithium_delta_mol),
        assimilation_11d_capacity_delta_ah=float(assimilation_11d_capacity_delta_ah),
        m1_e0_ah=m1_e0_ah)
    return replace(state, observation_history=causal, ledger=ledger,
                   parameter_truth_available=False, verdict_emitted=False)


def build_transition_context(state: TwinBeliefState, action_plan: TwinActionPlan,
                             *, assimilation_mode: AssimilationMode | str = AssimilationMode.AUTONOMOUS_OPEN_LOOP,
                             horizon: AssimilationHorizon | None = None) -> TwinTransitionResult:
    history = state.observation_history
    if history is None:
        raise ValueError("belief state has no observation history")
    causal_cut = min(state.current_cycle, history.as_of_cycle)
    h = horizon or AssimilationHorizon(0, causal_cut)
    if h.max_observed_cycle > causal_cut:
        raise ValueError("transition horizon includes future observations")
    causal = history.causal_slice(h.max_observed_cycle)
    action = action_plan.proposed_protocol_code or (action_plan.proposed_action_sequence[0] if action_plan.proposed_action_sequence else None)
    if action is None:
        raise ValueError("transition requires an explicit proposed action")
    mode = AssimilationMode(assimilation_mode)
    context = MappingProxyType({"current_cycle": state.current_cycle,
        "executed_protocol_history": causal.executed_protocol_history,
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
            qv_records[cycle] = QVObsRecord(qv, report["endpoint_capacity_ah"], cycle, ObservationSource.REAL)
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
        executed_action_by_cycle=actions_by_cycle)
