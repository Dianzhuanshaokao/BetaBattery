"""Explicit action-conditioned counterfactual rollout over native CCCV state."""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import fields, replace
import math
from numbers import Real
from pathlib import Path
from types import MappingProxyType
from typing import Any
from uuid import uuid4

from cccv_simulation.twin_observation import (
    AssimilationMode, TwinActionPlan, TwinBeliefState, TwinObservationHistory,
    TwinTransitionResult,
)


_ACTIONS = ("M", "D", "H")


def _actions(value: str | Sequence[str] | TwinActionPlan) -> tuple[str, ...]:
    if isinstance(value, TwinActionPlan):
        if value.proposed_action_sequence:
            if (value.proposed_protocol_code is not None
                    and value.proposed_action_sequence[0] != value.proposed_protocol_code):
                raise ValueError("proposed protocol conflicts with the first proposed action")
            value = value.proposed_action_sequence
        else:
            value = (value.proposed_protocol_code,) if value.proposed_protocol_code else ()
    result = (value,) if isinstance(value, str) else tuple(value)
    if not result or any(code not in _ACTIONS for code in result):
        raise ValueError("counterfactual actions must be a nonempty M/D/H sequence")
    return result


def _field_names(value: Any) -> set[str]:
    try:
        return {item.name for item in fields(value)}
    except TypeError:
        return set()


def _replace_supported(value: Any, updates: Mapping[str, Any]) -> Any:
    supported = _field_names(value)
    return replace(value, **{name: item for name, item in updates.items() if name in supported})


def _construct_supported(cls: type, values: Mapping[str, Any]) -> Any:
    supported = {item.name for item in fields(cls)}
    return cls(**{name: item for name, item in values.items() if name in supported})


def _native_engine_and_belief(value: Any) -> tuple[TwinBeliefState | None, Any]:
    belief = value if isinstance(value, TwinBeliefState) else None
    engine = belief.physical_state_ref if belief is not None else value
    if engine is None or not callable(getattr(engine, "fork_counterfactual", None)):
        raise ValueError("native transition requires a physical_state_ref with CCCV fork support")
    if belief is None:
        return None, engine
    cycle = int(engine.last_accepted_cycle)
    model_time_s = float(engine.model_time_s)
    if belief.current_cycle != cycle:
        raise ValueError("belief current_cycle does not match the referenced native engine")
    belief_time = getattr(belief, "model_time_s", None)
    if belief_time is not None and not math.isclose(
        float(belief_time), model_time_s, rel_tol=1e-12, abs_tol=1e-9
    ):
        raise ValueError("belief model_time_s does not match the referenced native engine")
    cell_id = getattr(belief, "cell_id", None)
    if cell_id is not None and cell_id != engine.cell_id:
        raise ValueError("belief cell_id does not match the referenced native engine")
    seven_d = tuple(getattr(belief, "seven_d_log10", ()))
    if seven_d and tuple(float(v) for v in seven_d) != tuple(engine.log10_7d_parameters):
        raise ValueError("belief 7D coordinates do not match the referenced native engine")
    for history_name in ("observation_history", "simulated_history"):
        history = getattr(belief, history_name, None)
        history_cell_id = getattr(history, "cell_id", None)
        if history_cell_id is not None and history_cell_id != engine.cell_id:
            raise ValueError(f"belief {history_name} belongs to another cell")
    return belief, engine


def _history_action_map(history: TwinObservationHistory | None, end_cycle: int) -> dict[int, str]:
    if history is None:
        return {}
    as_of = min(end_cycle, history.as_of_cycle)
    result: dict[int, str] = {}
    for stage_index, code in enumerate(history.executed_protocol_history):
        first = stage_index * 100 + 1
        last = min((stage_index + 1) * 100, as_of)
        for cycle in range(first, last + 1):
            result[cycle] = code
    result.update({int(cycle): code for cycle, code in history.executed_action_by_cycle.items()
                   if int(cycle) <= as_of})
    return result


def _engine_action_map(engine: Any, end_cycle: int) -> dict[int, str]:
    result: dict[int, str] = {}
    protocol_history = getattr(engine, "protocol_history", "")
    start_cycle = int(getattr(engine, "_starting_rpt_cycle", 0) or 0)
    nominal_end = min(end_cycle, start_cycle, len(protocol_history) * 100)
    for cycle in range(1, nominal_end + 1):
        result[cycle] = protocol_history[(cycle - 1) // 100]
    counterfactual_actions = tuple(getattr(engine, "_counterfactual_action_history", ()))
    first_counterfactual_cycle = end_cycle - len(counterfactual_actions) + 1
    if first_counterfactual_cycle > 0:
        result.update({first_counterfactual_cycle + offset: code
                       for offset, code in enumerate(counterfactual_actions)})
    return result


def _make_simulated_history(
    base_belief: TwinBeliefState | None,
    engine: Any,
    *,
    branch_id: str,
    cycle_records: Sequence[Mapping[str, Any]],
) -> TwinObservationHistory:
    end_cycle = int(engine.last_accepted_cycle)
    actions: dict[int, str] = {}
    template = None
    if base_belief is not None:
        observed_history = getattr(base_belief, "observation_history", None)
        previous_simulated = getattr(base_belief, "simulated_history", None)
        actions.update(_history_action_map(observed_history, end_cycle))
        actions.update(_history_action_map(previous_simulated, end_cycle))
        template = previous_simulated or observed_history
    actions.update(_engine_action_map(engine, end_cycle))
    for record in cycle_records:
        if record.get("accepted_for_continuation") is True:
            cycle = int(record["cycle_number"])
            if cycle <= end_cycle and record.get("protocol_code") in _ACTIONS:
                actions[cycle] = str(record["protocol_code"])
    values = {
        "executed_protocol_history": (),
        "qv_observations": {},
        "retention_1c_ah": {},
        "retention_1c_source": {},
        "missing_cycles": frozenset(),
        "as_of_cycle": end_cycle,
        "executed_action_by_cycle": actions,
        "cell_id": int(engine.cell_id),
        "trajectory_id": branch_id,
    }
    history_cls = type(template) if template is not None else TwinObservationHistory
    return _construct_supported(history_cls, values)


def _belief_for_native_branch(
    base_belief: TwinBeliefState | None,
    engine: Any,
    *,
    checkpoint_ref: Any | None,
    simulated_history: TwinObservationHistory,
    branch_id: str,
) -> TwinBeliefState:
    updates = {
        "physical_state_ref": engine,
        "checkpoint_ref": checkpoint_ref,
        "current_cycle": int(engine.last_accepted_cycle),
        "model_time_s": float(engine.model_time_s),
        "seven_d_log10": tuple(engine.log10_7d_parameters),
        "simulated_history": simulated_history,
        "cell_id": int(engine.cell_id),
        "trajectory_id": branch_id,
        "counterfactual": True,
        "parameter_truth_available": False,
        "verdict_emitted": False,
        # A new action path has no inherited statistical support or calibrated uncertainty.
        "parameter_support": MappingProxyType({}),
        "prediction_uncertainty_ah": None,
    }
    if base_belief is not None:
        return _replace_supported(base_belief, updates)
    values = {
        **updates,
        "observation_history": None,
    }
    return _construct_supported(TwinBeliefState, values)


def _new_branch_id() -> str:
    return f"cf-{uuid4().hex}"


def _measure_capacity(engine: Any, probe: Callable[[Any], float] | None) -> float | None:
    if probe is None:
        return None
    value = probe(engine)
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError("capacity_probe must return a finite positive capacity in Ah")
    result = float(value)
    if not math.isfinite(result) or result <= 0:
        raise ValueError("capacity_probe must return a finite positive capacity in Ah")
    return result


def _parameter_conditioning_record(engine: Any, *, caller_supplied: bool) -> dict[str, Any]:
    return {
        "status": "caller_supplied_unverified" if caller_supplied else "frozen_native",
        "basis": "native engine 7D coordinates",
        "seven_d_log10": list(engine.log10_7d_parameters),
        "capacity_proxy_to_7d_mapping": "not_established",
        "parameter_truth_available": False,
    }


def branch_counterfactual_actions(
    base_engine: Any,
    actions: Mapping[str, str | Sequence[str] | TwinActionPlan] | Sequence[str], *,
    cycles_per_action: int = 100,
    parameter_conditioner: Callable[[Any, str, int], Any] | None = None,
    capacity_probe: Callable[[Any], float] | None = None,
    allow_beyond_rpt500: bool = False,
) -> dict[str, dict[str, Any]]:
    """Fork independent action paths; parameter updates require an explicit caller mapping.

    With no parameter conditioner, each branch retains the native engine's frozen
    7D coordinates. A supplied conditioner is caller-owned and is not interpreted
    as scientifically validated or inferred from a capacity proxy.
    """
    base_belief, source_engine = _native_engine_and_belief(base_engine)
    if isinstance(cycles_per_action, bool) or not isinstance(cycles_per_action, int) or cycles_per_action < 1:
        raise ValueError("cycles_per_action must be a positive integer")
    if parameter_conditioner is not None and not callable(parameter_conditioner):
        raise TypeError("parameter_conditioner must be callable or None")
    if capacity_probe is not None and not callable(capacity_probe):
        raise TypeError("capacity_probe must be callable or None")
    paths = actions if isinstance(actions, Mapping) else {code: code for code in actions}
    if not paths:
        raise ValueError("at least one counterfactual branch is required")
    results = {}
    for name, plan in paths.items():
        sequence = _actions(plan)
        branch = source_engine.fork_counterfactual(action_sequence=sequence)
        branch_id = _new_branch_id()
        capacity_start = _measure_capacity(branch, capacity_probe)
        interval_records = []
        all_cycle_records = []
        for index, code in enumerate(sequence):
            if parameter_conditioner is not None:
                parameter_conditioner(branch, code, index)
            interval = branch.run_counterfactual_interval(
                cycles=cycles_per_action, protocol_code=code,
                allow_beyond_rpt500=allow_beyond_rpt500,
            )
            interval_records.append(interval)
            all_cycle_records.extend(interval.get("cycle_records", ()))
            if interval["status"] != "completed":
                break
        capacity_end = _measure_capacity(branch, capacity_probe)
        simulated_history = _make_simulated_history(
            base_belief, branch, branch_id=branch_id, cycle_records=all_cycle_records,
        )
        belief_state = _belief_for_native_branch(
            base_belief, branch, checkpoint_ref=None,
            simulated_history=simulated_history, branch_id=branch_id,
        )
        results[str(name)] = {
            "status": "completed" if len(interval_records) == len(sequence)
                and all(r["status"] == "completed" for r in interval_records) else "cycle_failed",
            "action_sequence": list(sequence), "intervals": interval_records,
            "engine": branch, "belief_state": belief_state,
            "trajectory_id": branch_id,
            "charging_duration_s": [
                [sum(float(step.get("end_time_s", 0)) - float(step.get("start_time_s", 0))
                     for step in (cycle.get("forward", {}).get("step_results") or [])[:4])
                 for cycle in interval.get("cycle_records", [])]
                for interval in interval_records
            ],
            "capacity_start_ah": capacity_start, "capacity_end_ah": capacity_end,
            "capacity_delta_ah": None if capacity_start is None or capacity_end is None
                else capacity_end - capacity_start,
            "capacity_measurement_status": "measured" if capacity_probe else "not_requested",
            "simulated_observation_history": simulated_history,
            "physical_parameter_conditioning": _parameter_conditioning_record(
                branch, caller_supplied=parameter_conditioner is not None,
            ),
            "internal_state_diagnostics": _internal_diagnostics(branch, interval_records),
            "applicability_domain": {"beyond_registered_rpt500": branch.last_accepted_cycle > 500,
                                      "registered_prior_status": "not_evaluated"},
            "simulated_model_prediction_only": True,
            "real_cell_policy_ranking_verified": False,
            "parameter_truth_available": False, "verdict_emitted": False,
        }
    return results


def _internal_diagnostics(engine: Any, intervals: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    cycles = [record for interval in intervals for record in interval.get("cycle_records", [])]

    def max_abs(key: str) -> float | None:
        values = [abs(float(record[key])) for record in cycles if record.get(key) is not None]
        return max(values) if values else None

    return {
        "model_time_s": engine.model_time_s,
        "mechanical_lam_increment_mol": engine.mechanical_lam_increment_mol,
        "sei_reference_thickness_m": engine.sei_reference_thickness_m,
        "wetted_fraction": getattr(engine.boundary, "accessible_fraction", None),
        "electrolyte_lithium_mol": getattr(getattr(engine.boundary, "local", None),
                                             "jelly_roll_lithium_mol", None),
        "max_abs_lithium_conservation_residual_mol": max_abs("whole_cell_lithium_balance_residual_mol"),
        "max_abs_pore_volume_conservation_residual_m3": max(
            (abs(float(value)) for record in cycles
             for value in [
                 record.get("max_abs_pore_volume_residual_m3"),
                 ((record.get("boundary_update") or {}).get("diagnostics") or {}).get(
                     "physical_pore_volume_conservation_residual_m3"
                 ) if isinstance(record.get("boundary_update"), Mapping) else None,
             ] if value is not None),
            default=None,
        ),
    }


def run_multi_interval_counterfactual_rollout(
    engine: Any, *, interval_actions: Sequence[str], cycles_per_interval: int = 100,
    max_intervals: int | None = None, min_capacity_ah: float | None = None,
    allow_beyond_rpt500: bool = False, checkpoint_dir: str | None = None,
    checkpoint_candidate: Any | None = None,
    checkpoint_engine_kwargs: Mapping[str, Any] | None = None,
    capacity_probe: Callable[[Any], float] | None = None,
    rpt_reference: Mapping[str, Any] | None = None,
    rpt_method_contract: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Roll explicit actions forward without loading any real future observations."""
    sequence = _actions(interval_actions)
    limit = len(sequence) if max_intervals is None else max_intervals
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
        raise ValueError("max_intervals must be a positive integer")
    if isinstance(cycles_per_interval, bool) or not isinstance(cycles_per_interval, int) or cycles_per_interval < 1:
        raise ValueError("cycles_per_interval must be a positive integer")
    if min_capacity_ah is not None:
        if isinstance(min_capacity_ah, bool) or not isinstance(min_capacity_ah, Real):
            raise ValueError("min_capacity_ah must be finite and positive")
        min_capacity_ah = float(min_capacity_ah)
        if not math.isfinite(min_capacity_ah) or min_capacity_ah <= 0:
            raise ValueError("min_capacity_ah must be finite and positive")
        if capacity_probe is None:
            raise ValueError("min_capacity_ah requires a capacity_probe")
    if capacity_probe is not None and not callable(capacity_probe):
        raise TypeError("capacity_probe must be callable or None")
    if checkpoint_dir is not None and rpt_reference is None:
        raise ValueError("native continuation checkpoints require a simulated RPT reference")
    base_belief, source_engine = _native_engine_and_belief(engine)
    sequence = sequence[:limit]
    if not allow_beyond_rpt500 and source_engine.last_accepted_cycle + len(sequence) * cycles_per_interval > 500:
        raise ValueError("rollout exceeds registered RPT500 domain; set allow_beyond_rpt500=True and max_intervals")
    if allow_beyond_rpt500 and max_intervals is None:
        raise ValueError("beyond-RPT500 rollout requires an explicit max_intervals stopping condition")
    branch = source_engine.fork_counterfactual(action_sequence=sequence)
    branch_id = _new_branch_id()
    intervals = []
    capacity_start = _measure_capacity(branch, capacity_probe)
    checkpoints = []
    checkpoint_cycle = None
    checkpoint_time_s = None
    status = "completed"
    stop_reason = None
    if min_capacity_ah is not None and capacity_start <= min_capacity_ah:
        status = "stopped_by_min_capacity"
        stop_reason = "starting_capacity_at_or_below_minimum"
    all_cycle_records = []
    for code in (() if status != "completed" else sequence):
        record = branch.run_counterfactual_interval(
            cycles=cycles_per_interval, protocol_code=code,
            allow_beyond_rpt500=allow_beyond_rpt500,
        )
        intervals.append(record)
        cycle_records = record.get("cycle_records", [])
        all_cycle_records.extend(cycle_records)
        if record["status"] != "completed":
            status = "cycle_failed"
            break
        end_cycle = branch.last_accepted_cycle
        checkpoint_cycle = None
        checkpoint_time_s = None
        if rpt_reference is not None:
            # Reference is a static simulation protocol contract; no future Q-V/retention is read.
            reference = dict(rpt_reference)
            reference["cell_id"] = branch.cell_id
            rpt, path = branch.run_simulated_rpt(
                rpt_cycle=end_cycle, reference=reference, method_contract=rpt_method_contract,
                full_two_mode=True,
                checkpoint_dir=(str(Path(checkpoint_dir) / f"rpt_{end_cycle}") if checkpoint_dir else None),
                allow_beyond_rpt500=allow_beyond_rpt500,
            )
            record["simulated_rpt"] = rpt
            if rpt.get("status") == "completed":
                if path:
                    checkpoints.append(path)
                    checkpoint_cycle, checkpoint_time_s = end_cycle, float(branch.model_time_s)
            else:
                status = "simulated_rpt_failed"
                break
        if min_capacity_ah is not None:
            measured = _measure_capacity(branch, capacity_probe)
            record["capacity_end_ah"] = measured
            if measured <= min_capacity_ah:
                record["stopped_by_min_capacity"] = True
                status = "stopped_by_min_capacity"
                stop_reason = "interval_capacity_at_or_below_minimum"
                break
    capacity_end = capacity_start if not intervals else _measure_capacity(branch, capacity_probe)
    checkpoint_ref = None
    if (checkpoints and checkpoint_cycle == branch.last_accepted_cycle
            and checkpoint_time_s is not None
            and math.isclose(float(branch.model_time_s), checkpoint_time_s, rel_tol=1e-12, abs_tol=1e-9)):
        checkpoint_ref = checkpoints[-1]
    simulated_history = _make_simulated_history(
        base_belief, branch, branch_id=branch_id, cycle_records=all_cycle_records,
    )
    belief_state = _belief_for_native_branch(
        base_belief, branch, checkpoint_ref=checkpoint_ref,
        simulated_history=simulated_history, branch_id=branch_id,
    )
    return {
        "status": status,
        "stop_reason": stop_reason,
        "start_cycle": source_engine.last_accepted_cycle, "end_cycle": branch.last_accepted_cycle,
        "intervals": intervals, "action_history": list(branch._counterfactual_action_history),
        "charging_duration_s": [[
            sum(float(step.get("end_time_s", 0)) - float(step.get("start_time_s", 0))
                for step in (cycle.get("forward", {}).get("step_results") or [])[:4])
            for cycle in interval.get("cycle_records", [])] for interval in intervals],
        "capacity_start_ah": capacity_start, "capacity_end_ah": capacity_end,
        "capacity_delta_ah": None if capacity_start is None or capacity_end is None
            else capacity_end - capacity_start,
        "capacity_measurement_status": "measured" if capacity_probe else "not_requested",
        "internal_state_diagnostics": _internal_diagnostics(branch, intervals),
        "applicability_domain": {"beyond_registered_rpt500": branch.last_accepted_cycle > 500,
                                  "registered_prior_status": "not_evaluated"},
        "checkpoints": checkpoints,
        "assimilation_mode": AssimilationMode.SIMULATED_ROLLOUT.value,
        "belief_state": belief_state,
        "trajectory_id": branch_id,
        "simulated_observation_history": simulated_history,
        "physical_parameter_conditioning": _parameter_conditioning_record(
            branch, caller_supplied=False,
        ),
        "simulated_model_prediction_only": True,
        "real_cell_policy_ranking_verified": False,
        "parameter_truth_available": False, "verdict_emitted": False,
        "engine": branch,
    }


def execute_native_transition(
    transition: TwinTransitionResult, *, cycles_per_interval: int = 100,
    max_intervals: int | None = None, min_capacity_ah: float | None = None,
    capacity_probe: Callable[[Any], float] | None = None,
    allow_beyond_rpt500: bool = False, checkpoint_dir: str | None = None,
    rpt_reference: Mapping[str, Any] | None = None,
    rpt_method_contract: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Execute a causal transition on a native state; proxy summaries cannot advance DFN state."""
    if not isinstance(transition, TwinTransitionResult):
        raise TypeError("execute_native_transition requires a TwinTransitionResult")
    state = transition.state
    _, engine = _native_engine_and_belief(state)
    context = transition.transition_context
    if context.get("current_cycle") != state.current_cycle:
        raise ValueError("transition context current_cycle does not match its belief state")
    causal_history = context.get("observation_history")
    if not isinstance(causal_history, TwinObservationHistory):
        raise ValueError("native transition requires the causal observation history from its context")
    actions = _actions(transition.action_plan)
    # Carry only the causal cut used to build this transition; future records stay inaccessible.
    causal_state = _replace_supported(state, {"observation_history": causal_history})
    result = run_multi_interval_counterfactual_rollout(
        causal_state, interval_actions=actions, cycles_per_interval=cycles_per_interval,
        max_intervals=max_intervals, min_capacity_ah=min_capacity_ah,
        capacity_probe=capacity_probe, allow_beyond_rpt500=allow_beyond_rpt500,
        checkpoint_dir=checkpoint_dir, rpt_reference=rpt_reference,
        rpt_method_contract=rpt_method_contract,
    )
    result["transition_mode"] = transition.assimilation_mode.value
    result["transition_context"] = context
    result["native_state_advanced"] = result["belief_state"].physical_state_ref is result["engine"]
    result["physical_parameter_conditioning"] = _parameter_conditioning_record(
        result["engine"], caller_supplied=False,
    )
    return result
