"""Explicit action-conditioned counterfactual rollout over native CCCV state."""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
import math
from numbers import Real
from pathlib import Path
from typing import Any
from uuid import uuid4

from cccv_simulation.twin_observation import (
    AssimilationMode, InventoryAdjustmentLedger, TwinActionPlan, TwinBeliefState, TwinObservationHistory,
    TwinTransitionResult, build_transition_context,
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
    if belief.model_time_s is None or not math.isclose(
        belief.model_time_s, model_time_s, rel_tol=0.0, abs_tol=1e-9
    ):
        raise ValueError("belief model_time_s does not match the referenced native engine")
    if belief.cell_id is not None and belief.cell_id != engine.cell_id:
        raise ValueError("belief cell_id does not match the referenced native engine")
    if belief.seven_d_log10 and tuple(belief.seven_d_log10) != tuple(engine.log10_7d_parameters):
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


def _make_simulated_history(
    base_belief: TwinBeliefState | None,
    source_engine: Any,
    engine: Any,
    *,
    branch_id: str,
) -> TwinObservationHistory:
    end_cycle = int(engine.last_accepted_cycle)
    simulated_actions = engine._counterfactual_action_history
    # The engine logs one action per accepted simulated cycle, including after reload.
    prefix_end = min(source_engine.last_accepted_cycle, end_cycle - len(simulated_actions))
    nominal_history = source_engine.protocol_history
    actions = {
        cycle: nominal_history[(cycle - 1) // 100]
        for cycle in range(1, min(prefix_end, 100 * len(nominal_history)) + 1)
    }
    if base_belief is not None:
        actions.update(_history_action_map(base_belief.observation_history, prefix_end))
        actions.update(_history_action_map(base_belief.simulated_history, source_engine.last_accepted_cycle))
    actions.update(enumerate(simulated_actions, start=end_cycle - len(simulated_actions) + 1))
    stages = []
    for stage in range(end_cycle // 100):
        first = stage * 100 + 1
        codes = {actions.get(cycle) for cycle in range(first, first + 100)}
        if len(codes) != 1 or None in codes:
            break
        stages.append(codes.pop())
    return TwinObservationHistory(
        tuple(stages), {}, {}, {}, frozenset(), end_cycle,
        executed_action_by_cycle=actions, cell_id=engine.cell_id, trajectory_id=branch_id,
    )


def _belief_for_native_branch(
    base_belief: TwinBeliefState | None,
    engine: Any,
    *,
    checkpoint_ref: Any | None,
    simulated_history: TwinObservationHistory,
    branch_id: str,
    intervals: Sequence[Mapping[str, Any]],
    parameter_conditioned: bool,
) -> TwinBeliefState:
    ledger = base_belief.ledger if base_belief is not None else InventoryAdjustmentLedger()
    # These residuals are accepted whole-cell inventory changes, including the RPT batches.
    residuals = []
    for interval in intervals:
        records = list(interval["cycle_records"])
        rpt = interval.get("simulated_rpt")
        if rpt and rpt["status"] == "completed":
            records.extend(rpt.get("rpt", {}).get("batches", ()))
        residuals.extend(
            float(record["whole_cell_lithium_balance_residual_mol"]) for record in records
            if record.get("accepted_for_continuation") is True
            and record.get("whole_cell_lithium_balance_residual_mol") is not None
        )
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
        "parameter_support": _parameter_conditioning_record(engine, caller_supplied=parameter_conditioned),
        "prediction_uncertainty_ah": None,
        "ledger": replace(ledger, whole_cell_lithium_closure_residual_mol=
                          ledger.whole_cell_lithium_closure_residual_mol + math.fsum(residuals)),
        "d_sei_log10": float(engine.log10_7d_parameters[0]),
    }
    if base_belief is not None:
        return replace(base_belief, **updates)
    return TwinBeliefState(**updates)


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
    paths = actions if isinstance(actions, Mapping) else {code: code for code in actions}
    if not paths:
        raise ValueError("at least one counterfactual branch is required")
    results = {}
    for name, plan in paths.items():
        sequence = _actions(plan)
        result = run_multi_interval_counterfactual_rollout(
            base_engine, interval_actions=sequence, cycles_per_interval=cycles_per_action,
            max_intervals=len(sequence), allow_beyond_rpt500=allow_beyond_rpt500,
            parameter_conditioner=parameter_conditioner, capacity_probe=capacity_probe,
        )
        results[str(name)] = {**result, "action_sequence": list(sequence)}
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
    parameter_conditioner: Callable[[Any, str, int], Any] | None = None,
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
    if parameter_conditioner is not None and not callable(parameter_conditioner):
        raise TypeError("parameter_conditioner must be callable or None")
    if checkpoint_dir is not None and rpt_reference is None:
        raise ValueError("native continuation checkpoints require a simulated RPT reference")
    base_belief, source_engine = _native_engine_and_belief(engine)
    if any(not isinstance(action, str) for action in getattr(source_engine, "_counterfactual_action_history", ())):
        raise ValueError("M/D/H observation rollout cannot represent continuous ancestry; use the native action interval")
    if rpt_reference is not None and rpt_reference.get("cell_id", source_engine.cell_id) != source_engine.cell_id:
        raise ValueError("simulated RPT reference belongs to another cell")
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
    capacity_end = capacity_start
    for index, code in enumerate(() if status != "completed" else sequence):
        if parameter_conditioner is not None:
            parameter_conditioner(branch, code, index)
        record = branch.run_counterfactual_interval(
            cycles=cycles_per_interval, protocol_code=code,
            allow_beyond_rpt500=allow_beyond_rpt500,
        )
        intervals.append(record)
        capacity_end = None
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
            capacity_end = _measure_capacity(branch, capacity_probe)
            record["capacity_end_ah"] = capacity_end
            if capacity_end <= min_capacity_ah:
                record["stopped_by_min_capacity"] = True
                status = "stopped_by_min_capacity"
                stop_reason = "interval_capacity_at_or_below_minimum"
                break
    if capacity_end is None and capacity_probe is not None:
        capacity_end = _measure_capacity(branch, capacity_probe)
    checkpoint_ref = None
    if (checkpoints and checkpoint_cycle == branch.last_accepted_cycle
            and checkpoint_time_s is not None
            and math.isclose(float(branch.model_time_s), checkpoint_time_s, rel_tol=1e-12, abs_tol=1e-9)):
        checkpoint_ref = checkpoints[-1]
    simulated_history = _make_simulated_history(
        base_belief, source_engine, branch, branch_id=branch_id,
    )
    belief_state = _belief_for_native_branch(
        base_belief, branch, checkpoint_ref=checkpoint_ref,
        simulated_history=simulated_history, branch_id=branch_id,
        intervals=intervals, parameter_conditioned=parameter_conditioner is not None,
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
            branch, caller_supplied=parameter_conditioner is not None,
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
    _native_engine_and_belief(state)
    if transition.assimilation_mode is not AssimilationMode.SIMULATED_ROLLOUT:
        raise ValueError("native transition requires the simulated rollout mode")
    context = build_transition_context(
        state, transition.action_plan, assimilation_mode=transition.assimilation_mode,
        horizon=transition.horizon,
    ).transition_context
    causal_history = context.get("observation_history")
    actions = _actions(transition.action_plan)
    # Carry only the causal cut used to build this transition; future records stay inaccessible.
    causal_state = replace(state, observation_history=causal_history)
    result = run_multi_interval_counterfactual_rollout(
        causal_state, interval_actions=actions, cycles_per_interval=cycles_per_interval,
        max_intervals=max_intervals, min_capacity_ah=min_capacity_ah,
        capacity_probe=capacity_probe, allow_beyond_rpt500=allow_beyond_rpt500,
        checkpoint_dir=checkpoint_dir, rpt_reference=rpt_reference,
        rpt_method_contract=rpt_method_contract,
    )
    result["transition_mode"] = transition.assimilation_mode.value
    result["transition_context"] = context
    result["native_state_advanced"] = result["end_cycle"] > state.current_cycle
    return result
