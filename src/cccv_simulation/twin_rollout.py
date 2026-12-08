"""Explicit action-conditioned counterfactual rollout over native CCCV state."""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from cccv_simulation.twin_observation import (
    AssimilationMode, TwinActionPlan, TwinBeliefState, TwinObservationHistory,
)


_ACTIONS = ("M", "D", "H")


def _actions(value: str | Sequence[str]) -> tuple[str, ...]:
    if isinstance(value, TwinActionPlan):
        value = value.proposed_action_sequence or ((value.proposed_protocol_code,) if value.proposed_protocol_code else ())
    result = (value,) if isinstance(value, str) else tuple(value)
    if not result or any(code not in _ACTIONS for code in result):
        raise ValueError("counterfactual actions must be a nonempty M/D/H sequence")
    return result


def branch_counterfactual_actions(
    base_engine: Any, actions: Mapping[str, str | Sequence[str] | TwinActionPlan] | Sequence[str], *,
    cycles_per_action: int = 100,
    parameter_conditioner: Callable[[Any, str, int], Any] | None = None,
    allow_beyond_rpt500: bool = False,
) -> dict[str, dict[str, Any]]:
    """Fork independent action paths from the same unmodified native engine."""
    if isinstance(base_engine, TwinBeliefState):
        base_engine = base_engine.physical_state_ref
    paths = actions if isinstance(actions, Mapping) else {code: code for code in actions}
    if not paths:
        raise ValueError("at least one counterfactual branch is required")
    results = {}
    for name, plan in paths.items():
        sequence = _actions(plan)
        branch = base_engine.fork_counterfactual(action_sequence=sequence)
        interval_records = []
        for index, code in enumerate(sequence):
            if parameter_conditioner is not None:
                parameter_conditioner(branch, code, index)
            interval_records.append(branch.run_counterfactual_interval(
                cycles=cycles_per_action, protocol_code=code,
                allow_beyond_rpt500=allow_beyond_rpt500,
            ))
            if interval_records[-1]["status"] != "completed":
                break
        results[str(name)] = {
            "status": "completed" if len(interval_records) == len(sequence)
                and all(r["status"] == "completed" for r in interval_records) else "cycle_failed",
            "action_sequence": list(sequence), "intervals": interval_records,
            "engine": branch,
            "charging_duration_s": [
                [sum(float(step.get("end_time_s", 0)) - float(step.get("start_time_s", 0))
                     for step in (cycle.get("forward", {}).get("step_results") or [])[:4])
                 for cycle in interval.get("cycle_records", [])]
                for interval in interval_records
            ],
            "capacity_start_ah": None, "capacity_end_ah": None, "capacity_delta_ah": None,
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
    base_belief = engine if isinstance(engine, TwinBeliefState) else None
    if base_belief is not None:
        engine = base_belief.physical_state_ref
    if engine is None:
        raise ValueError("rollout requires a native engine in physical_state_ref")
    if limit > 1 and not allow_beyond_rpt500 and engine.last_accepted_cycle + limit * cycles_per_interval > 500:
        # The registered simulation domain ends at RPT500 unless explicitly widened.
        raise ValueError("rollout exceeds registered RPT500 domain; set allow_beyond_rpt500=True and max_intervals")
    if allow_beyond_rpt500 and max_intervals is None:
        raise ValueError("beyond-RPT500 rollout requires an explicit max_intervals stopping condition")
    branch = engine.fork_counterfactual(action_sequence=sequence)
    intervals = []
    capacity_start = capacity_probe(branch) if capacity_probe else None
    checkpoints = []
    for index, code in enumerate(sequence[:limit]):
        start_cycle = branch.last_accepted_cycle
        if start_cycle + cycles_per_interval > 500 and not allow_beyond_rpt500:
            raise ValueError("rollout exceeds registered RPT500 domain")
        record = branch.run_counterfactual_interval(
            cycles=cycles_per_interval, protocol_code=code,
            allow_beyond_rpt500=allow_beyond_rpt500,
        )
        intervals.append(record)
        if record["status"] != "completed":
            break
        end_cycle = branch.last_accepted_cycle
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
            if path:
                checkpoints.append(path)
            if rpt["status"] != "completed":
                break
        if checkpoint_dir and index < limit - 1 and rpt_reference is None:
            if checkpoint_candidate is None or checkpoint_engine_kwargs is None:
                raise ValueError("checkpoint export without simulated RPT requires restoration candidate and engine kwargs")
            raise ValueError("native continuation checkpoints are exported at simulated RPT boundaries")
        if min_capacity_ah is not None and capacity_probe is not None:
            measured = capacity_probe(branch)
            record["capacity_end_ah"] = measured
            if measured <= min_capacity_ah:
                record["stopped_by_min_capacity"] = True
                break
    capacity_end = capacity_probe(branch) if capacity_probe else None
    simulated_history = TwinObservationHistory(
        executed_protocol_history=tuple(
            (interval.get("cycle_records") or [{}])[0].get("protocol_code")
            for interval in intervals if interval.get("cycle_records")
        ),
        qv_observations={}, retention_1c_ah={}, retention_1c_source={},
        missing_cycles=frozenset(), as_of_cycle=branch.last_accepted_cycle,
    )
    belief_state = TwinBeliefState(
        physical_state_ref=branch, checkpoint_ref=(checkpoints[-1] if checkpoints else None),
        current_cycle=branch.last_accepted_cycle, model_time_s=branch.model_time_s,
        seven_d_log10=tuple(branch.log10_7d_parameters),
        observation_history=simulated_history, parameter_truth_available=False, verdict_emitted=False,
    )
    return {
        "status": "completed" if intervals and all(r.get("status") == "completed" for r in intervals) else "cycle_failed",
        "start_cycle": engine.last_accepted_cycle, "end_cycle": branch.last_accepted_cycle,
        "intervals": intervals, "action_history": list(branch._counterfactual_action_history),
        "charging_duration_s": [[
            sum(float(step.get("end_time_s", 0)) - float(step.get("start_time_s", 0))
                for step in (cycle.get("forward", {}).get("step_results") or [])[:4])
            for cycle in interval.get("cycle_records", [])] for interval in intervals],
        "capacity_start_ah": capacity_start, "capacity_end_ah": capacity_end,
        "capacity_delta_ah": None if capacity_start is None or capacity_end is None else capacity_end - capacity_start,
        "internal_state_diagnostics": _internal_diagnostics(branch, intervals),
        "applicability_domain": {"beyond_registered_rpt500": branch.last_accepted_cycle > 500,
                                  "registered_prior_status": "not_evaluated"},
        "checkpoints": checkpoints,
        "assimilation_mode": AssimilationMode.SIMULATED_ROLLOUT.value,
        "belief_state": belief_state,
        "simulated_observation_history": simulated_history,
        "simulated_model_prediction_only": True,
        "real_cell_policy_ranking_verified": False,
        "parameter_truth_available": False, "verdict_emitted": False,
        "engine": branch,
    }
