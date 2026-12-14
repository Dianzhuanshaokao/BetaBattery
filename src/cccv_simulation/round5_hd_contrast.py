"""Round-five cell-8 H/D by RPT/sham interaction contrast.

The experiment starts from the shared R4 pre-RPT400 native state, advances
two counterfactual 20-cycle histories, and evaluates a full counterfactual
RPT against an equal-time, equal-end-negative-stoichiometry sham for each
history. It reads no sealed or held-out cohort data and keeps all outputs in
the dedicated Round 5 result directory.
"""

from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
import math
import os
from pathlib import Path
import time
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from cccv_simulation.round5_preregistration import QUALITY_FLAGS
from cccv_simulation.round5_cell8_controls import (
    _adopt_checkpoint_on_engine,
    _extract_solution_inventories,
    _make_engine_forward,
    _normalize_coupled_record,
    _require_outputs_absent,
    load_cell8_pre_rpt400_context,
    write_json_exclusive,
    write_text_exclusive,
)


CELL8_ID = 8
PRE_RPT400_CYCLE = 400
HISTORY_START_CYCLE = 401
HISTORY_CYCLE_COUNT = 20
TREATMENT_CYCLE = 420
POST_CYCLE_START = 421
POST_CYCLE_COUNT = 20
SHAM_TIME_ATOL_S = 1e-3
SHAM_NEG_STO_ATOL = 1e-5
SHAM_TRIM_C_RATE = 0.02
NOMINAL_CAPACITY_AH = 3.5
FARADAY_C_PER_MOL = 96485.33212331001
LITHIUM_RESIDUAL_LIMIT_MOL = 1e-12
PORE_RESIDUAL_LIMIT_M3 = 1e-15
DEV51_RPT400_THRESHOLD_MAH = 5.4605
TASK_CONTRACT_DIGEST = "fnv1a64-utf16:9098f77d0b5accba"
OUTPUT_RELATIVE_PATH = Path("CCCV/issue33_digital_twin/round5/round5_hd_contrast")
EXPECTED_DATA_ROOT = Path("/home/zxsun/BetaBattery/data")
EXPECTED_RESULTS_ROOT = Path("/home/zxsun/BetaBattery/results")
EXPECTED_ARM_LABELS = ("H_rpt", "H_sham", "D_rpt", "D_sham")


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _last_scalar(solution: Any, name: str) -> float:
    values = np.asarray(solution[name].entries, dtype=np.float64).reshape(-1)
    if not values.size or not np.isfinite(values).all():
        raise ValueError(f"nonfinite or empty solution variable: {name}")
    return float(values[-1])


def validate_cell8_dev_scope(
    *,
    cell_ids: Sequence[int] = (CELL8_ID,),
    sealed_test48_accessed: bool = False,
    heldout_cell_ids_accessed: Sequence[int] = (),
) -> None:
    """Fail closed if a caller attempts to broaden the cell-8 development scope."""
    normalized = tuple(int(cell_id) for cell_id in cell_ids)
    heldout = tuple(int(cell_id) for cell_id in heldout_cell_ids_accessed)
    if normalized != (CELL8_ID,):
        raise ValueError("Round 5 H/D contrast is restricted to cell_8")
    if sealed_test48_accessed is not False:
        raise ValueError("sealed test48 access is forbidden")
    if heldout:
        raise ValueError(f"held-out cells are forbidden: {heldout}")


def extract_cc_cv_discharge(step_results: Sequence[Mapping[str, Any]]) -> dict[str, float]:
    """Extract the registered discharge_CC/discharge_CV capacities and duration."""
    cc_rows = [row for row in step_results if "discharge_cc" in str(row.get("phase", "")).lower()]
    cv_rows = [row for row in step_results if "discharge_cv" in str(row.get("phase", "")).lower()]
    if len(cc_rows) != 1 or len(cv_rows) != 1:
        raise ValueError("expected exactly one discharge_CC and one discharge_CV step")
    q_values: dict[str, float] = {}
    for name, row in (("q_cc_ah", cc_rows[0]), ("q_cv_ah", cv_rows[0])):
        if row.get("event_completed") is not True:
            raise ValueError(f"{name} step did not complete its named event")
        value = row.get("discharge_capacity_change_ah")
        if isinstance(value, bool) or value is None or not math.isfinite(float(value)):
            raise ValueError(f"{name} must be a finite discharge capacity")
        numeric = float(value)
        if numeric < 0:
            raise ValueError(f"{name} must be nonnegative")
        q_values[name] = numeric
    q_values["q_total_ah"] = math.fsum((q_values["q_cc_ah"], q_values["q_cv_ah"]))
    durations = []
    for row in step_results:
        start = row.get("start_time_s")
        end = row.get("end_time_s")
        if start is None or end is None or not math.isfinite(float(start)) or not math.isfinite(float(end)):
            raise ValueError("all accepted step results must have finite start/end times")
        duration = float(end) - float(start)
        if duration < 0:
            raise ValueError("step duration cannot be negative")
        durations.append(duration)
    q_values["duration_s"] = math.fsum(durations)
    return q_values


def conservation_gate(
    lithium_residual_mol: float,
    pore_residual_m3: float,
) -> dict[str, Any]:
    """Apply the pre-frozen strict lithium and pore-volume conservation limits."""
    li = float(lithium_residual_mol)
    pore = float(pore_residual_m3)
    return {
        "lithium_balance_residual_mol": li,
        "pore_volume_residual_m3": pore,
        "passed": bool(
            math.isfinite(li)
            and math.isfinite(pore)
            and abs(li) < LITHIUM_RESIDUAL_LIMIT_MOL
            and abs(pore) < PORE_RESIDUAL_LIMIT_M3
        ),
    }


def sham_match_gate(time_residual_s: float, neg_sto_residual: float) -> dict[str, Any]:
    time_residual = float(time_residual_s)
    sto_residual = float(neg_sto_residual)
    return {
        "time_residual_s": time_residual,
        "neg_sto_residual": sto_residual,
        "time_matched": bool(math.isfinite(time_residual) and abs(time_residual) <= SHAM_TIME_ATOL_S),
        "neg_sto_matched": bool(math.isfinite(sto_residual) and abs(sto_residual) <= SHAM_NEG_STO_ATOL),
        "passed": bool(
            math.isfinite(time_residual)
            and math.isfinite(sto_residual)
            and abs(time_residual) <= SHAM_TIME_ATOL_S
            and abs(sto_residual) <= SHAM_NEG_STO_ATOL
        ),
    }


def calibrate_sham_trim(
    *,
    gross_trim_li_mol: float,
    evaluator: Callable[[int, float], Mapping[str, Any]],
    max_iterations: int = 3,
) -> dict[str, Any]:
    """Run uncompensated, stripping-compensated and optional secant trim trials."""
    gross = float(gross_trim_li_mol)
    if not math.isfinite(gross):
        raise ValueError("gross sham trim must be finite")
    if max_iterations != 3:
        raise ValueError("sham calibration uses the frozen maximum of three iterations")
    candidates: list[dict[str, Any]] = []
    trim_li_mol = gross
    for iteration in range(max_iterations):
        try:
            evaluated = dict(evaluator(iteration, trim_li_mol))
        except Exception as exc:  # retain a closed diagnostic rather than inventing a result
            candidates.append({
                "iteration": iteration,
                "candidate_trim_li_mol": trim_li_mol,
                "status": "failed",
                "failure": f"{type(exc).__name__}: {exc}",
            })
            break
        gate = sham_match_gate(evaluated["time_residual_s"], evaluated["neg_sto_residual"])
        item = {
            **evaluated,
            "iteration": iteration,
            "candidate_trim_li_mol": trim_li_mol,
            "status": "matched" if gate["passed"] else "unmatched",
            "match_gate": gate,
        }
        candidates.append(item)
        if gate["passed"]:
            return {"status": "completed", "iterations": candidates, "selected_iteration": iteration, "selected": item}
        if iteration == 0:
            rest_delta = float(evaluated["actual_rest_delta_plated_li_mol"])
            if not math.isfinite(rest_delta):
                break
            # Stripping is negative and raises active negative stoichiometry,
            # so the charge trim must be reduced by the observed amount.
            trim_li_mol = gross + rest_delta
        elif iteration == 1 and len(candidates) >= 2:
            first, second = candidates[0], candidates[1]
            x0 = float(first["candidate_trim_li_mol"])
            x1 = float(second["candidate_trim_li_mol"])
            y0 = float(first["neg_sto_residual"])
            y1 = float(second["neg_sto_residual"])
            denominator = y1 - y0
            if not all(math.isfinite(v) for v in (x0, x1, y0, y1, denominator)) or abs(denominator) <= 1e-15:
                break
            trim_li_mol = x1 - y1 * (x1 - x0) / denominator
            if not math.isfinite(trim_li_mol):
                break
    valid = [item for item in candidates if item.get("match_gate")]
    selected = min(
        valid,
        key=lambda item: (abs(float(item["neg_sto_residual"])), abs(float(item["time_residual_s"]))),
        default=None,
    )
    return {"status": "indeterminate", "iterations": candidates, "selected_iteration": None if selected is None else selected["iteration"], "selected": selected}


def _metric_q(cycle: Mapping[str, Any], key: str) -> float:
    value = float(cycle[key])
    if not math.isfinite(value):
        raise ValueError(f"nonfinite cycle capacity {key}")
    return value


def compute_arm_metrics(arm: Mapping[str, Any]) -> dict[str, Any]:
    """Compute the frozen per-arm J, Q1-Q10/Q1-Q20, and probe difference metrics."""
    pre = arm["pre_cycle"]
    post = list(arm["post_cycles"])
    probe = arm["probe"]
    if len(post) != POST_CYCLE_COUNT:
        raise ValueError("each arm must contain exactly 20 post-treatment D cycles")
    q_types = ("total", "cc", "cv")
    metrics: dict[str, Any] = {}
    for q_type in q_types:
        key = f"q_{q_type}_ah"
        pre_q = _metric_q(pre, key)
        post_q = [_metric_q(cycle, key) for cycle in post]
        metrics[f"J_{q_type}_mAh"] = 1000.0 * (post_q[0] - pre_q)
        metrics[f"Q1_minus_Q10_{q_type}_mAh"] = 1000.0 * (post_q[0] - post_q[9])
    metrics["Q1_minus_Q20_total_mAh"] = 1000.0 * (
        _metric_q(post[0], "q_total_ah") - _metric_q(post[-1], "q_total_ah")
    )
    metrics["post1_minus_0p1c_probe_mAh"] = 1000.0 * (
        _metric_q(post[0], "q_total_ah") - _metric_q(probe, "q_total_ah")
    )
    metrics["pre_cycle_total_ah"] = _metric_q(pre, "q_total_ah")
    metrics["post_D1_total_ah"] = _metric_q(post[0], "q_total_ah")
    metrics["probe_0p1c_total_ah"] = _metric_q(probe, "q_total_ah")
    return metrics


def evaluate_four_arm_contrast(
    arms: Mapping[str, Mapping[str, Any]],
    *,
    shams: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    """Compute the frozen 4-arm interaction and scoped indeterminate verdict."""
    if set(arms) != set(EXPECTED_ARM_LABELS):
        raise ValueError(f"four-arm result must contain exactly {EXPECTED_ARM_LABELS}")
    if set(shams) != {"H_sham", "D_sham"}:
        raise ValueError("sham diagnostics must contain H_sham and D_sham")
    arm_metrics = {label: compute_arm_metrics(arms[label]) for label in EXPECTED_ARM_LABELS}

    def dd(field: str) -> float:
        return (arm_metrics["H_rpt"][field] - arm_metrics["H_sham"][field]) - (
            arm_metrics["D_rpt"][field] - arm_metrics["D_sham"][field]
        )

    plated_by_arm: dict[str, float] = {}
    for label in EXPECTED_ARM_LABELS:
        before = float(arms[label]["pre_cycle"]["plated_li_mol_end"])
        after = float(arms[label]["treatment"]["end_plated_li_mol"])
        plated_by_arm[label] = (before - after) * FARADAY_C_PER_MOL / 3.6
    dd_plated_stripped = (plated_by_arm["H_rpt"] - plated_by_arm["H_sham"]) - (
        plated_by_arm["D_rpt"] - plated_by_arm["D_sham"]
    )

    conservation_rows = [
        gate
        for arm in arms.values()
        for gate in arm.get("conservation_gates", [])
    ]
    conservation_passed = bool(conservation_rows) and all(gate.get("passed") is True for gate in conservation_rows)
    probes_unchanged = all(arms[label]["probe"].get("state_identity_unchanged") is True for label in EXPECTED_ARM_LABELS)
    sham_gates = {
        label: sham_match_gate(value["time_residual_s"], value["neg_sto_residual"])
        for label, value in shams.items()
    }
    indeterminate_reasons = []
    for label, gate in sham_gates.items():
        if not gate["time_matched"]:
            indeterminate_reasons.append(f"{label}:time_residual_exceeds_1e-3_s")
        if not gate["neg_sto_matched"]:
            indeterminate_reasons.append(f"{label}:neg_sto_residual_exceeds_1e-5")
    if not conservation_passed:
        indeterminate_reasons.append("one_or_more_lithium_or_pore_conservation_gates_failed")
    if not probes_unchanged:
        indeterminate_reasons.append("one_or_more_isolated_0p1c_probes_mutated_state")

    dd_total = dd("J_total_mAh")
    dd_cc = dd("J_cc_mAh")
    dd_cv = dd("J_cv_mAh")
    dd_probe = (
        (arm_metrics["H_rpt"]["probe_0p1c_total_ah"] - arm_metrics["H_sham"]["probe_0p1c_total_ah"])
        - (arm_metrics["D_rpt"]["probe_0p1c_total_ah"] - arm_metrics["D_sham"]["probe_0p1c_total_ah"])
    ) * 1000.0
    indeterminate = bool(indeterminate_reasons)
    if indeterminate:
        native_model_explains = None
        dominant_component = "indeterminate"
        status = "indeterminate"
    else:
        native_model_explains = bool(dd_total >= DEV51_RPT400_THRESHOLD_MAH)
        dominant_component = (
            "none_falsified"
            if dd_total < DEV51_RPT400_THRESHOLD_MAH
            else "0p1c_inventory"
            if dd_probe >= 0.5 * dd_total
            else "1c_cc_cv"
        )
        status = "completed"
    return {
        "status": status,
        "indeterminate_reasons": indeterminate_reasons,
        "arms": arm_metrics,
        "interaction": {
            "dd_J_total_mAh": dd_total,
            "dd_J_cc_mAh": dd_cc,
            "dd_J_cv_mAh": dd_cv,
            "dd_0p1c_probe_mAh": dd_probe,
            "dd_plated_stripped_mAh": dd_plated_stripped,
            "plated_stripped_mAh_by_arm": plated_by_arm,
        },
        "sham_match_gates": sham_gates,
        "conservation_passed": conservation_passed,
        "isolated_probe_state_identity_unchanged": probes_unchanged,
        "threshold_mAh": DEV51_RPT400_THRESHOLD_MAH,
        "native_model_explains_hd_gap": native_model_explains,
        "dominant_component": dominant_component,
        "verdict_scope": "controlled_unified_D_post_treatment_rpt_interaction_only",
    }


def _counterfactual_provenance(
    *,
    cycle: int,
    protocol_code: str,
    event: str,
    action_history: Sequence[str],
    source: str,
    **metadata: Any,
) -> dict[str, Any]:
    result = {
        "cell_id": CELL8_ID,
        "completed_cycle": cycle,
        "completed_event": event,
        "protocol_code": protocol_code,
        "state_kind": "pybamm_solution",
        "is_counterfactual": True,
        "protocol_mode": "counterfactual_cccv",
        "upstream_protocol_mode": "counterfactual_cccv",
        "checkpoint_origin": "counterfactual_simulated",
        "nominal_history_matched": False,
        "counterfactual_action_history": list(action_history),
        "full_rpt_protocol_complete": False,
        "next_m_cycle": None,
        "source": source,
    }
    result.update(metadata)
    return result


def _adapt_pre_rpt400_provenance(provenance: Mapping[str, Any]) -> dict[str, Any]:
    result = dict(provenance)
    result.update(
        cell_id=CELL8_ID,
        completed_cycle=PRE_RPT400_CYCLE,
        completed_event="m_cycle_complete",
        protocol_code="D",
        state_kind="pybamm_solution",
        upstream_protocol_mode="counterfactual_cccv",
        protocol_mode="counterfactual_cccv",
        is_counterfactual=True,
        checkpoint_origin="counterfactual_simulated",
        nominal_history_matched=False,
        full_rpt_protocol_complete=False,
        next_m_cycle=None,
    )
    return result


def _new_counterfactual_branch(context: Mapping[str, Any], code: str) -> Any:
    if code not in ("H", "D"):
        raise ValueError("history branch must be H or D")
    action_history = list(context["action_history"])
    pre_provenance = _adapt_pre_rpt400_provenance(context["pre_ckpt"].provenance)
    seed = _adopt_checkpoint_on_engine(
        context["base_engine"],
        context["pre_ckpt"],
        action_history=action_history,
        provenance_updates=pre_provenance,
    )
    engine = seed.fork_counterfactual(protocol_code=code)
    engine._state_provenance = pre_provenance
    engine._counterfactual_action_history = action_history
    engine._counterfactual_planned_actions = []
    engine.counterfactual_protocol_code = None
    engine._terminal = False
    return engine


def _coupled_residual_gate(coupled: Mapping[str, Any]) -> dict[str, Any]:
    normalized = _normalize_coupled_record(coupled)
    boundary_update = normalized.get("boundary_update") or {}
    diagnostics = boundary_update.get("diagnostics") or {}
    return conservation_gate(
        coupled["whole_cell_lithium_balance_residual_mol"],
        diagnostics["physical_pore_volume_conservation_residual_m3"],
    )


def _accepted_steps(coupled: Mapping[str, Any], *, label: str) -> list[dict[str, Any]]:
    if coupled.get("status") != "completed" or coupled.get("accepted_for_continuation") is not True:
        forward = coupled.get("forward") or {}
        raise RuntimeError(
            f"{label} failed: coupled={coupled.get('status')}, forward={forward.get('status')}, "
            f"failure={forward.get('failure_message')}, step={forward.get('failure_step_diagnostic')}"
        )
    steps = (coupled.get("forward") or {}).get("step_results")
    if not isinstance(steps, list) or not steps or any(row.get("event_completed") is not True for row in steps):
        raise RuntimeError(f"{label} did not complete every named protocol step")
    return steps


def _apply_accepted_coupled_result(engine: Any, coupled: Mapping[str, Any]) -> float:
    from cccv_simulation.rpt_protocol import rebuild_boundary_and_handoff
    from cccv_simulation.state_transfer import cache_physical_state

    forward = coupled["forward"]
    continuation = forward["continuation_solution"]
    elapsed = math.fsum(
        float(row["end_time_s"]) - float(row["start_time_s"])
        for row in forward["step_results"]
    )
    normalized = _normalize_coupled_record(coupled)
    boundary, handoff = rebuild_boundary_and_handoff(normalized)
    provenance = dict(forward["continuation_state_provenance"])
    if provenance.get("is_counterfactual") is not True or provenance.get("completed_cycle") is None:
        raise ValueError("accepted continuation state lost counterfactual provenance")
    engine._state = continuation.last_state
    cache_physical_state(engine._state)
    engine._state_provenance = provenance
    engine.boundary = boundary
    engine._pending_handoff = handoff
    engine.mechanical_lam_increment_mol = float(coupled["mechanical_lam_increment_mol"])
    engine._model_time_s = float(engine._model_time_s) + elapsed
    return elapsed


def _run_specs_on_engine(
    engine: Any,
    *,
    key: str,
    phase: str,
    cycle_number: int,
    protocol_code: str,
    specs: Sequence[Mapping[str, Any]],
    completion_event: str,
    source: str,
    action_history: Sequence[str] | None = None,
    completion_metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    from cccv_simulation.wetted_domain_forward import _run_coupled_boundary_cycle

    history = list(engine._counterfactual_action_history if action_history is None else action_history)
    starting_solution = engine.state
    starting_provenance = dict(engine.state_provenance)
    completion = _counterfactual_provenance(
        cycle=cycle_number,
        protocol_code=protocol_code,
        event=completion_event,
        action_history=history,
        source=source,
        **dict(completion_metadata or {}),
    )
    runner = _make_engine_forward(engine)
    coupled = _run_coupled_boundary_cycle(
        runner,
        cycle_number=cycle_number,
        rpt_cycle=(cycle_number if phase.startswith("rpt") or phase.startswith("capacity_probe") else None),
        boundary=deepcopy(engine.boundary),
        mechanical_lam_increment_mol=float(engine.mechanical_lam_increment_mol),
        ec_partial_molar_volume_m3_mol=engine.ec_partial_molar_volume_m3_mol,
        forward_call=lambda: runner._run(
            key=key,
            phase=phase,
            cycle_number=cycle_number,
            protocol_code=protocol_code,
            specs=[dict(spec) for spec in specs],
            starting_solution=starting_solution,
            starting_state_provenance=starting_provenance,
            completion_provenance=completion,
        ),
    )
    steps = _accepted_steps(coupled, label=key)
    elapsed = _apply_accepted_coupled_result(engine, coupled)
    conservation = _coupled_residual_gate(coupled)
    return {
        "coupled": coupled,
        "step_results": steps,
        "duration_s": elapsed,
        "conservation_gate": conservation,
    }


def _record_end_inventory(engine: Any) -> dict[str, float]:
    inventory = _extract_solution_inventories(engine.state, engine.boundary, engine._pending_handoff)["solution"]
    sei_li = float(inventory["planar_sei_mol"] + inventory["crack_sei_mol"])
    return {
        "plated_li_mol_end": float(inventory["plated_mol"]),
        "dead_li_mol_end": float(inventory["dead_mol"]),
        "sei_li_mol_end": sei_li,
        "planar_sei_li_mol_end": float(inventory["planar_sei_mol"]),
        "crack_sei_li_mol_end": float(inventory["crack_sei_mol"]),
        "neg_sto_end": float(inventory["average_negative_particle_stoichiometry"]),
        "pos_sto_end": float(inventory["average_positive_particle_stoichiometry"]),
        "terminal_voltage_v_end": float(inventory["terminal_voltage_v"]),
    }


def _run_unified_cycle(engine: Any, *, cycle_number: int, code: str, key: str) -> dict[str, Any]:
    from cccv_simulation.rpt_protocol import cycle_step_list

    history = list(engine._counterfactual_action_history) + [code]
    result = _run_specs_on_engine(
        engine,
        key=key,
        phase="ageing_cycle",
        cycle_number=cycle_number,
        protocol_code=code,
        specs=cycle_step_list(code),
        completion_event="m_cycle_complete",
        source="round5_hd_contrast.direct_counterfactual_cycle_forward",
        action_history=history,
    )
    steps = result["step_results"]
    discharge = extract_cc_cv_discharge(steps)
    result["duration_s"] = discharge["duration_s"]
    engine._counterfactual_action_history = history
    if len(engine._trajectory) == 0:
        engine._trajectory = []
    return {
        "cycle_number": cycle_number,
        "protocol_code": code,
        "q_cc_ah": discharge["q_cc_ah"],
        "q_cv_ah": discharge["q_cv_ah"],
        "q_total_ah": discharge["q_total_ah"],
        "duration_s": discharge["duration_s"],
        **_record_end_inventory(engine),
        "lithium_balance_residual_mol": result["conservation_gate"]["lithium_balance_residual_mol"],
        "pore_volume_residual_m3": result["conservation_gate"]["pore_volume_residual_m3"],
        "conservation_passed": result["conservation_gate"]["passed"],
    }


def _run_history_branch(context: Mapping[str, Any], code: str, *, announce: Callable[[str], None]) -> dict[str, Any]:
    engine = _new_counterfactual_branch(context, code)
    cycles = []
    for cycle_number in range(HISTORY_START_CYCLE, TREATMENT_CYCLE + 1):
        record = _run_unified_cycle(
            engine,
            cycle_number=cycle_number,
            code=code,
            key=f"r5_hd_{code.lower()}_history_{cycle_number}",
        )
        cycles.append(record)
        announce(f"history {code} {cycle_number}/420 complete; Q={record['q_total_ah']:.6f} Ah")
    if len(cycles) != HISTORY_CYCLE_COUNT or [row["cycle_number"] for row in cycles] != list(range(401, 421)):
        raise RuntimeError(f"{code} history did not execute exact completed_cycle 401..420")
    if engine.state_provenance.get("completed_cycle") != TREATMENT_CYCLE:
        raise RuntimeError(f"{code} history did not preserve completed_cycle=420")
    return {"engine": engine, "cycles": cycles}


def _branch_copy(engine: Any) -> Any:
    branch = engine.fork_counterfactual(protocol_code="D")
    branch._counterfactual_action_history = list(engine._counterfactual_action_history)
    branch._counterfactual_planned_actions = []
    branch.counterfactual_protocol_code = None
    branch._terminal = False
    return branch


def execute_counterfactual_rpt_batch(
    engine: Any,
    batch: Mapping[str, Any],
    *,
    action_history: Sequence[str],
) -> dict[str, Any]:
    """Run one cycle-420 RPT batch through the coupled boundary and raw forward APIs.

    This intentionally does not call ``run_nominal_rpt`` or its registered
    cycle-number validators: the state is a truthful counterfactual cycle 420,
    which is not one of the nominal 100-cycle measurement checkpoints.
    """
    start_provenance = dict(engine.state_provenance)
    if start_provenance.get("completed_cycle") != TREATMENT_CYCLE:
        raise ValueError("counterfactual RPT batch must start at completed_cycle=420")
    batch_index = int(batch["batch_index"])
    if int(batch["rpt_cycle"]) != TREATMENT_CYCLE or int(batch.get("cell_id", -1)) != CELL8_ID:
        raise ValueError("RPT batch must retain cell_8 and cycle-420 identity")
    if start_provenance.get("is_counterfactual") is not True:
        raise ValueError("counterfactual RPT batches require counterfactual state provenance")
    if batch_index == 0:
        if (
            start_provenance.get("completed_event") != "m_cycle_complete"
            or start_provenance.get("protocol_code") not in ("M", "D", "H")
        ):
            raise ValueError("counterfactual RPT batch 0 requires a completed counterfactual cycle-420 state")
    elif (
        start_provenance.get("completed_event") != f"rpt{TREATMENT_CYCLE}_batch_complete"
        or start_provenance.get("rpt_cycle") != TREATMENT_CYCLE
        or start_provenance.get("batch_index") != batch_index - 1
        or start_provenance.get("full_rpt_protocol_complete") is not False
        or start_provenance.get("next_m_cycle") is not None
    ):
        raise ValueError("counterfactual RPT batch must continue from the immediately preceding batch")
    history_code = str(batch["history_code"])
    completion = _counterfactual_provenance(
        cycle=TREATMENT_CYCLE,
        protocol_code=history_code,
        event=f"rpt{TREATMENT_CYCLE}_batch_complete",
        action_history=action_history,
        source="round5_hd_contrast.counterfactual_rpt_batch",
        rpt_cycle=TREATMENT_CYCLE,
        scope="single_rpt_batch",
        batch_index=batch_index,
        mode_c_rate=float(batch["mode_c_rate"]),
        kind=str(batch["kind"]),
        reference_id=str(batch["reference_id"]),
        full_rpt_protocol_complete=False,
        next_m_cycle=None,
        nominal_history_code_for_reference=history_code,
    )
    result = _run_specs_on_engine(
        engine,
        key=f"r5_hd_rpt420_batch_{batch_index:02d}",
        phase="rpt_protocol_batch",
        cycle_number=TREATMENT_CYCLE,
        protocol_code=history_code,
        specs=batch["steps"],
        completion_event=completion["completed_event"],
        source=completion["source"],
        action_history=action_history,
        completion_metadata={key: value for key, value in completion.items() if key not in {
            "cell_id", "completed_cycle", "completed_event", "protocol_code", "state_kind",
            "is_counterfactual", "protocol_mode", "upstream_protocol_mode", "checkpoint_origin",
            "nominal_history_matched", "counterfactual_action_history", "full_rpt_protocol_complete",
            "next_m_cycle", "source",
        }},
    )
    return result


def _run_counterfactual_rpt(engine: Any, reference: Mapping[str, Any], *, announce: Callable[[str], None]) -> dict[str, Any]:
    from cccv_simulation.rpt_protocol import nominal_rpt_batch_plan

    action_history = list(engine._counterfactual_action_history)
    start_inventory = _record_end_inventory(engine)
    plan = nominal_rpt_batch_plan(TREATMENT_CYCLE, reference)
    if plan["batch_count"] != 38 or plan["step_count"] != 144:
        raise RuntimeError("cell-8 nominal RPT plan must remain 38 batches / 144 named steps")
    if len(plan["batches"]) != 38 or [batch["batch_index"] for batch in plan["batches"]] != list(range(38)):
        raise RuntimeError("RPT batches must be ordered and indexed 0..37")
    batch_records = []
    b18 = None
    batch_durations = []
    for batch in plan["batches"]:
        result = execute_counterfactual_rpt_batch(engine, batch, action_history=action_history)
        steps = result["step_results"]
        duration = float(result["duration_s"])
        batch_durations.append(duration)
        conservation = result["conservation_gate"]
        batch_record: dict[str, Any] = {
            "batch_index": int(batch["batch_index"]),
            "mode_c_rate": float(batch["mode_c_rate"]),
            "kind": str(batch["kind"]),
            "soc_index": batch.get("soc_index"),
            "step_count": len(steps),
            "step_phases": [str(step["phase"]) for step in steps],
            "duration_s": duration,
            "lithium_balance_residual_mol": conservation["lithium_balance_residual_mol"],
            "pore_volume_residual_m3": conservation["pore_volume_residual_m3"],
            "conservation_passed": conservation["passed"],
        }
        if batch["kind"] == "full_discharge" and batch["mode_c_rate"] == 0.1:
            capacity = extract_cc_cv_discharge(steps)
            batch_record.update({key: capacity[key] for key in ("q_cc_ah", "q_cv_ah", "q_total_ah")})
            if int(batch["batch_index"]) != 18:
                raise RuntimeError("the full-RPT 0.1C discharge must be b18")
            b18 = batch_record
        batch_records.append(batch_record)
        announce(f"RPT {batch['batch_index']:02d}/37 accepted; {batch['kind']} {batch['mode_c_rate']:g}C")
    if b18 is None or len(batch_records) != 38 or sum(row["step_count"] for row in batch_records) != 144:
        raise RuntimeError("counterfactual RPT did not complete the exact b18 / b37 plan")
    b37 = batch_records[-1]
    if (b37["batch_index"], b37["kind"], b37["mode_c_rate"]) != (37, "full_discharge", 0.5):
        raise RuntimeError("counterfactual RPT b37 must be the final 0.5C full-discharge batch")
    final_provenance = dict(engine.state_provenance)
    final_provenance.update(
        completed_cycle=TREATMENT_CYCLE,
        rpt_cycle=TREATMENT_CYCLE,
        completed_event=f"rpt{TREATMENT_CYCLE}_two_mode_protocol_complete",
        protocol_code=str(reference["protocol_code"]),
        full_rpt_protocol_complete=True,
        completed_mode_rates=[0.1, 0.5],
        expected_batch_count=38,
        completed_batch_count=38,
        expected_step_count=144,
        completed_step_count=144,
        next_m_cycle=TREATMENT_CYCLE + 1,
        scope="counterfactual_full_nominal_rpt",
        source="round5_hd_contrast.counterfactual_38_batch_rpt_executor",
        counterfactual_action_history=action_history,
        nominal_history_matched=False,
    )
    engine._state_provenance = final_provenance
    end_inventory = _record_end_inventory(engine)
    delta_plated = end_inventory["plated_li_mol_end"] - start_inventory["plated_li_mol_end"]
    return {
        "status": "completed",
        "rpt_cycle": TREATMENT_CYCLE,
        "reference_id": plan["reference_id"],
        "reference_source": plan["reference_source"],
        "batch_count": len(batch_records),
        "step_count": sum(row["step_count"] for row in batch_records),
        "batches": batch_records,
        "b18_0p1c_discharge": {key: b18[key] for key in ("q_cc_ah", "q_cv_ah", "q_total_ah")},
        "b37_end_state": {
            **end_inventory,
            "completed_cycle": engine.state_provenance["completed_cycle"],
            "completed_event": engine.state_provenance["completed_event"],
            "full_rpt_protocol_complete": engine.state_provenance["full_rpt_protocol_complete"],
        },
        "duration_s": math.fsum(batch_durations),
        "end_plated_li_mol": end_inventory["plated_li_mol_end"],
        "delta_plated_li_mol": delta_plated,
        "delta_plated_li_mAh_equivalent": delta_plated * FARADAY_C_PER_MOL / 3.6,
        "max_abs_lithium_residual_mol": max(abs(row["lithium_balance_residual_mol"]) for row in batch_records),
        "max_abs_pore_residual_m3": max(abs(row["pore_volume_residual_m3"]) for row in batch_records),
        "max_conservation_passed": all(row["conservation_passed"] for row in batch_records),
    }


def _run_sham_trial(
    base_engine: Any,
    *,
    code: str,
    arm_label: str,
    target_elapsed_s: float,
    target_neg_sto: float,
    trim_li_mol: float,
    iteration: int,
) -> dict[str, Any]:
    import pybamm

    if not math.isfinite(float(trim_li_mol)):
        raise ValueError("sham trim must be finite")
    engine = _branch_copy(base_engine)
    start_inventory = _record_end_inventory(engine)
    start_neg = start_inventory["neg_sto_end"]
    n_neg_max = float(
        _last_scalar(engine.state, "Total lithium in primary phase in negative electrode [mol]")
        / start_neg
    )
    faraday = float(pybamm.constants.F.value)
    current_a = SHAM_TRIM_C_RATE * NOMINAL_CAPACITY_AH
    candidate_trim_duration_s = abs(trim_li_mol) * faraday / current_a
    pure_rest = candidate_trim_duration_s <= 1e-9
    trim_duration_s = 0.0 if pure_rest else candidate_trim_duration_s
    trim_direction = "none" if pure_rest else "charge" if trim_li_mol > 0 else "discharge"
    rest_duration_s = target_elapsed_s if pure_rest else target_elapsed_s - trim_duration_s
    if not math.isfinite(rest_duration_s) or rest_duration_s <= 0:
        raise ValueError("calibrated sham trim leaves no positive rest duration")
    history = list(engine._counterfactual_action_history)
    rest = _run_specs_on_engine(
        engine,
        key=f"r5_hd_{arm_label.lower()}_sham_i{iteration}_rest",
        phase="sham_conditioning",
        cycle_number=TREATMENT_CYCLE,
        protocol_code=code,
        specs=[{
            "phase": f"sham_rpt420_{code.lower()}_i{iteration}_rest",
            "control": "REST",
            "direction": "rest",
            "termination_kind": "duration",
            "duration_s": rest_duration_s,
        }],
        completion_event="sham_rpt420_rest_complete",
        source="round5_hd_contrast.sham_rest_calibration",
        action_history=history,
        completion_metadata={"no_rpt_sham_control": True, "production_continuation_eligible": False},
    )
    rest_after = _record_end_inventory(engine)
    rest_delta_plated = rest_after["plated_li_mol_end"] - start_inventory["plated_li_mol_end"]
    trim = None
    if not pure_rest:
        trim = _run_specs_on_engine(
            engine,
            key=f"r5_hd_{arm_label.lower()}_sham_i{iteration}_trim",
            phase="sham_conditioning",
            cycle_number=TREATMENT_CYCLE,
            protocol_code=code,
            specs=[{
                "phase": f"sham_rpt420_{code.lower()}_i{iteration}_trim_cc",
                "control": "CC",
                "direction": trim_direction,
                "c_rate": SHAM_TRIM_C_RATE,
                "nominal_current_a": current_a,
                "termination_kind": "duration",
                "duration_s": trim_duration_s,
            }],
            completion_event="sham_rpt420_matched_rest_and_trim_complete",
            source="round5_hd_contrast.sham_cc_trim_calibration",
            action_history=history,
            completion_metadata={
                "no_rpt_sham_control": True,
                "production_continuation_eligible": False,
                "trim_iteration": iteration,
            },
        )
    end_inventory = _record_end_inventory(engine)
    elapsed = rest["duration_s"] + (0.0 if trim is None else trim["duration_s"])
    gate = sham_match_gate(elapsed - target_elapsed_s, end_inventory["neg_sto_end"] - target_neg_sto)
    gates = [rest["conservation_gate"]]
    if trim is not None:
        gates.append(trim["conservation_gate"])
    return {
        "status": "matched" if gate["passed"] else "unmatched",
        "engine": engine,
        "iteration": iteration,
        "candidate_trim_li_mol": trim_li_mol,
        "trim_direction": trim_direction,
        "gross_trim_li_mol": n_neg_max * (target_neg_sto - start_neg),
        "target_elapsed_s": target_elapsed_s,
        "actual_elapsed_s": elapsed,
        "time_residual_s": elapsed - target_elapsed_s,
        "target_neg_sto": target_neg_sto,
        "actual_neg_sto": end_inventory["neg_sto_end"],
        "neg_sto_residual": end_inventory["neg_sto_end"] - target_neg_sto,
        "actual_rest_delta_plated_li_mol": rest_delta_plated,
        "start_plated_li_mol": start_inventory["plated_li_mol_end"],
        "end_plated_li_mol": end_inventory["plated_li_mol_end"],
        "delta_plated_li_mol": end_inventory["plated_li_mol_end"] - start_inventory["plated_li_mol_end"],
        "trim_duration_s": trim_duration_s,
        "rest_duration_s": rest_duration_s,
        "match_gate": gate,
        "conservation_gates": gates,
        "max_abs_lithium_residual_mol": max(abs(gate_row["lithium_balance_residual_mol"]) for gate_row in gates),
        "max_abs_pore_residual_m3": max(abs(gate_row["pore_volume_residual_m3"]) for gate_row in gates),
    }


def _calibrate_branch_sham(
    base_engine: Any,
    *,
    code: str,
    arm_label: str,
    rpt: Mapping[str, Any],
) -> dict[str, Any]:
    start_neg = _record_end_inventory(base_engine)["neg_sto_end"]
    target_neg = float(rpt["b37_end_state"]["neg_sto_end"])
    n_neg_max = float(
        _last_scalar(base_engine.state, "Total lithium in primary phase in negative electrode [mol]")
        / start_neg
    )
    gross = n_neg_max * (target_neg - start_neg)
    if not math.isfinite(gross):
        raise ValueError(f"{arm_label} sham gross lithium trim must be finite")
    def evaluate(iteration: int, trim_li_mol: float) -> Mapping[str, Any]:
        return _run_sham_trial(
            base_engine,
            code=code,
            arm_label=arm_label,
            target_elapsed_s=float(rpt["duration_s"]),
            target_neg_sto=target_neg,
            trim_li_mol=trim_li_mol,
            iteration=iteration,
        )

    calibrated = calibrate_sham_trim(gross_trim_li_mol=gross, evaluator=evaluate)
    selected = calibrated.get("selected")
    if selected is None:
        raise RuntimeError(f"{arm_label} sham calibration produced no usable trial")
    selected_engine = selected["engine"]
    summary = {
        key: value for key, value in selected.items()
        if key not in ("engine", "conservation_gates")
    }
    summary["status"] = calibrated["status"]
    summary["calibration_iterations"] = [
        {
            key: value for key, value in item.items()
            if key != "engine"
        }
        for item in calibrated["iterations"]
    ]
    summary["conservation_gates"] = selected["conservation_gates"]
    return {"engine": selected_engine, "summary": summary}


def _run_isolated_0p1c_discharge_probe(engine: Any, *, arm_label: str) -> dict[str, Any]:
    from cccv_simulation.rpt_protocol import rpt_mode_list
    from cccv_simulation.wetted_domain_forward import _run_coupled_boundary_cycle

    mode = next(item for item in rpt_mode_list() if float(item["charge_c_rate"]) == 0.1)
    specs = [
        dict(step)
        for group in ("full_charge_steps", "full_discharge_steps")
        for step in mode[group]
    ]
    for step in specs:
        step["termination_kind"] = "event"
    expected = ["RPT_charge_CC", "RPT_charge_CV", "RPT_discharge_CC", "RPT_discharge_CV"]
    if len(specs) != 4 or [step.get("phase") for step in specs] != expected:
        raise RuntimeError("isolated 0.1C probe must use the registered charge/discharge CC/CV steps")
    before = engine._snapshot()
    runner = _make_engine_forward(engine)
    start_provenance = dict(engine.state_provenance)
    completion = _counterfactual_provenance(
        cycle=TREATMENT_CYCLE,
        protocol_code=str(start_provenance.get("protocol_code", "D")),
        event="rpt420_isolated_0p1c_discharge_probe_complete",
        action_history=list(engine._counterfactual_action_history),
        source="round5_hd_contrast.isolated_0p1c_discharge_probe",
        rpt_cycle=TREATMENT_CYCLE,
        full_rpt_protocol_complete=False,
        next_m_cycle=None,
    )
    coupled = _run_coupled_boundary_cycle(
        runner,
        cycle_number=TREATMENT_CYCLE,
        rpt_cycle=TREATMENT_CYCLE,
        boundary=deepcopy(engine.boundary),
        mechanical_lam_increment_mol=float(engine.mechanical_lam_increment_mol),
        ec_partial_molar_volume_m3_mol=engine.ec_partial_molar_volume_m3_mol,
        forward_call=lambda: runner._run(
            key=f"r5_hd_{arm_label.lower()}_isolated_0p1c_discharge",
            phase="capacity_probe",
            cycle_number=TREATMENT_CYCLE,
            protocol_code=str(start_provenance.get("protocol_code", "D")),
            specs=specs,
            starting_solution=engine.state,
            starting_state_provenance=start_provenance,
            completion_provenance=completion,
        ),
    )
    steps = _accepted_steps(coupled, label=f"{arm_label}_isolated_0p1c_probe")
    if len(steps) != 4 or [row.get("phase") for row in steps] != expected:
        raise RuntimeError("isolated probe did not execute exactly the registered four 0.1C CC/CV steps")
    if any(row.get("event_completed") is not True for row in steps):
        raise RuntimeError("isolated probe failed to complete every registered 0.1C cutoff event")
    capacity = extract_cc_cv_discharge(steps[2:])
    after = engine._snapshot()
    identity_unchanged = bool(
        after.state is before.state
        and after.boundary is before.boundary
        and after.handoff is before.handoff
        and after.model_time_s == before.model_time_s
        and after.mechanical_lam_increment_mol == before.mechanical_lam_increment_mol
        and dict(after.provenance) == dict(before.provenance)
    )
    conservation = _coupled_residual_gate(coupled)
    if conservation["passed"] is not True:
        raise RuntimeError("isolated 0.1C probe failed strict lithium/pore conservation")
    if identity_unchanged is not True:
        raise RuntimeError("isolated 0.1C probe changed its source engine state")
    return {
        **{key: capacity[key] for key in ("q_cc_ah", "q_cv_ah", "q_total_ah", "duration_s")},
        "status": "completed",
        "protocol": "registered_0p1c_charge_and_discharge_CC_CV",
        "step_count": len(steps),
        "step_phases": [str(row["phase"]) for row in steps],
        "all_events_completed": True,
        "state_identity_unchanged": identity_unchanged,
        "conservation_gate": conservation,
    }


def _run_post_treatment_d(engine: Any, *, arm_label: str, announce: Callable[[str], None]) -> list[dict[str, Any]]:
    rows = []
    for cycle_number in range(POST_CYCLE_START, POST_CYCLE_START + POST_CYCLE_COUNT):
        row = _run_unified_cycle(
            engine,
            cycle_number=cycle_number,
            code="D",
            key=f"r5_hd_{arm_label.lower()}_post_d_{cycle_number}",
        )
        rows.append(row)
        announce(f"post-treatment {arm_label} D{cycle_number} complete; Q={row['q_total_ah']:.6f} Ah")
    return rows


def _arm_payload(
    *,
    label: str,
    pre_cycle: Mapping[str, Any],
    treatment: Mapping[str, Any],
    probe: Mapping[str, Any],
    post_cycles: Sequence[Mapping[str, Any]],
    conservation_gates: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    return {
        "arm": label,
        "history_code": label[0],
        "treatment": dict(treatment),
        "pre_cycle": dict(pre_cycle),
        "probe": dict(probe),
        "post_cycles": [dict(row) for row in post_cycles],
        "conservation_gates": [dict(row) for row in conservation_gates],
        "max_abs_lithium_residual_mol": max(
            abs(float(gate["lithium_balance_residual_mol"])) for gate in conservation_gates
        ),
        "max_abs_pore_residual_m3": max(
            abs(float(gate["pore_volume_residual_m3"])) for gate in conservation_gates
        ),
    }


def render_report(payload: Mapping[str, Any]) -> str:
    verdict = payload["verdict"]
    rows = []
    for label in EXPECTED_ARM_LABELS:
        metric = verdict["arms"][label]
        treatment = payload["arms"][label]["treatment"]
        residual_li = payload["arms"][label]["max_abs_lithium_residual_mol"]
        residual_pore = payload["arms"][label]["max_abs_pore_residual_m3"]
        rows.append(
            "| {arm} | {pre:.6f} | {post:.6f} | {jtot:.3f} | {jcc:.3f} | {jcv:.3f} | "
            "{q10:.3f} | {q10cc:.3f} | {q10cv:.3f} | {q20:.3f} | {probe:.3f} | {post_probe:.3f} | "
            "{delta:.3f} | {li:.3e} | {pore:.3e} |".format(
                arm=label,
                pre=metric["pre_cycle_total_ah"],
                post=metric["post_D1_total_ah"],
                jtot=metric["J_total_mAh"],
                jcc=metric["J_cc_mAh"],
                jcv=metric["J_cv_mAh"],
                q10=metric["Q1_minus_Q10_total_mAh"],
                q10cc=metric["Q1_minus_Q10_cc_mAh"],
                q10cv=metric["Q1_minus_Q10_cv_mAh"],
                q20=metric["Q1_minus_Q20_total_mAh"],
                probe=metric["probe_0p1c_total_ah"],
                post_probe=metric["post1_minus_0p1c_probe_mAh"],
                delta=treatment["delta_plated_li_mAh_equivalent"],
                li=residual_li,
                pore=residual_pore,
            )
        )
    interaction = verdict["interaction"]
    return "\n".join([
        "# cell_8 H/D × RPT/sham 四臂对照",
        "",
        f"- 状态：`{verdict['status']}`",
        f"- 判定范围：`{verdict['verdict_scope']}`",
        f"- `native_model_explains_hd_gap`: `{verdict['native_model_explains_hd_gap']}`",
        f"- 主导分量：`{verdict['dominant_component']}`",
        f"- Dev51 RPT400 阈值：`{DEV51_RPT400_THRESHOLD_MAH:.4f} mAh`；参考带 5.4605–12.6415 mAh，跨端点中位数 10.3980 mAh。",
        "",
        "| 臂 | 前处理 D20 Q (Ah) | 后处理 D1 Q (Ah) | J 总量 (mAh) | J CC (mAh) | J CV (mAh) | Q1−Q10 总量 (mAh) | Q1−Q10 CC (mAh) | Q1−Q10 CV (mAh) | Q1−Q20 总量 (mAh) | 0.1C 探针 Q (Ah) | D1−探针 (mAh) | plated Δ (mAh eq.) | max Li 残差 (mol) | max 孔隙残差 (m³) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
        "## 预冻结交互指标",
        "",
        f"- `dd_J_total_mAh`: {interaction['dd_J_total_mAh']:.6f}",
        f"- `dd_J_cc_mAh`: {interaction['dd_J_cc_mAh']:.6f}",
        f"- `dd_J_cv_mAh`: {interaction['dd_J_cv_mAh']:.6f}",
        f"- `dd_0p1c_probe_mAh`: {interaction['dd_0p1c_probe_mAh']:.6f}",
        f"- `dd_plated_stripped_mAh`: {interaction['dd_plated_stripped_mAh']:.6f}",
        "",
        "## Sham 配平与守恒门",
        "",
        *[
            f"- `{label}`: time residual `{value['time_residual_s']:.9g} s`; negative stoichiometry residual `{value['neg_sto_residual']:.9g}`; passed `{value['passed']}`"
            for label, value in verdict["sham_match_gates"].items()
        ],
        f"- 全部严格守恒门通过：`{verdict['conservation_passed']}`",
        f"- 全部隔离探针保持状态身份：`{verdict['isolated_probe_state_identity_unchanged']}`",
        *(["- 不确定原因：" + "、".join(verdict["indeterminate_reasons"])] if verdict["indeterminate_reasons"] else []),
        "",
        "## 来源与范围",
        "",
        f"- 生成时间：`{payload['created_at_utc']}`",
        f"- Commit：`{payload['git_commit_sha']}`",
        f"- Slurm 作业：`{payload['slurm_job_id']}`",
        "- 电芯为 `8`；历史前处理为 cycle 401–420，统一 D 后处理为 cycle 421–440。",
        "- RPT 使用 cell_8 Fresh 首条记录电压代理；按 38 批 / 144 步运行；source-matched 与控制器停止事件未验证。",
        "- 质量标记：`parameter_truth_available=false`、`verdict_emitted=false`、`release_ready=false`、`exact_waveform_match=false`、`sealed_test48_accessed=false`、`heldout_cell_ids_accessed=[]`。",
        "",
    ])


def write_contrast_outputs(output_dir: Path, payload: Mapping[str, Any]) -> tuple[Path, Path]:
    output_dir = Path(output_dir).expanduser().resolve()
    report_path = output_dir / "hd_four_arm_contrast_report.md"
    json_path = output_dir / "hd_four_arm_contrast.json"
    _require_outputs_absent([report_path, json_path], label="Round 5 H/D contrast outputs")
    report = render_report(payload)
    write_text_exclusive(report_path, report)
    # The exclusive writer uses json.dumps(..., allow_nan=False) and atomic link.
    write_json_exclusive(json_path, payload)
    return report_path, json_path


def _verify_pinned_paths(data_root: Path, results_root: Path) -> None:
    if Path(data_root).expanduser().resolve() != EXPECTED_DATA_ROOT.resolve():
        raise ValueError(f"BETABATTERY_DATA_DIR must be pinned to {EXPECTED_DATA_ROOT}")
    if Path(results_root).expanduser().resolve() != EXPECTED_RESULTS_ROOT.resolve():
        raise ValueError(f"BETABATTERY_RESULTS_DIR must be pinned to {EXPECTED_RESULTS_ROOT}")


def _git_head(repo_root: Path) -> str:
    import subprocess

    completed = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=repo_root, check=True, capture_output=True, text=True
    )
    return completed.stdout.strip()


def run_four_arm_contrast(
    *,
    repo_root: Path,
    data_root: Path,
    results_root: Path,
    announce: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Execute the frozen cell-8 H/D × RPT/sham interaction experiment."""
    from cccv_simulation.spatial_average import corrected_spatial_averages

    repo_root = Path(repo_root).expanduser().resolve()
    data_root = Path(data_root).expanduser().resolve()
    results_root = Path(results_root).expanduser().resolve()
    _verify_pinned_paths(data_root, results_root)
    output_dir = results_root / OUTPUT_RELATIVE_PATH
    _require_outputs_absent(
        [output_dir / "hd_four_arm_contrast_report.md", output_dir / "hd_four_arm_contrast.json"],
        label="Round 5 H/D contrast outputs",
    )
    validate_cell8_dev_scope()
    emit = announce or (lambda _message: None)
    started = time.perf_counter()
    with corrected_spatial_averages():
        context = load_cell8_pre_rpt400_context(
            repo_root=repo_root,
            data_root=data_root,
            results_root=results_root,
        )
        if context["pre_ckpt"].metadata.get("cell_id") != CELL8_ID:
            raise ValueError("loaded pre-RPT400 checkpoint is not cell_8")
        if (
            context["pre_ckpt"].anode_overhang is not None
            or getattr(context["base_engine"], "anode_overhang_params", None) is not None
            or getattr(context["base_engine"], "anode_overhang_state", None) is not None
        ):
            raise ValueError("round-five H/D contrast requires anode_overhang=None")
        if context["pre_ckpt"].provenance.get("completed_event") != "rpt400_not_started_after_d400":
            raise ValueError("loaded checkpoint is not the shared pre-RPT400 state")
        validate_cell8_dev_scope(cell_ids=(context["pre_ckpt"].metadata["cell_id"],))
        histories = {}
        for code in ("H", "D"):
            histories[code] = _run_history_branch(context, code, announce=emit)

        arms: dict[str, dict[str, Any]] = {}
        sham_summaries: dict[str, dict[str, Any]] = {}
        for code in ("H", "D"):
            branch = histories[code]
            base_engine = branch["engine"]
            pre_cycle = branch["cycles"][-1]
            rpt_engine = _branch_copy(base_engine)
            rpt = _run_counterfactual_rpt(rpt_engine, context["reference"], announce=emit)
            if rpt["batch_count"] != 38 or rpt["step_count"] != 144:
                raise RuntimeError(f"{code}_rpt did not complete the full RPT plan")
            rpt_gates = [
                conservation_gate(row["lithium_balance_residual_mol"], row["pore_volume_residual_m3"])
                for row in rpt["batches"]
            ]
            rpt_arm = f"{code}_rpt"
            arms[rpt_arm] = {"engine": rpt_engine, "treatment": rpt, "pre_cycle": pre_cycle, "treatment_gates": rpt_gates}

            sham_result = _calibrate_branch_sham(
                base_engine,
                code=code,
                arm_label=f"{code}_sham",
                rpt=rpt,
            )
            sham_engine = sham_result["engine"]
            sham_summary = sham_result["summary"]
            sham_summaries[f"{code}_sham"] = sham_summary
            sham_gates = [
                conservation_gate(gate["lithium_balance_residual_mol"], gate["pore_volume_residual_m3"])
                for iteration in sham_summary["calibration_iterations"]
                for gate in iteration.get("conservation_gates", [])
            ]
            sham_treatment = {
                "status": sham_summary["status"],
                "duration_s": sham_summary["actual_elapsed_s"],
                "delta_plated_li_mol": sham_summary["delta_plated_li_mol"],
                "delta_plated_li_mAh_equivalent": sham_summary["delta_plated_li_mol"] * FARADAY_C_PER_MOL / 3.6,
                "end_plated_li_mol": sham_summary["end_plated_li_mol"],
                "end_neg_sto": sham_summary["actual_neg_sto"],
                "calibration_iterations": sham_summary["calibration_iterations"],
            }
            arms[f"{code}_sham"] = {
                "engine": sham_engine,
                "treatment": sham_treatment,
                "pre_cycle": pre_cycle,
                "treatment_gates": sham_gates,
            }

        # Probe every frozen post-treatment endpoint; the D rollouts branch from
        # pre-probe clones so their first cycle always starts from the untouched
        # treatment state, even when a probe isolation gate fails.
        for label in EXPECTED_ARM_LABELS:
            arm = arms[label]
            post_engine = _branch_copy(arm["engine"])
            probe = _run_isolated_0p1c_discharge_probe(arm["engine"], arm_label=label)
            post_cycles = _run_post_treatment_d(post_engine, arm_label=label, announce=emit)
            arm["probe"] = probe
            arm["post_cycles"] = post_cycles
            arm["conservation_gates"] = list(arm["treatment_gates"])
            arm["conservation_gates"].append(probe["conservation_gate"])
            arm["conservation_gates"].extend(
                conservation_gate(row["lithium_balance_residual_mol"], row["pore_volume_residual_m3"])
                for row in post_cycles
            )
            arm["conservation_gates"].extend(
                conservation_gate(row["lithium_balance_residual_mol"], row["pore_volume_residual_m3"])
                for row in histories[label[0]]["cycles"]
            )
            arm["max_abs_lithium_residual_mol"] = max(
                abs(gate["lithium_balance_residual_mol"]) for gate in arm["conservation_gates"]
            )
            arm["max_abs_pore_residual_m3"] = max(
                abs(gate["pore_volume_residual_m3"]) for gate in arm["conservation_gates"]
            )
        pure_arms = {
            label: _arm_payload(
                label=label,
                pre_cycle=arms[label]["pre_cycle"],
                treatment=arms[label]["treatment"],
                probe=arms[label]["probe"],
                post_cycles=arms[label]["post_cycles"],
                conservation_gates=arms[label]["conservation_gates"],
            )
            for label in EXPECTED_ARM_LABELS
        }
        verdict = evaluate_four_arm_contrast(pure_arms, shams=sham_summaries)

    payload = {
        "created_at_utc": _utc_now(),
        "status": verdict["status"],
        "cell_id": CELL8_ID,
        "anode_overhang": None,
        "starting_checkpoint": str(context["pre_path"]),
        "starting_checkpoint_event": "rpt400_not_started_after_d400",
        "history_protocols": {"H": "2C to 4.0V", "D": "2C to 3.9V"},
        "history_cycle_range": [HISTORY_START_CYCLE, TREATMENT_CYCLE],
        "post_treatment_protocol": "unified D",
        "post_cycle_range": [POST_CYCLE_START, POST_CYCLE_START + POST_CYCLE_COUNT - 1],
        "rpt_reference": context["reference"],
        "history_cycles": {code: histories[code]["cycles"] for code in ("H", "D")},
        "sham_calibrations": sham_summaries,
        "arms": pure_arms,
        "verdict": verdict,
        "dev51_reference_benchmark_mAh": {
            "rpt200_hh_minus_dd_median_difference": 10.3980,
            "rpt300_hh_minus_dd_median_difference": 12.6415,
            "rpt400_hh_minus_dd_median_difference": 5.4605,
            "cross_endpoint_median": 10.3980,
            "reference_band": [5.4605, 12.6415],
        },
        "runtime_s": time.perf_counter() - started,
        "git_commit_sha": _git_head(repo_root),
        "task_contract_digest": TASK_CONTRACT_DIGEST,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "output_directory": str(output_dir),
        **QUALITY_FLAGS,
        "sealed_test48_accessed": False,
        "heldout_cell_ids_accessed": [],
    }
    return payload


__all__ = [
    "CELL8_ID",
    "EXPECTED_ARM_LABELS",
    "OUTPUT_RELATIVE_PATH",
    "calibrate_sham_trim",
    "compute_arm_metrics",
    "conservation_gate",
    "evaluate_four_arm_contrast",
    "execute_counterfactual_rpt_batch",
    "extract_cc_cv_discharge",
    "render_report",
    "run_four_arm_contrast",
    "sham_match_gate",
    "validate_cell8_dev_scope",
    "write_contrast_outputs",
]
