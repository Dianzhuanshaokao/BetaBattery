"""Coupled nominal two-mode RPT, conditioned on an explicit cell/RPT state.

The voltage references are approved proxies. This module does not authorize a
numerical job, infer a hidden initial state, or claim measured event timing.
"""

from __future__ import annotations

from dataclasses import asdict
import json
import math
from pathlib import Path
import traceback

import numpy as np

from degradation.joule_mj1_7d_forward import JouleMj1SevenDForward, _rpt100_parameter_state_provenance
from degradation.joule_mj1_checkpoint import rebuild_boundary_and_handoff, _validate_rpt_batch_record
from degradation.joule_mj1_protocol import nominal_rpt_batch_plan
from degradation.joule_mj1_spatial_average import corrected_spatial_averages
from degradation.joule_mj1_state_transfer import cache_physical_state
from degradation.joule_mj1_wetted_domain import SolidLithiumInventory, build_joule_mj1_wetted_domain_dfn
from degradation.joule_mj1_wetted_domain_forward import (
    JouleMj1WettedDomainForward, WettedDomainHandoff, evaluate_wetted_initial_state,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SOC_PULSE_CHARGE_CORRECTION_AH = .019344  # Official SOC_Data label convention, not a physical current.
_NEGATIVE_JTOT_ATOL_A_M2 = 1e-10
_BASE_ATOL = 1e-12


def load_nominal_rpt_method_contract(path=None):
    path = Path(path or PROJECT_ROOT / "configs/internal/joule_mj1_rpt_protocol.json")
    contract = json.loads(path.read_text(encoding="utf-8"))
    _require_method(contract)
    return contract


def _require_method(contract):
    expected = {
        "reference_rule": "fresh_first_logged_row_per_charge_mode",
        "mode_order_c_rate": [.1, .5], "source_matched": False,
        "controller_stop_event_verified": False, "source_sample_time_alignment_verified": False,
        "model_soc_role": "charge_normalized_response_not_forced_to_aged_source_soc",
        "m_handoff_rule": "two_mode_protocol_complete_only",
        "rpt_anchor_rule": "effective_11d_state_at_0p1c_discharge_start_then_complete_0p5c_mode",
    }
    if any((contract.get(k) is not v if isinstance(v, bool) else contract.get(k) != v)
           for k, v in expected.items()):
        raise ValueError("nominal RPT method differs from the approved contract")


def _validate_observed_soc(observed, reference):
    if observed is None:
        return
    expected = {
        "pulse_rpt_cycles": [100, 200, 300, 400],
        "pulse_preparation_charge_c_rate": reference["charge_c_rates"],
        "pulse_nominal_soc_targets_pct": reference["nominal_soc_targets_pct"],
    }
    if (observed.get("cell_id") != reference["cell_id"] or observed.get("protocol_code") != reference["protocol_code"]
            or any(not np.array_equal(observed.get(k), v) for k, v in expected.items())):
        raise ValueError("observed SOC axes must retain the requested cell source identity")
    soc = np.asarray(observed.get("pulse_actual_soc_targets_pct"), dtype=float)
    if soc.shape != (4, 2, 17) or not np.isfinite(soc).all() or np.any((soc <= 0) | (soc >= 100)):
        raise ValueError("observed actual SOC must be finite on the registered source axes")


def _initial_handoff(*, full_parameter_values, log10_7d_parameters, solver_factory,
                     max_step_duration, var_pts, boundary, amount_tolerance_mol,
                     volume_tolerance_m3, positive_current_candidate: bool = False,
                     material_volume_porosity_candidate: bool = False):
    """Read model initial inventories without solving an ODE or inventing a state."""
    if boundary.accessible_fraction != 1:
        raise ValueError("registered RPT100 effective anchor requires fraction one")
    if type(material_volume_porosity_candidate) is not bool:
        raise TypeError("material_volume_porosity_candidate must be a bool")
    probe = JouleMj1SevenDForward(
        full_parameter_values=full_parameter_values, log10_7d_parameters=log10_7d_parameters,
        solver=solver_factory(), max_step_duration=max_step_duration, var_pts=var_pts,
    )
    if material_volume_porosity_candidate:
        probe.model = build_joule_mj1_wetted_domain_dfn(
            positive_current_candidate=positive_current_candidate,
            material_volume_porosity_candidate=True,
        )
    elif positive_current_candidate:
        probe.model = build_joule_mj1_wetted_domain_dfn(positive_current_candidate=True)
    else:
        probe.model = build_joule_mj1_wetted_domain_dfn()
    probe._wire_explicit_dead_lithium_state()
    initial = evaluate_wetted_initial_state(
        probe.model, probe.parameter_values, probe.solver, probe.var_pts, fraction=1,
    )
    li = initial["electrolyte_lithium_mol"]
    pore = initial["accessible_pore_volume_m3"]
    if (abs(li - boundary.local.jelly_roll_lithium_mol) > amount_tolerance_mol
            or abs(pore - boundary.local.pore_volume_m3) > volume_tolerance_m3):
        raise ValueError("RPT explicit initial boundary differs from model inventories")
    return WettedDomainHandoff(1, 1, li, li, pore, SolidLithiumInventory(**initial["solid_lithium_mol"]))


def _incoming_state(rpt_cycle, anchor, state, provenance, *, cell_id=1, history_code="DMMMM"):
    if anchor and state is None:
        _rpt100_parameter_state_provenance(provenance, cell_id=cell_id, rpt_cycle=rpt_cycle)
        return
    if state is None:
        raise ValueError("an explicit native incoming RPT state is required")
    if anchor:
        allowed_kinds = {"pybamm_solution", "explicit_endpoint_state_correction"}
        if (provenance.get("cell_id") != cell_id or provenance.get("rpt_cycle") != rpt_cycle
                or provenance.get("completed_event") != f"rpt{rpt_cycle}_full_charge_after_soc_pulses"
                or provenance.get("state_kind") not in allowed_kinds):
            raise ValueError("incoming native RPT anchor must identify its full-charge state")
    elif (provenance.get("cell_id") != cell_id or provenance.get("completed_cycle") != rpt_cycle
          or provenance.get("completed_event") != "m_cycle_complete"
          or provenance.get("protocol_code") != history_code[rpt_cycle // 100 - 1]
          or provenance.get("state_kind") != "pybamm_solution"):
        raise ValueError("incoming RPT must follow the completed M at the same cycle")


def _negative_jtot_atol_audit_matches_batch(audit, batch, candidate_atol):
    """Require one correctly mapped component-atol audit for each accepted step."""
    steps = batch["steps"]
    if not isinstance(audit, list) or len(audit) != len(steps):
        return False
    for step_index, entry in enumerate(audit):
        if not isinstance(entry, dict):
            return False
        state_count = entry.get("state_count")
        rhs_count = entry.get("rhs_count")
        alg_count = entry.get("alg_count")
        if state_count == 180:
            expected_rhs, expected_alg = 152, 28
        elif state_count == 181:
            expected_rhs, expected_alg = 152, 29
        else:
            return False
        indices = entry.get("state_indices")
        if (type(state_count) is not int or type(rhs_count) is not int
                or type(alg_count) is not int
                or rhs_count != expected_rhs or alg_count != expected_alg
                or state_count != rhs_count + alg_count
                or not isinstance(indices, list) or len(indices) != 5
                or any(type(index) is not int or index < rhs_count or index >= state_count
                    for index in indices)
                or len(set(indices)) != 5
                or entry.get("unchanged_count") != state_count - 5
                or entry.get("negative_jtot_atol_a_m2") != candidate_atol
                or entry.get("base_atol") != _BASE_ATOL
                or type(entry.get("scale")) not in (int, float)
                or entry["scale"] != 1.0
                or type(entry.get("reference")) not in (int, float)
                or entry["reference"] != 0.0
                or not isinstance(entry.get("run_key"), str) or not entry["run_key"]
                or type(entry.get("model_identity")) is not int
                or not isinstance(entry.get("variable_name"), str) or not entry["variable_name"]
                or not isinstance(entry.get("variable_aliases"), list)
                or not entry["variable_aliases"]
                or entry.get("initial_source") not in ("model.atol", "solver.atol")
                or entry.get("negative_jtot_atol_allow_cv") is not True
                or entry.get("applied_before_solver_setup") is not True
                or not isinstance(entry.get("phase"), str)
                or not entry["phase"]
                or type(entry.get("step_index")) is not int
                or entry["step_index"] != step_index):
            return False
        target_atols = entry.get("model_atol_values_at_state_indices")
        if (not isinstance(target_atols, list) or len(target_atols) != 5
                or any(value != candidate_atol for value in target_atols)):
            return False
        cv_indices = entry.get("cv_current_state_indices")
        cv_atols = entry.get("cv_current_atol_values")
        if (not isinstance(cv_indices, list) or not isinstance(cv_atols, list)
                or not isinstance(entry.get("cv_current_variable_aliases"), list)
                or len(cv_indices) != len(cv_atols)):
            return False
        if state_count == 180 and (cv_indices or cv_atols):
            return False
        if state_count == 180 and entry["cv_current_variable_aliases"]:
            return False
        if state_count == 181 and (
                len(cv_indices) != 1
                or type(cv_indices[0]) is not int
                or cv_indices[0] < rhs_count or cv_indices[0] >= state_count
                or cv_indices[0] in indices
                or cv_atols != [_BASE_ATOL]
                or not entry["cv_current_variable_aliases"]
                or entry.get("cv_current_variable_name") != "Current variable [A]"):
            return False
    return True


def _progress_snapshot(result, current_batch):
    fields = (
        "cell_id", "rpt_cycle", "reference_id", "status", "source_matched",
        "full_rpt_protocol_complete", "anchor_at_0p1c_discharge",
        "material_volume_porosity_candidate", "parameter_truth_available",
        "verdict_emitted", "accepted_batch_count", "completed_step_count",
    )
    snapshot = {key: result[key] for key in fields if key in result}
    if current_batch is not None:
        batch = current_batch.get("batch", {})
        snapshot["current_batch"] = {
            **{
                key: batch[key]
                for key in (
                    "rpt_cycle", "batch_index", "mode_c_rate", "kind",
                    "soc_index", "nominal_soc_target_pct", "reference_id",
                )
                if key in batch
            },
            "status": current_batch.get("status"),
            "accepted_for_continuation": current_batch.get("accepted_for_continuation"),
        }
        if result.get("status") not in {"running", "completed"}:
            snapshot["current_batch_record"] = current_batch
    if result.get("solver_progress") is not None:
        snapshot["solver_progress"] = result["solver_progress"]
    for key in ("failure_message", "failure_traceback"):
        if key in result:
            snapshot[key] = result[key]
    return snapshot


def _positive_charge(steps):
    value = -sum(float(s["discharge_capacity_change_ah"]) for s in steps)
    if not math.isfinite(value) or value <= 0:
        raise ValueError("RPT charge response must be finite and positive")
    return value


def _pulse_records(records, reference, observed):
    """Compute SOC response using the official label convention after full charge."""
    diagnostics = []
    for mode_index, rate in enumerate((.1, .5)):
        points = [r for r in records if r["batch"]["mode_c_rate"] == rate
                  and r["batch"]["kind"] == "pulse_point"]
        if not points:
            continue  # The RPT100 0.1C prefix is conditioned, not simulated.
        full = [r for r in records if r["batch"]["mode_c_rate"] == rate
                and r["batch"]["kind"] == "full_charge"]
        if len(points) != 17 or len(full) != 1:
            raise ValueError("SOC response requires all17 points and the final charge")
        increments = [_positive_charge(r["forward"]["step_results"][:1]) for r in points]
        increments.append(_positive_charge(full[0]["forward"]["step_results"]))
        net = np.cumsum(increments) - np.arange(18) * SOC_PULSE_CHARGE_CORRECTION_AH
        if not np.isfinite(net).all() or net[-1] <= 0:
            raise ValueError("RPT charge-normalized response has invalid net charge")
        soc = np.round(100 * net[:-1] / net[-1], 2)
        if np.any((soc <= 0) | (soc >= 100)):
            raise ValueError("RPT charge-normalized SOC response is outside (0,100)")
        for i, record in enumerate(points):
            batch = record["batch"]
            steps = record["forward"]["step_results"]
            delta = float(steps[1]["end_voltage_v"]) - float(steps[2]["end_voltage_v"])
            if not math.isfinite(delta) or delta <= 0:
                raise ValueError("model pulse voltage drop must be finite and positive")
            source_soc = None
            if observed is not None:
                hit = np.flatnonzero(np.asarray(observed["pulse_rpt_cycles"]) == batch["rpt_cycle"])
                if hit.size == 1:
                    source_soc = float(np.asarray(observed["pulse_actual_soc_targets_pct"])[hit[0], mode_index, i])
            diagnostics.append({
                "alignment_basis": "nominal_reference_voltage", "cell_id": reference["cell_id"],
                "rpt_cycle": batch["rpt_cycle"], "preparation_charge_c_rate": rate,
                "nominal_soc_target_pct": batch["nominal_soc_target_pct"],
                "source_actual_soc_target_pct": source_soc,
                "model_charge_normalized_soc_pct": float(soc[i]),
                "soc_definition_id": "official_v1.0.4_SOC_Data",
                "reference_id": reference["reference_id"],
                "source_reference_voltage_v": float(np.asarray(reference["reference_voltage_v"])[mode_index, i]),
                "official_dcir_extractor_cycle": batch["rpt_cycle"] in (100, 200, 300, 400),
                "full_pulse_sequence_complete": True, "model_dcir_candidate_available": True,
                "v_pre_v": float(steps[1]["end_voltage_v"]),
                "v_pulse_10s_v": float(steps[2]["end_voltage_v"]),
                "resistance_ohm": delta / 7., "source_matched": False,
                "source_sample_time_alignment_verified": False,
                "cross_source_dcir_likelihood_qualified": False,
            })
    return diagnostics


def run_nominal_rpt(
    *, rpt_cycle, reference, starting_solution, starting_state_provenance,
    boundary, handoff, mechanical_lam_increment_mol, full_parameter_values,
    log10_7d_parameters, solver_factory, max_step_duration, var_pts,
    amount_tolerance_mol, volume_tolerance_m3, ec_partial_molar_volume_m3_mol,
    anchor_at_0p1c_discharge=False, positive_current_candidate: bool = False,
    material_volume_porosity_candidate: bool = False,
    negative_jtot_atol_a_m2: float | None = None,
    method_contract=None, observed=None,
    on_accepted_batch=None, on_full_charge_state=None, publish_progress=None,
):
    """Execute every required batch once; only whole success releases a next M.

    Run numerical work on CPUcompute using the supplied cell/RPT identity.
    Accepted batches may be persisted by the callback before proceeding.
    Progress callbacks receive current identity, counters and solver events,
    without cumulative batch/audit history. Failures retain the current batch
    diagnostic and traceback; complete history remains in the returned result.
    Native state and boundary objects are returned only on whole success.
    """
    if type(positive_current_candidate) is not bool:
        raise ValueError("positive_current_candidate must be boolean")
    if type(material_volume_porosity_candidate) is not bool:
        raise ValueError("material_volume_porosity_candidate must be boolean")
    if (negative_jtot_atol_a_m2 is not None
            and (type(negative_jtot_atol_a_m2) not in (float, int)
                 or negative_jtot_atol_a_m2 != _NEGATIVE_JTOT_ATOL_A_M2)):
        raise ValueError("negative_jtot_atol_a_m2 must be the registered 1e-10 candidate or None")
    if negative_jtot_atol_a_m2 is not None and not positive_current_candidate:
        raise ValueError("negative jtot component atol requires the positive-current candidate")
    _require_method(method_contract if method_contract is not None else load_nominal_rpt_method_contract())
    plan = nominal_rpt_batch_plan(rpt_cycle, reference, anchor_at_0p1c_discharge=anchor_at_0p1c_discharge)
    _validate_observed_soc(observed, reference)
    if on_full_charge_state is not None and not callable(on_full_charge_state):
        raise TypeError("on_full_charge_state must be callable")
    cell_id, history_code = reference["cell_id"], reference["protocol_code"]
    _incoming_state(rpt_cycle, anchor_at_0p1c_discharge, starting_solution,
                    starting_state_provenance, cell_id=cell_id, history_code=history_code)
    result = {
        "cell_id": cell_id, "rpt_cycle": rpt_cycle, "reference_id": reference["reference_id"],
        "status": "running", "source_matched": False, "full_rpt_protocol_complete": False,
        "controller_stop_event_verified": False, "source_sample_time_alignment_verified": False,
        "parameter_truth_available": False, "verdict_emitted": False,
        "anchor_at_0p1c_discharge": anchor_at_0p1c_discharge,
        "material_volume_porosity_candidate": material_volume_porosity_candidate,
        "batches": [], "accepted_batch_count": 0, "completed_step_count": 0,
        "completed_model_time_s": 0.0,
        "continuation_state_provenance": None, "pulse_diagnostics": [],
        "capacity_observation_record": None,
        "solver_progress": None,
    }
    if negative_jtot_atol_a_m2 is not None:
        result.update(
            negative_jtot_atol_a_m2=negative_jtot_atol_a_m2,
            base_atol=_BASE_ATOL,
            negative_jtot_atol_audit=[],
        )
    current_batch = None
    def publish(payload):
        if publish_progress is not None:
            publish_progress(_progress_snapshot(payload, current_batch))
    state, provenance, lam = starting_solution, dict(starting_state_provenance), mechanical_lam_increment_mol
    publish(result)
    with corrected_spatial_averages():
        if state is None:
            initial_handoff_kwargs = dict(
                full_parameter_values=full_parameter_values, log10_7d_parameters=log10_7d_parameters,
                solver_factory=solver_factory, max_step_duration=max_step_duration, var_pts=var_pts,
                boundary=boundary, amount_tolerance_mol=amount_tolerance_mol,
                volume_tolerance_m3=volume_tolerance_m3,
            )
            if positive_current_candidate:
                initial_handoff_kwargs["positive_current_candidate"] = True
            if material_volume_porosity_candidate:
                initial_handoff_kwargs["material_volume_porosity_candidate"] = True
            handoff = _initial_handoff(**initial_handoff_kwargs)
        for batch in plan["batches"]:
            result["solver_progress"] = None
            attempt = {"batch": batch, "status": "running", "accepted_for_continuation": False}
            result["batches"].append(attempt)
            current_batch = attempt
            publish(result)
            runner = None

            def publish_jtot_atol_audit():
                if negative_jtot_atol_a_m2 is None:
                    return
                audit = getattr(runner, "negative_jtot_atol_audit", None)
                if not isinstance(audit, list):
                    audit = []
                attempt["negative_jtot_atol_audit"] = list(audit)
                result["negative_jtot_atol_audit"] = [
                    entry
                    for item in result["batches"]
                    for entry in item.get("negative_jtot_atol_audit", [])
                ]
                json.dumps(result["negative_jtot_atol_audit"], allow_nan=False)

            try:
                def solver_progress(event):
                    publish_jtot_atol_audit()
                    result["solver_progress"] = {
                        **event, "rpt_cycle": rpt_cycle, "batch_index": batch["batch_index"],
                    }
                    publish(result)

                runner_kwargs = dict(
                    full_parameter_values=full_parameter_values, log10_7d_parameters=log10_7d_parameters,
                    handoff=handoff, solver=solver_factory(), amount_tolerance_mol=amount_tolerance_mol,
                    volume_tolerance_m3=volume_tolerance_m3, max_step_duration=max_step_duration,
                    var_pts=var_pts, progress_callback=solver_progress,
                )
                if positive_current_candidate:
                    runner_kwargs["positive_current_candidate"] = True
                if material_volume_porosity_candidate:
                    runner_kwargs["material_volume_porosity_candidate"] = True
                if negative_jtot_atol_a_m2 is not None:
                    runner_kwargs["negative_jtot_atol_a_m2"] = negative_jtot_atol_a_m2
                    runner_kwargs["negative_jtot_atol_allow_cv"] = True
                runner = JouleMj1WettedDomainForward(**runner_kwargs)
                kwargs = dict(starting_solution=state, starting_state_provenance=provenance,
                              boundary=boundary, mechanical_lam_increment_mol=lam,
                              ec_partial_molar_volume_m3_mol=ec_partial_molar_volume_m3_mol)
                coupled = (runner.run_coupled_rpt100_anchor(batch=batch, **kwargs) if state is None
                           else runner.run_coupled_rpt_batch(batch=batch, **kwargs))
                publish_jtot_atol_audit()
                solved = coupled.pop("forward")
                record = {k: asdict(v) if hasattr(v, "__dataclass_fields__") else v for k, v in coupled.items()}
                if negative_jtot_atol_a_m2 is not None:
                    audit = getattr(runner, "negative_jtot_atol_audit", None)
                    record["negative_jtot_atol_audit"] = list(audit) if isinstance(audit, list) else []
                record["forward"] = {k: v for k, v in solved.items() if k not in ("continuation_solution", "final_state")}
                record["batch"] = batch
                attempt.clear()
                attempt.update(record)
                publish_jtot_atol_audit()
                if not record["accepted_for_continuation"]:
                    result["status"] = record["status"]
                    publish(result)
                    return result
                if (negative_jtot_atol_a_m2 is not None
                        and not _negative_jtot_atol_audit_matches_batch(
                            record.get("negative_jtot_atol_audit"), batch,
                            negative_jtot_atol_a_m2)):
                    record["source_coupled_acceptance"] = True
                    record["accepted_for_continuation"] = False
                    record["status"] = "rpt_jtot_atol_audit_rejected"
                    attempt.clear()
                    attempt.update(record)
                    raise ValueError(
                        "RPT batch jtot-atol audit must cover every step with the registered dynamic mapping"
                    )
                if (record["status"] != "completed" or not record["boundary_update"]["accepted"]
                        or not record["dryout_observables"]["physical_state_valid"]
                        or not math.isfinite(record["whole_cell_lithium_balance_residual_mol"])
                        or abs(record["whole_cell_lithium_balance_residual_mol"]) > amount_tolerance_mol):
                    raise ValueError("RPT batch returned inconsistent coupled acceptance")
                if (solved.get("status") != "completed" or solved.get("cell_id") != cell_id
                        or solved.get("cycle_number") != rpt_cycle
                        or solved.get("phase") != "rpt_protocol_batch"
                        or solved.get("protocol_code") != history_code):
                    raise ValueError("RPT batch returned inconsistent forward identity")
                _validate_rpt_batch_record(record, solved, rpt_cycle, cell_id=cell_id, history_code=history_code)
                result["accepted_batch_count"] += 1
                result["completed_step_count"] += solved["completed_event_count"]
                if on_accepted_batch is not None:
                    on_accepted_batch(attempt, solved)
                state = solved["continuation_solution"].last_state
                cache_physical_state(state)
                boundary, handoff = rebuild_boundary_and_handoff(record)
                lam = record["mechanical_lam_increment_mol"]
                provenance = dict(solved["continuation_state_provenance"])
                step_seconds = sum(
                    float(step["end_time_s"]) - float(step["start_time_s"])
                    for step in solved["step_results"]
                )
                result["completed_model_time_s"] += step_seconds
                if (
                    on_full_charge_state is not None
                    and batch["kind"] == "full_charge"
                    and batch["mode_c_rate"] == 0.1
                ):
                    checkpoint_provenance = dict(provenance)
                    checkpoint_provenance["batch_completed_event"] = checkpoint_provenance.get(
                        "completed_event"
                    )
                    checkpoint_provenance["completed_event"] = (
                        f"rpt{rpt_cycle}_full_charge_after_soc_pulses"
                    )
                    checkpoint_provenance["material_volume_porosity_candidate"] = bool(
                        material_volume_porosity_candidate
                    )
                    checkpoint_provenance["positive_current_candidate"] = bool(
                        positive_current_candidate
                    )
                    on_full_charge_state({
                        "rpt_cycle": rpt_cycle,
                        "cell_id": cell_id,
                        "batch": dict(batch),
                        "solution": state,
                        "boundary": boundary,
                        "handoff": handoff,
                        "mechanical_lam_increment_mol": lam,
                        "provenance": checkpoint_provenance,
                        "model_time_s": result["completed_model_time_s"],
                        "seven_d_log10_values": tuple(
                            float(value) for value in log10_7d_parameters
                        ),
                        "sei_reference_thickness_m": float(
                            full_parameter_values["Initial SEI thickness [m]"]
                        ),
                    })
                if batch["kind"] == "full_discharge" and batch["mode_c_rate"] == .1:
                    result["capacity_observation_record"] = attempt
                publish(result)
            except Exception as exc:
                publish_jtot_atol_audit()
                result.update(status="rpt_execution_error", failure_message=f"{type(exc).__name__}: {exc}",
                              failure_traceback=traceback.format_exc())
                publish(result)
                return result
        try:
            result["pulse_diagnostics"] = _pulse_records(result["batches"], reference, observed)
            if result["completed_step_count"] != plan["step_count"]:
                raise ValueError("RPT required named step count differs")
        except Exception as exc:
            result.update(status="rpt_diagnostic_rejected", failure_message=f"{type(exc).__name__}: {exc}",
                          failure_traceback=traceback.format_exc())
            publish(result)
            return result
    completion = {
        "cell_id": cell_id, "completed_cycle": rpt_cycle, "rpt_cycle": rpt_cycle,
        "completed_event": f"rpt{rpt_cycle}_two_mode_protocol_complete",
        "full_rpt_protocol_complete": True, "completed_mode_rates": [.1, .5],
        "next_m_cycle": rpt_cycle + 1 if rpt_cycle < 500 else None,
        "state_kind": "pybamm_solution", "protocol_code": history_code,
        "reference_id": reference["reference_id"], "source_matched": False,
        "expected_step_count": plan["step_count"], "completed_step_count": result["completed_step_count"],
        "expected_batch_count": plan["batch_count"], "completed_batch_count": result["accepted_batch_count"],
        "conditioned_prefix_not_simulated": anchor_at_0p1c_discharge,
        "scope": f"conditioned_rpt{rpt_cycle}_tail" if anchor_at_0p1c_discharge else "full_nominal_rpt",
        "source": "joule_mj1_rpt.run_nominal_rpt",
        "material_volume_porosity_candidate": material_volume_porosity_candidate,
    }
    result.update(status="completed", full_rpt_protocol_complete=True,
                  continuation_state_provenance=completion, continuation_solution=state,
                  final_boundary=boundary, final_handoff=handoff, mechanical_lam_increment_mol=lam)
    publish(result)
    return result


# Compatibility entry; all cells share the implementation above.
run_cell_1_nominal_rpt = run_nominal_rpt
