"""Same-process orchestration of cell 1's nominal RPT/M trajectory.

This module only sequences the registered single-RPT and single-M accepted
forward calls. It does not build/select a candidate, infer hidden states, grant
a compute budget, or alter the protocol or solver configuration.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, is_dataclass
import math
from numbers import Real
import traceback
from typing import Any

import numpy as np

from degradation.joule_mj1_7d_forward import (
    M_CYCLE_COMPLETE_EVENT,
    PROTOCOL_CODE,
    PYBAMM_SOLUTION_STATE_KIND,
    RPT100_EFFECTIVE_FULL_CHARGE_EVENT,
)
from degradation.joule_mj1_checkpoint import rebuild_boundary_and_handoff
from degradation.joule_mj1_rpt import run_cell_1_nominal_rpt
from degradation.joule_mj1_spatial_average import corrected_spatial_averages
from degradation.joule_mj1_state_transfer import cache_physical_state
from degradation.joule_mj1_wetted_domain_forward import JouleMj1WettedDomainForward
from degradation.joule_mj1_wetted_domain_boundary import AccessibleDomainBoundary
from degradation.joule_mj1_protocol import cell_1_stage_list, cycle_step_list
from degradation.li2025_7d_parameters import PARAMETER_ORDER


_NATIVE_KEYS = frozenset(("continuation_solution", "final_state", "final_boundary", "final_handoff"))


def _freeze_log10_7d(values: Sequence[float] | Mapping[str, float]) -> tuple[float, ...]:
    if isinstance(values, Mapping):
        if set(values) != set(PARAMETER_ORDER):
            raise ValueError("log10_7d_parameters must use the registered seven parameter names")
        raw = [values[name] for name in PARAMETER_ORDER]
    else:
        if isinstance(values, (str, bytes)):
            raise ValueError("log10_7d_parameters must be a seven-coordinate sequence")
        try:
            raw = list(values)
        except TypeError as exc:
            raise ValueError("log10_7d_parameters must be a seven-coordinate sequence") from exc
    if len(raw) != 7 or any(isinstance(value, bool) or not isinstance(value, Real) for value in raw):
        raise ValueError("log10_7d_parameters must contain exactly seven real coordinates")
    frozen = tuple(float(value) for value in raw)
    if not all(math.isfinite(value) for value in frozen):
        raise ValueError("log10_7d_parameters must be finite")
    return frozen


def _public_value(value: Any) -> Any:
    """Convert evidence to a native-state-free JSON-compatible view."""
    if is_dataclass(value):
        return _public_value(asdict(value))
    if isinstance(value, Mapping):
        return {
            str(key): _public_value(item)
            for key, item in value.items()
            if key not in _NATIVE_KEYS
        }
    if isinstance(value, (tuple, list)):
        return [_public_value(item) for item in value]
    if isinstance(value, np.ndarray):
        return _public_value(value.tolist())
    if isinstance(value, np.generic):
        return _public_value(value.item())
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def _last_state(solution: Any) -> Any:
    if solution is None:
        raise ValueError("accepted forward result has no continuation solution")
    return getattr(solution, "last_state", solution)


def _rpt_is_complete(result: Mapping[str, Any], rpt_cycle: int, reference_id: str) -> bool:
    batches, steps = (20, 74) if rpt_cycle == 100 else (38, 144)
    provenance = result.get("continuation_state_provenance")
    expected_next = rpt_cycle + 1 if rpt_cycle < 500 else None
    return bool(
        result.get("status") == "completed"
        and result.get("cell_id") == 1
        and result.get("rpt_cycle") == rpt_cycle
        and result.get("reference_id") == reference_id
        and result.get("full_rpt_protocol_complete") is True
        and result.get("accepted_batch_count") == batches
        and result.get("completed_step_count") == steps
        and result.get("continuation_solution") is not None
        and result.get("final_boundary") is not None
        and result.get("final_handoff") is not None
        and isinstance(provenance, Mapping)
        and provenance.get("cell_id") == 1
        and provenance.get("completed_cycle") == rpt_cycle
        and provenance.get("rpt_cycle") == rpt_cycle
        and provenance.get("reference_id") == reference_id
        and provenance.get("completed_event") == f"rpt{rpt_cycle}_two_mode_protocol_complete"
        and provenance.get("full_rpt_protocol_complete") is True
        and provenance.get("completed_mode_rates") == [0.1, 0.5]
        and provenance.get("expected_batch_count") == batches
        and provenance.get("completed_batch_count") == batches
        and provenance.get("expected_step_count") == steps
        and provenance.get("completed_step_count") == steps
        and "next_m_cycle" in provenance
        and provenance.get("next_m_cycle") == expected_next
        and provenance.get("conditioned_prefix_not_simulated") is (rpt_cycle == 100)
        and provenance.get("scope") == (
            "conditioned_rpt100_tail" if rpt_cycle == 100 else "full_nominal_rpt"
        )
        and provenance.get("protocol_code") == PROTOCOL_CODE
        and provenance.get("state_kind") == PYBAMM_SOLUTION_STATE_KIND
        and provenance.get("source_matched") is False
        and isinstance(provenance.get("source"), str)
        and bool(provenance["source"].strip())
        and result.get("source_matched") is False
    )


def _m_cycle_is_accepted(
    result: Mapping[str, Any], cycle_number: int, amount_tolerance_mol: float,
) -> bool:
    forward = result.get("forward")
    if not isinstance(forward, Mapping):
        return False
    provenance = forward.get("continuation_state_provenance")
    boundary_update = result.get("boundary_update")
    observables = result.get("dryout_observables")
    residual = result.get("whole_cell_lithium_balance_residual_mol")
    if is_dataclass(boundary_update):
        boundary_update = asdict(boundary_update)
    expected_phases = [step["phase"] for step in cycle_step_list("M")]
    step_results = forward.get("step_results")
    return bool(
        result.get("status") == "completed"
        and result.get("accepted_for_continuation") is True
        and isinstance(boundary_update, Mapping)
        and boundary_update.get("accepted") is True
        and forward.get("status") == "completed"
        and forward.get("cell_id") == 1
        and forward.get("cycle_number") == cycle_number
        and forward.get("phase") == "ageing_cycle"
        and forward.get("protocol_code") == "M"
        and forward.get("completed_event_count") == len(expected_phases)
        and forward.get("all_named_events_completed") is True
        and isinstance(step_results, list)
        and [step.get("phase") for step in step_results if isinstance(step, Mapping)] == expected_phases
        and len(step_results) == len(expected_phases)
        and all(step.get("event_completed") is True for step in step_results if isinstance(step, Mapping))
        and forward.get("continuation_solution") is not None
        and isinstance(provenance, Mapping)
        and provenance.get("cell_id") == 1
        and provenance.get("completed_cycle") == cycle_number
        and provenance.get("completed_event") == M_CYCLE_COMPLETE_EVENT
        and provenance.get("protocol_code") == "M"
        and provenance.get("state_kind") == PYBAMM_SOLUTION_STATE_KIND
        and isinstance(provenance.get("source"), str)
        and bool(provenance["source"].strip())
        and isinstance(observables, Mapping)
        and observables.get("physical_state_valid") is True
        and isinstance(residual, Real)
        and math.isfinite(float(residual))
        and abs(float(residual)) <= amount_tolerance_mol
        and isinstance(result.get("mechanical_lam_increment_mol"), Real)
        and math.isfinite(float(result["mechanical_lam_increment_mol"]))
        and float(result["mechanical_lam_increment_mol"]) >= 0
    )


def run_cell_1_nominal_trajectory(
    *,
    reference: Mapping[str, Any],
    starting_state_provenance: Mapping[str, Any],
    boundary: AccessibleDomainBoundary,
    mechanical_lam_increment_mol: float,
    full_parameter_values: Any,
    log10_7d_parameters: Sequence[float] | Mapping[str, float],
    solver_factory: Callable[[], Any],
    max_step_duration: str | float,
    var_pts: Mapping[str, int],
    amount_tolerance_mol: float,
    volume_tolerance_m3: float,
    ec_partial_molar_volume_m3_mol: float,
    method_contract: Mapping[str, Any] | None = None,
    observed: Mapping[str, Any] | None = None,
    end_cycle: int = 500,
    on_accepted_step: Callable[[Mapping[str, Any], Any], None] | None = None,
    publish_progress: Callable[[Mapping[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Run RPT100's conditional tail through one requested DMMMM endpoint.

    M cycles and RPTs use the existing physical entry points. Cell-1 stage
    metadata determines where each full RPT follows its M block. The initial
    11D/7D candidate, effective RPT100 hidden state, solver, mesh and balance
    tolerances are supplied by the caller and remain fixed for this call.

    A failed RPT/M cycle stops the schedule. Its result contains accepted and
    rejected evidence only; a native continuation state is returned only when
    the requested endpoint completed successfully. Callbacks may persist an
    accepted native state, but they do not authorize a numerical run.
    """
    if isinstance(end_cycle, bool) or not isinstance(end_cycle, int) or not 101 <= end_cycle <= 500:
        raise ValueError("end_cycle must be an integer from 101 through 500")
    if not isinstance(starting_state_provenance, Mapping):
        raise TypeError("explicit RPT100 effective-state provenance is required")
    if full_parameter_values is None:
        raise TypeError("the caller must supply one fixed 11D/7D full parameter candidate")
    if not callable(solver_factory):
        raise TypeError("solver_factory must be callable")
    if (isinstance(mechanical_lam_increment_mol, bool)
            or not isinstance(mechanical_lam_increment_mol, Real)
            or not math.isfinite(float(mechanical_lam_increment_mol))
            or float(mechanical_lam_increment_mol) < 0):
        raise ValueError("mechanical_lam_increment_mol must be finite and nonnegative")
    if on_accepted_step is not None and not callable(on_accepted_step):
        raise TypeError("on_accepted_step must be callable")
    if publish_progress is not None and not callable(publish_progress):
        raise TypeError("publish_progress must be callable")
    seven_d = _freeze_log10_7d(log10_7d_parameters)
    schedule = cell_1_stage_list(start_cycle=101, end_cycle=end_cycle)
    if not schedule or any(block["protocol_code"] != "M" for block in schedule):
        raise RuntimeError("cell-1 post-RPT100 schedule must contain nominal M cycles")

    result: dict[str, Any] = {
        "status": "running",
        "cell_id": 1,
        "protocol_code": PROTOCOL_CODE,
        "start_event": RPT100_EFFECTIVE_FULL_CHARGE_EVENT,
        "starting_state_provenance": _public_value(starting_state_provenance),
        "end_cycle": end_cycle,
        "seven_d_log10_parameters": list(seven_d),
        "steps": [],
        "attempted_m_cycle_count": 0,
        "accepted_m_cycle_count": 0,
        "attempted_rpt_cycle_count": 0,
        "completed_rpt_cycle_count": 0,
        "completed_through_cycle": None,
        "parameter_truth_available": False,
        "source_matched": False,
        "verdict_emitted": False,
        "model_time_semantics": "nominal_model_time_not_measured_source_time",
        "full_cell_1_trajectory_complete": False,
    }
    boundary_now, handoff_now = boundary, None
    lam_now = float(mechanical_lam_increment_mol)
    provenance_now = dict(starting_state_provenance)
    state_now = None

    def publish(event: Mapping[str, Any]) -> None:
        if publish_progress is not None:
            publish_progress(_public_value(event))

    def accepted_callback(kind: str, cycle: int, record: Mapping[str, Any], solved: Mapping[str, Any]) -> None:
        if on_accepted_step is None:
            return
        callback_state = _last_state(solved.get("continuation_solution"))
        on_accepted_step(
            {
                "kind": kind,
                "cycle": cycle,
                "record": _public_value(record),
                "source_matched": False,
            },
            callback_state,
        )

    def run_rpt(rpt_cycle: int, *, anchor: bool) -> bool:
        nonlocal boundary_now, handoff_now, lam_now, provenance_now, state_now
        step: dict[str, Any] = {
            "kind": "rpt",
            "rpt_cycle": rpt_cycle,
            "status": "running",
            "accepted_for_continuation": False,
            "anchor_at_0p1c_discharge": anchor,
        }
        result["steps"].append(step)
        result["attempted_rpt_cycle_count"] += 1

        def batch_progress(payload: Mapping[str, Any]) -> None:
            publish({"event": "rpt_progress", "rpt_cycle": rpt_cycle, "payload": payload})

        def accepted_batch(record: Mapping[str, Any], solved: Mapping[str, Any]) -> None:
            accepted_callback("rpt_batch", rpt_cycle, record, solved)

        try:
            publish({"event": "rpt_started", "rpt_cycle": rpt_cycle, "anchor": anchor})
            rpt = run_cell_1_nominal_rpt(
                rpt_cycle=rpt_cycle,
                reference=reference,
                starting_solution=None if anchor else state_now,
                starting_state_provenance=provenance_now,
                boundary=boundary_now,
                handoff=handoff_now,
                mechanical_lam_increment_mol=lam_now,
                full_parameter_values=full_parameter_values,
                log10_7d_parameters=seven_d,
                solver_factory=solver_factory,
                max_step_duration=max_step_duration,
                var_pts=var_pts,
                amount_tolerance_mol=amount_tolerance_mol,
                volume_tolerance_m3=volume_tolerance_m3,
                ec_partial_molar_volume_m3_mol=ec_partial_molar_volume_m3_mol,
                anchor_at_0p1c_discharge=anchor,
                method_contract=method_contract,
                observed=observed,
                on_accepted_batch=accepted_batch,
                publish_progress=batch_progress,
            )
        except Exception as exc:
            step["status"] = "execution_error"
            step["exception"] = f"{type(exc).__name__}: {exc}"
            step["traceback"] = traceback.format_exc()
            result["status"] = "execution_error"
            result["failure"] = {
                "kind": "rpt",
                "rpt_cycle": rpt_cycle,
                "status": "execution_error",
                "traceback": step["traceback"],
            }
            publish({
                "event": "rpt_execution_error",
                "rpt_cycle": rpt_cycle,
                "exception": step["exception"],
                "traceback": step["traceback"],
            })
            return False
        step["record"] = _public_value(rpt)
        step["status"] = rpt.get("status", "missing_status")
        step["accepted_for_continuation"] = _rpt_is_complete(
            rpt, rpt_cycle, str(reference.get("reference_id", "")),
        )
        if not step["accepted_for_continuation"]:
            result["status"] = "stopped_at_rpt_failure"
            result["failure"] = {
                "kind": "rpt",
                "rpt_cycle": rpt_cycle,
                "status": step["status"],
            }
            publish({"event": "rpt_stopped", "rpt_cycle": rpt_cycle, "status": step["status"]})
            return False

        state_now = _last_state(rpt["continuation_solution"])
        boundary_now = rpt["final_boundary"]
        handoff_now = rpt["final_handoff"]
        lam_now = float(rpt["mechanical_lam_increment_mol"])
        provenance_now = dict(rpt["continuation_state_provenance"])
        result["completed_rpt_cycle_count"] += 1
        result["completed_through_cycle"] = rpt_cycle
        accepted_callback("rpt_complete", rpt_cycle, rpt, {"continuation_solution": state_now})
        publish({"event": "rpt_completed", "rpt_cycle": rpt_cycle})
        return True

    try:
        # RPT100's already registered effective 0.1C discharge start is the
        # conditional anchor; its unobserved preceding RPT prefix is not made up.
        with corrected_spatial_averages():
            if not run_rpt(100, anchor=True):
                return result

            for block in schedule:
                first, last = block["first_cycle"], block["last_cycle"]
                for cycle_number in range(first, last + 1):
                    step = {
                        "kind": "m_cycle",
                        "cycle_number": cycle_number,
                        "status": "running",
                        "accepted_for_continuation": False,
                    }
                    result["steps"].append(step)
                    result["attempted_m_cycle_count"] += 1
                    publish({"event": "m_cycle_started", "cycle_number": cycle_number})
                    try:
                        def m_progress(payload):
                            publish({"event": "m_cycle_progress", "cycle_number": cycle_number, "payload": payload})

                        runner = JouleMj1WettedDomainForward(
                            full_parameter_values=full_parameter_values,
                            log10_7d_parameters=seven_d,
                            solver=solver_factory(),
                            handoff=handoff_now,
                            amount_tolerance_mol=amount_tolerance_mol,
                            volume_tolerance_m3=volume_tolerance_m3,
                            max_step_duration=max_step_duration,
                            var_pts=var_pts,
                            progress_callback=m_progress,
                        )
                        coupled = runner.run_coupled_m_cycle(
                            cycle_number=cycle_number,
                            starting_solution=state_now,
                            starting_state_provenance=dict(provenance_now),
                            boundary=boundary_now,
                            mechanical_lam_increment_mol=lam_now,
                            ec_partial_molar_volume_m3_mol=ec_partial_molar_volume_m3_mol,
                        )
                        step["record"] = _public_value(coupled)
                        step["status"] = coupled.get("status", "missing_status")
                        step["accepted_for_continuation"] = _m_cycle_is_accepted(
                            coupled, cycle_number, amount_tolerance_mol,
                        )
                        if not step["accepted_for_continuation"]:
                            result["status"] = "stopped_at_m_cycle_failure"
                            result["failure"] = {
                                "kind": "m_cycle",
                                "cycle_number": cycle_number,
                                "status": step["status"],
                            }
                            publish({
                                "event": "m_cycle_stopped",
                                "cycle_number": cycle_number,
                                "status": step["status"],
                            })
                            return result

                        solved = coupled["forward"]
                        next_state = _last_state(solved["continuation_solution"])
                        rebuild_record = dict(coupled)
                        if is_dataclass(rebuild_record.get("boundary_update")):
                            rebuild_record["boundary_update"] = asdict(rebuild_record["boundary_update"])
                        next_boundary, next_handoff = rebuild_boundary_and_handoff(rebuild_record)
                        cache_physical_state(next_state)
                        state_now = next_state
                        boundary_now, handoff_now = next_boundary, next_handoff
                        lam_now = float(coupled["mechanical_lam_increment_mol"])
                        provenance_now = dict(solved["continuation_state_provenance"])
                        result["accepted_m_cycle_count"] += 1
                        result["completed_through_cycle"] = cycle_number
                        accepted_callback("m_cycle", cycle_number, coupled, solved)
                        publish({"event": "m_cycle_completed", "cycle_number": cycle_number})
                    except Exception as exc:
                        step["status"] = "execution_error"
                        step["exception"] = f"{type(exc).__name__}: {exc}"
                        step["traceback"] = traceback.format_exc()
                        result["status"] = "execution_error"
                        result["failure"] = {
                            "kind": "m_cycle",
                            "cycle_number": cycle_number,
                            "status": "execution_error",
                            "traceback": step["traceback"],
                        }
                        publish({
                            "event": "m_cycle_execution_error",
                            "cycle_number": cycle_number,
                            "exception": step["exception"],
                        })
                        return result

                rpt_after_cycle = block.get("rpt_after_cycle")
                if rpt_after_cycle is not None:
                    if rpt_after_cycle != last:
                        raise ValueError("cell-1 RPT boundary must follow the completed M block")
                    if not run_rpt(rpt_after_cycle, anchor=False):
                        return result

        result["status"] = "completed"
        result["full_cell_1_trajectory_complete"] = (
            end_cycle == 500
            and result["completed_through_cycle"] == 500
            and result["steps"][-1].get("kind") == "rpt"
            and result["steps"][-1].get("rpt_cycle") == 500
            and result["steps"][-1].get("accepted_for_continuation") is True
        )
        result.update(
            continuation_solution=state_now,
            final_boundary=boundary_now,
            final_handoff=handoff_now,
            mechanical_lam_increment_mol=lam_now,
            continuation_state_provenance=provenance_now,
        )
        publish({
            "event": "trajectory_completed",
            "completed_through_cycle": result["completed_through_cycle"],
            "full_cell_1_trajectory_complete": result["full_cell_1_trajectory_complete"],
        })
        return result
    except Exception as exc:
        for key in _NATIVE_KEYS | {"continuation_state_provenance", "mechanical_lam_increment_mol"}:
            result.pop(key, None)
        result["status"] = "execution_error"
        result["full_cell_1_trajectory_complete"] = False
        result["exception"] = f"{type(exc).__name__}: {exc}"
        result["traceback"] = traceback.format_exc()
        result["failure"] = {
            "kind": "trajectory",
            "status": "execution_error",
            "traceback": result["traceback"],
        }
        if publish_progress is not None:
            try:
                publish({
                    "event": "trajectory_execution_error",
                    "exception": result["exception"],
                    "traceback": result["traceback"],
                })
            except Exception:
                pass
        return result
