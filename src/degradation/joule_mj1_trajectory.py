"""Same-process orchestration of a cell's nominal RPT/ageing trajectory.

This module only sequences the registered single-RPT and single-M accepted
forward calls. It does not build/select a candidate, infer hidden states, grant
a compute budget, or alter the protocol or solver configuration.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, is_dataclass
import json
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
from degradation.joule_mj1_rpt import (
    _BASE_ATOL,
    _NEGATIVE_JTOT_ATOL_A_M2,
    _negative_jtot_atol_audit_matches_batch,
    run_cell_1_nominal_rpt,
)
from degradation.joule_mj1_spatial_average import corrected_spatial_averages
from degradation.joule_mj1_state_transfer import cache_physical_state
from degradation.joule_mj1_wetted_domain_forward import (
    _CV_CURRENT_VARIABLE,
    _NEGATIVE_JTOT_VARIABLE,
    JouleMj1WettedDomainForward,
)
from degradation.joule_mj1_wetted_domain_boundary import AccessibleDomainBoundary
from degradation.joule_mj1_protocol import (
    cell_stage_list,
    cycle_step_list,
    nominal_rpt_batch_plan,
)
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


def _rpt_is_complete(
    result: Mapping[str, Any], rpt_cycle: int, reference_id: str,
    *, material_volume_porosity_candidate: bool = False,
    cell_id: int = 1, history_code: str = PROTOCOL_CODE,
    anchor_at_0p1c_discharge: bool | None = None,
) -> bool:
    anchor = rpt_cycle == 100 if anchor_at_0p1c_discharge is None else anchor_at_0p1c_discharge
    batches, steps = (20, 74) if anchor else (38, 144)
    provenance = result.get("continuation_state_provenance")
    expected_next = rpt_cycle + 1 if rpt_cycle < 500 else None
    return bool(
        result.get("status") == "completed"
        and result.get("cell_id") == cell_id
        and result.get("rpt_cycle") == rpt_cycle
        and result.get("reference_id") == reference_id
        and result.get("full_rpt_protocol_complete") is True
        and result.get("accepted_batch_count") == batches
        and result.get("completed_step_count") == steps
        and result.get("continuation_solution") is not None
        and result.get("final_boundary") is not None
        and result.get("final_handoff") is not None
        and isinstance(provenance, Mapping)
        and provenance.get("cell_id") == cell_id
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
        and provenance.get("conditioned_prefix_not_simulated") is anchor
        and provenance.get("scope") == (
            f"conditioned_rpt{rpt_cycle}_tail" if anchor else "full_nominal_rpt"
        )
        and provenance.get("protocol_code") == history_code
        and provenance.get("state_kind") == PYBAMM_SOLUTION_STATE_KIND
        and provenance.get("source_matched") is False
        and isinstance(provenance.get("source"), str)
        and bool(provenance["source"].strip())
        and result.get("source_matched") is False
        and (
            not material_volume_porosity_candidate
            or (
                _material_candidate_identity_matches(result, True)
                and _material_candidate_identity_matches(provenance, True)
            )
        )
    )


def _material_candidate_identity_matches(
    value: Any, expected: bool, *, allow_missing: bool = False,
) -> bool:
    if not isinstance(value, Mapping):
        return False
    if "material_volume_porosity_candidate" not in value:
        return allow_missing and not expected
    return type(value["material_volume_porosity_candidate"]) is bool and (
        value["material_volume_porosity_candidate"] is expected
    )


def _m_cycle_is_accepted(
    result: Mapping[str, Any], cycle_number: int, amount_tolerance_mol: float,
    material_volume_porosity_candidate: bool = False,
    *, cell_id: int = 1, protocol_code: str = "M",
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
    if not _material_candidate_identity_matches(
        forward, material_volume_porosity_candidate, allow_missing=True,
    ) or not _material_candidate_identity_matches(
        provenance, material_volume_porosity_candidate, allow_missing=True,
    ):
        return False
    expected_phases = [step["phase"] for step in cycle_step_list(protocol_code)]
    step_results = forward.get("step_results")
    return bool(
        result.get("status") == "completed"
        and result.get("accepted_for_continuation") is True
        and isinstance(boundary_update, Mapping)
        and boundary_update.get("accepted") is True
        and forward.get("status") == "completed"
        and forward.get("cell_id") == cell_id
        and forward.get("cycle_number") == cycle_number
        and forward.get("phase") == "ageing_cycle"
        and forward.get("protocol_code") == protocol_code
        and forward.get("completed_event_count") == len(expected_phases)
        and forward.get("all_named_events_completed") is True
        and isinstance(step_results, list)
        and [step.get("phase") for step in step_results if isinstance(step, Mapping)] == expected_phases
        and len(step_results) == len(expected_phases)
        and all(step.get("event_completed") is True for step in step_results if isinstance(step, Mapping))
        and forward.get("continuation_solution") is not None
        and isinstance(provenance, Mapping)
        and provenance.get("cell_id") == cell_id
        and provenance.get("completed_cycle") == cycle_number
        and provenance.get("completed_event") == M_CYCLE_COMPLETE_EVENT
        and provenance.get("protocol_code") == protocol_code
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


def _m101_provenance_is_accepted(
    value: Any, *, material_volume_porosity_candidate: bool = False,
) -> bool:
    return bool(
        isinstance(value, Mapping)
        and value.get("cell_id") == 1
        and value.get("completed_cycle") == 101
        and value.get("completed_event") == M_CYCLE_COMPLETE_EVENT
        and value.get("protocol_code") == "M"
        and value.get("state_kind") == PYBAMM_SOLUTION_STATE_KIND
        and isinstance(value.get("source"), str)
        and bool(value["source"].strip())
        and _material_candidate_identity_matches(
            value, material_volume_porosity_candidate, allow_missing=True,
        )
    )


def _component_atol_audit_matches_steps(
    audit: Any, steps: Sequence[Mapping[str, Any]], candidate_atol: float,
) -> bool:
    if not _negative_jtot_atol_audit_matches_batch(
        audit, {"steps": list(steps)}, candidate_atol,
    ):
        return False
    for step, entry in zip(steps, audit):
        phase = step.get("phase")
        is_cv = step.get("control") == "CV"
        expected_state_count = 181 if is_cv else 180
        if (
            entry.get("phase") != phase
            or entry.get("state_count") != expected_state_count
            or entry.get("variable_name") != _NEGATIVE_JTOT_VARIABLE
            or entry.get("scale") != 1.0
            or entry.get("reference") != 0.0
            or entry.get("model_atol_values_at_state_indices") != [candidate_atol] * 5
        ):
            return False
        if is_cv:
            if (
                not isinstance(entry.get("cv_current_state_indices"), list)
                or len(entry["cv_current_state_indices"]) != 1
                or entry.get("cv_current_variable_name") != _CV_CURRENT_VARIABLE
                or entry.get("cv_current_atol_values") != [_BASE_ATOL]
            ):
                return False
        elif (
            entry.get("cv_current_state_indices") != []
            or entry.get("cv_current_atol_values") != []
        ):
            return False
    return True


def _volume_boundary_audit_is_accepted(
    boundary_update: Any, volume_tolerance_m3: float,
) -> bool:
    if is_dataclass(boundary_update):
        boundary_update = asdict(boundary_update)
    if not isinstance(boundary_update, Mapping) or boundary_update.get("accepted") is not True:
        return False
    if (
        not isinstance(boundary_update.get("state"), Mapping)
        or not isinstance(boundary_update.get("solid_transfer"), Mapping)
        or not isinstance(boundary_update.get("external_update"), Mapping)
        or boundary_update["external_update"].get("accepted") is not True
    ):
        return False
    diagnostics = boundary_update.get("diagnostics")
    if not isinstance(diagnostics, Mapping):
        return False
    for key in (
        "post_reservoir_volume_candidate_residual_m3",
        "solid_displacement_pore_residual_m3",
        "physical_pore_volume_conservation_residual_m3",
    ):
        value = diagnostics.get(key)
        if (
            isinstance(value, bool)
            or not isinstance(value, Real)
            or not math.isfinite(float(value))
            or abs(float(value)) > volume_tolerance_m3
        ):
            return False
    return True


def _bounded_m_cycle_is_accepted(
    result: Mapping[str, Any],
    cycle_number: int,
    amount_tolerance_mol: float,
    volume_tolerance_m3: float,
    component_atol_a_m2: float,
    material_volume_porosity_candidate: bool = False,
    *, cell_id: int = 1, protocol_code: str = "M",
) -> bool:
    if not _m_cycle_is_accepted(
        result, cycle_number, amount_tolerance_mol,
        material_volume_porosity_candidate=material_volume_porosity_candidate,
        cell_id=cell_id, protocol_code=protocol_code,
    ):
        return False
    if not _volume_boundary_audit_is_accepted(
        result.get("boundary_update"), volume_tolerance_m3,
    ):
        return False
    audit = result.get("negative_jtot_atol_audit")
    return _component_atol_audit_matches_steps(
        audit, cycle_step_list(protocol_code), component_atol_a_m2,
    )


def _rpt_is_complete_with_component_atol(
    result: Mapping[str, Any], rpt_cycle: int, reference: Mapping[str, Any],
    material_volume_porosity_candidate: bool = False,
    component_atol_a_m2: float = _NEGATIVE_JTOT_ATOL_A_M2,
    *, anchor_at_0p1c_discharge: bool | None = None,
) -> bool:
    reference_id = reference.get("reference_id")
    if not isinstance(reference_id, str) or not reference_id:
        return False
    if not _rpt_is_complete(
        result, rpt_cycle, reference_id,
        material_volume_porosity_candidate=material_volume_porosity_candidate,
        cell_id=reference["cell_id"], history_code=reference["protocol_code"],
        anchor_at_0p1c_discharge=anchor_at_0p1c_discharge,
    ):
        return False
    plan = nominal_rpt_batch_plan(
        rpt_cycle, reference, anchor_at_0p1c_discharge=(rpt_cycle == 100 if anchor_at_0p1c_discharge is None
                                   else anchor_at_0p1c_discharge),
    )
    expected_batches = plan.get("batches")
    attempts = result.get("batches")
    expected_count = plan.get("batch_count")
    expected_step_count = plan.get("step_count")
    if (
        not isinstance(expected_count, int)
        or not isinstance(expected_step_count, int)
        or not isinstance(expected_batches, list)
        or not isinstance(attempts, list)
        or len(expected_batches) != expected_count
        or len(attempts) != expected_count
    ):
        return False
    all_audits: list[Mapping[str, Any]] = []
    for expected, attempt in zip(expected_batches, attempts):
        if (
            not isinstance(attempt, Mapping)
            or attempt.get("status") != "completed"
            or attempt.get("accepted_for_continuation") is not True
            or attempt.get("batch") != expected
        ):
            return False
        if material_volume_porosity_candidate:
            forward = attempt.get("forward")
            if (
                not isinstance(forward, Mapping)
                or not _material_candidate_identity_matches(forward, True)
                or not _material_candidate_identity_matches(
                    forward.get("continuation_state_provenance"), True,
                )
            ):
                return False
        audit = attempt.get("negative_jtot_atol_audit")
        if not _component_atol_audit_matches_steps(
            audit, expected["steps"], component_atol_a_m2,
        ):
            return False
        all_audits.extend(audit)
    recorded_audits = result.get("negative_jtot_atol_audit")
    return (
        len(all_audits) == expected_step_count
        and isinstance(recorded_audits, list)
        and len(recorded_audits) == expected_step_count
        and recorded_audits == all_audits
    )


def _rpt200_is_complete_with_component_atol(
    result: Mapping[str, Any], reference: Mapping[str, Any],
    material_volume_porosity_candidate: bool = False,
) -> bool:
    """Compatibility wrapper for the existing M200-to-RPT200 path."""
    return _rpt_is_complete_with_component_atol(
        result, 200, reference,
        material_volume_porosity_candidate=material_volume_porosity_candidate,
    )


def _clear_bounded_continuation(result: dict[str, Any]) -> None:
    for key in _NATIVE_KEYS | {
        "continuation_state_provenance",
        "mechanical_lam_increment_mol",
    }:
        result.pop(key, None)


def run_nominal_trajectory(
    *,
    reference: Mapping[str, Any],
    starting_state_provenance: Mapping[str, Any] | None = None,
    boundary: AccessibleDomainBoundary | None = None,
    mechanical_lam_increment_mol: float | None = None,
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
    start_rpt_cycle: int = 100,
    completed_rpt200_checkpoint: Any | None = None,
    positive_current_candidate: bool = False,
    material_volume_porosity_candidate: bool = False,
    negative_jtot_atol_a_m2: float | None = None,
    on_accepted_step: Callable[[Mapping[str, Any], Any], None] | None = None,
    on_full_charge_state: Callable[[Mapping[str, Any]], None] | None = None,
    publish_progress: Callable[[Mapping[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Run M/D/H blocks from this cell's SBI state at ``start_rpt_cycle``.

    The cell and five-stage history come from ``reference``. Each RPT follows
    its completed cycling block; failures retain evidence without returning a
    continuation state. The optional RPT200 checkpoint remains a legacy cell-1
    entry. All other starts use a freshly assembled parameter-state anchor.
    """
    if isinstance(end_cycle, bool) or not isinstance(end_cycle, int) or not 101 <= end_cycle <= 500:
        raise ValueError("end_cycle must be an integer from 101 through 500")
    if type(positive_current_candidate) is not bool:
        raise TypeError("positive_current_candidate must be a bool")
    if type(material_volume_porosity_candidate) is not bool:
        raise TypeError("material_volume_porosity_candidate must be a bool")
    if material_volume_porosity_candidate and not positive_current_candidate:
        raise ValueError("material-volume porosity requires the positive-current candidate")
    if negative_jtot_atol_a_m2 is not None:
        if (
            isinstance(negative_jtot_atol_a_m2, bool)
            or not isinstance(negative_jtot_atol_a_m2, Real)
            or not math.isfinite(float(negative_jtot_atol_a_m2))
            or float(negative_jtot_atol_a_m2) != _NEGATIVE_JTOT_ATOL_A_M2
        ):
            raise ValueError("negative_jtot_atol_a_m2 must be the registered 1e-10 candidate or None")
        if not positive_current_candidate:
            raise ValueError("negative jtot component atol requires the positive-current candidate")
    if full_parameter_values is None:
        raise TypeError("the caller must supply one fixed 11D/7D full parameter candidate")
    if not callable(solver_factory):
        raise TypeError("solver_factory must be callable")
    if on_accepted_step is not None and not callable(on_accepted_step):
        raise TypeError("on_accepted_step must be callable")
    if on_full_charge_state is not None and not callable(on_full_charge_state):
        raise TypeError("on_full_charge_state must be callable")
    if publish_progress is not None and not callable(publish_progress):
        raise TypeError("publish_progress must be callable")

    cell_id, history_code = reference.get("cell_id", 1), reference.get("protocol_code", PROTOCOL_CODE)
    if start_rpt_cycle not in (100, 200, 300, 400) or end_cycle <= start_rpt_cycle:
        raise ValueError("start_rpt_cycle must precede end_cycle at a recorded RPT")
    resume_from_rpt200 = completed_rpt200_checkpoint is not None
    if resume_from_rpt200 and (cell_id != 1 or history_code != PROTOCOL_CODE):
        raise ValueError("legacy RPT200 checkpoint only applies to cell 1 DMMMM")
    if resume_from_rpt200:
        if end_cycle != 500:
            raise ValueError("an RPT200 checkpoint may only start the registered cycle-500 segment")
        if not (
            positive_current_candidate is True
            and material_volume_porosity_candidate is True
            and negative_jtot_atol_a_m2 == _NEGATIVE_JTOT_ATOL_A_M2
        ):
            raise ValueError(
                "RPT200 continuation requires the matching material, positive-current and component-atol candidates"
            )
        provenance = getattr(completed_rpt200_checkpoint, "provenance", None)
        source_metadata = getattr(completed_rpt200_checkpoint, "source_metadata", None)
        if not isinstance(provenance, Mapping):
            raise TypeError("RPT200 checkpoint must expose validated completion provenance")
        expected_provenance = {
            "cell_id": 1,
            "completed_cycle": 200,
            "rpt_cycle": 200,
            "completed_event": "rpt200_two_mode_protocol_complete",
            "full_rpt_protocol_complete": True,
            "completed_mode_rates": [0.1, 0.5],
            "next_m_cycle": 201,
            "state_kind": PYBAMM_SOLUTION_STATE_KIND,
            "protocol_code": PROTOCOL_CODE,
            "reference_id": reference.get("reference_id") if isinstance(reference, Mapping) else None,
            "source_matched": False,
            "expected_step_count": 144,
            "completed_step_count": 144,
            "expected_batch_count": 38,
            "completed_batch_count": 38,
            "conditioned_prefix_not_simulated": False,
            "scope": "full_nominal_rpt",
            "material_volume_porosity_candidate": True,
        }
        if any(provenance.get(key) != value for key, value in expected_provenance.items()):
            raise ValueError("checkpoint provenance is not a completed full RPT200 candidate state")
        source = provenance.get("source")
        if not isinstance(source, str) or not source.strip():
            raise ValueError("RPT200 completion provenance must identify its source")
        if (
            not isinstance(source_metadata, Mapping)
            or source_metadata.get("full_rpt_protocol_complete") is not True
            or source_metadata.get("material_volume_porosity_candidate") is not True
        ):
            raise ValueError("RPT200 checkpoint source metadata must preserve completed material-candidate identity")
        checkpoint_state = getattr(completed_rpt200_checkpoint, "native_state", None)
        checkpoint_boundary = getattr(completed_rpt200_checkpoint, "boundary", None)
        checkpoint_handoff = getattr(completed_rpt200_checkpoint, "handoff", None)
        checkpoint_lam = getattr(completed_rpt200_checkpoint, "mechanical_lam_increment_mol", None)
        if checkpoint_state is None or checkpoint_boundary is None or checkpoint_handoff is None:
            raise TypeError("RPT200 checkpoint must expose its native state, boundary and handoff")
        if (
            isinstance(checkpoint_lam, bool)
            or not isinstance(checkpoint_lam, Real)
            or not math.isfinite(float(checkpoint_lam))
            or float(checkpoint_lam) < 0
        ):
            raise ValueError("RPT200 checkpoint mechanical LAM increment must be finite and nonnegative")
        if starting_state_provenance is not None and (
            not isinstance(starting_state_provenance, Mapping)
            or dict(starting_state_provenance) != dict(provenance)
        ):
            raise ValueError("explicit starting provenance differs from the accepted RPT200 checkpoint")
        if boundary is not None and boundary != checkpoint_boundary:
            raise ValueError("explicit starting boundary differs from the accepted RPT200 checkpoint")
        if mechanical_lam_increment_mol is not None and (
            isinstance(mechanical_lam_increment_mol, bool)
            or not isinstance(mechanical_lam_increment_mol, Real)
            or float(mechanical_lam_increment_mol) != float(checkpoint_lam)
        ):
            raise ValueError("explicit mechanical LAM increment differs from the accepted RPT200 checkpoint")
        if not isinstance(reference, Mapping) or not isinstance(reference.get("reference_id"), str):
            raise TypeError("the registered cell-1 RPT reference is required")
        starting_state_provenance = provenance
        boundary = checkpoint_boundary
        mechanical_lam_increment_mol = float(checkpoint_lam)
        starting_solution = checkpoint_state
        starting_handoff = checkpoint_handoff
        start_cycle = 201
    else:
        if not isinstance(starting_state_provenance, Mapping):
            raise TypeError("explicit RPT100 effective-state provenance is required")
        if boundary is None:
            raise TypeError("an explicit accessible-domain boundary is required")
        if (isinstance(mechanical_lam_increment_mol, bool)
                or not isinstance(mechanical_lam_increment_mol, Real)
                or not math.isfinite(float(mechanical_lam_increment_mol))
                or float(mechanical_lam_increment_mol) < 0):
            raise ValueError("mechanical_lam_increment_mol must be finite and nonnegative")
        starting_solution = None
        starting_handoff = None
        start_cycle = start_rpt_cycle + 1

    seven_d = _freeze_log10_7d(log10_7d_parameters)
    schedule = cell_stage_list(history_code, cell_id, start_cycle=start_cycle, end_cycle=end_cycle)

    result: dict[str, Any] = {
        "status": "running",
        "cell_id": cell_id,
        "protocol_code": history_code,
        "start_event": (
            "rpt200_two_mode_protocol_complete"
            if resume_from_rpt200 else f"rpt{start_rpt_cycle}_effective_full_charge_state"
        ),
        "starting_state_provenance": _public_value(starting_state_provenance),
        "starting_completed_cycle": 200 if resume_from_rpt200 else start_rpt_cycle,
        "end_cycle": end_cycle,
        "seven_d_log10_parameters": list(seven_d),
        "steps": [],
        "attempted_m_cycle_count": 0,
        "accepted_m_cycle_count": 0,
        "attempted_rpt_cycle_count": 0,
        "completed_rpt_cycle_count": 0,
        "completed_through_cycle": 200 if resume_from_rpt200 else None,
        "parameter_truth_available": False,
        "source_matched": False,
        "verdict_emitted": False,
        "model_time_semantics": "nominal_model_time_not_measured_source_time",
        "full_cell_1_trajectory_complete": False,
    }
    if resume_from_rpt200:
        result.update(
            trajectory_scope="post_rpt200_segment",
            conditioned_prefix_not_simulated=True,
            positive_current_candidate=True,
            material_volume_porosity_candidate=True,
            negative_jtot_atol_a_m2=_NEGATIVE_JTOT_ATOL_A_M2,
            base_atol=_BASE_ATOL,
        )
    boundary_now, handoff_now = boundary, starting_handoff
    lam_now = float(mechanical_lam_increment_mol)
    provenance_now = dict(starting_state_provenance)
    state_now = _last_state(starting_solution) if resume_from_rpt200 else None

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
            rpt_kwargs = dict(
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
            if on_full_charge_state is not None:
                rpt_kwargs["on_full_charge_state"] = on_full_charge_state
            if positive_current_candidate:
                rpt_kwargs["positive_current_candidate"] = True
            if material_volume_porosity_candidate:
                rpt_kwargs["material_volume_porosity_candidate"] = True
            if negative_jtot_atol_a_m2 is not None:
                rpt_kwargs["negative_jtot_atol_a_m2"] = negative_jtot_atol_a_m2
            rpt = run_cell_1_nominal_rpt(**rpt_kwargs)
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
        if negative_jtot_atol_a_m2 is not None:
            step["accepted_for_continuation"] = _rpt_is_complete_with_component_atol(
                rpt, rpt_cycle, reference,
                material_volume_porosity_candidate=material_volume_porosity_candidate,
                component_atol_a_m2=negative_jtot_atol_a_m2,
                anchor_at_0p1c_discharge=anchor,
            )
        else:
            step["accepted_for_continuation"] = _rpt_is_complete(
                rpt, rpt_cycle, str(reference.get("reference_id", "")),
                material_volume_porosity_candidate=material_volume_porosity_candidate,
                cell_id=cell_id, history_code=history_code,
                anchor_at_0p1c_discharge=anchor,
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
        with corrected_spatial_averages():
            if not resume_from_rpt200:
                # The effective 0.1C discharge start is the conditional
                # anchor; its unobserved preceding prefix is not made up.
                if not run_rpt(start_rpt_cycle, anchor=True):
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

                        runner_kwargs = dict(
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
                        if positive_current_candidate:
                            runner_kwargs["positive_current_candidate"] = True
                        if material_volume_porosity_candidate:
                            runner_kwargs["material_volume_porosity_candidate"] = True
                        if negative_jtot_atol_a_m2 is not None:
                            runner_kwargs["negative_jtot_atol_a_m2"] = negative_jtot_atol_a_m2
                            runner_kwargs["negative_jtot_atol_allow_cv"] = True
                        runner = JouleMj1WettedDomainForward(**runner_kwargs)
                        cycle_identity = ({} if (cell_id, history_code) == (1, PROTOCOL_CODE)
                                          else dict(cell_id=cell_id, history_code=history_code,
                                                    protocol_code=block["protocol_code"]))
                        coupled = runner.run_coupled_m_cycle(
                            **cycle_identity,
                            cycle_number=cycle_number,
                            starting_solution=state_now,
                            starting_state_provenance=dict(provenance_now),
                            boundary=boundary_now,
                            mechanical_lam_increment_mol=lam_now,
                            ec_partial_molar_volume_m3_mol=ec_partial_molar_volume_m3_mol,
                        )
                        coupled_record = dict(coupled)
                        if negative_jtot_atol_a_m2 is not None:
                            audit = getattr(runner, "negative_jtot_atol_audit", None)
                            coupled_record["negative_jtot_atol_audit"] = (
                                list(audit) if isinstance(audit, list) else []
                            )
                        if material_volume_porosity_candidate:
                            coupled_record["material_volume_porosity_candidate"] = True
                        step["record"] = _public_value(coupled_record)
                        step["status"] = coupled.get("status", "missing_status")
                        if negative_jtot_atol_a_m2 is not None:
                            step["accepted_for_continuation"] = _bounded_m_cycle_is_accepted(
                                coupled_record,
                                cycle_number,
                                amount_tolerance_mol,
                                volume_tolerance_m3,
                                negative_jtot_atol_a_m2,
                                material_volume_porosity_candidate,
                                cell_id=cell_id, protocol_code=block["protocol_code"],
                            )
                        else:
                            step["accepted_for_continuation"] = _m_cycle_is_accepted(
                                coupled_record,
                                cycle_number,
                                amount_tolerance_mol,
                                material_volume_porosity_candidate=material_volume_porosity_candidate,
                                cell_id=cell_id, protocol_code=block["protocol_code"],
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
                        rebuild_record = dict(coupled_record)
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
                        accepted_callback("m_cycle", cycle_number, coupled_record, solved)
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
            cell_id == 1 and start_rpt_cycle == 100
            and not resume_from_rpt200
            and end_cycle == 500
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


# Compatibility name; no separate implementation.
run_cell_1_nominal_trajectory = run_nominal_trajectory


def run_cell_1_to_rpt200(
    *,
    reference: Mapping[str, Any],
    starting_solution: Any,
    starting_state_provenance: Mapping[str, Any],
    boundary: AccessibleDomainBoundary,
    handoff: Any,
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
    material_volume_porosity_candidate: bool = False,
    observed: Mapping[str, Any] | None = None,
    on_accepted_m_cycle: Callable[[Mapping[str, Any], Any], None] | None = None,
    on_accepted_rpt_batch: Callable[[Mapping[str, Any], Any], None] | None = None,
    on_full_charge_state: Callable[[Mapping[str, Any]], None] | None = None,
    publish_progress: Callable[[Mapping[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Continue a qualified M101 state through M200 and the full RPT200.

    The caller supplies the already loaded M101 state and its accepted ending
    boundary/handoff. This function does not load a checkpoint or authorize a
    numerical run. Each new cycle uses the positive-current candidate and the
    registered component-atol candidate; the material-volume porosity model is
    selected only by its explicit flag, and production defaults stay untouched.
    """
    if type(material_volume_porosity_candidate) is not bool:
        raise TypeError("material_volume_porosity_candidate must be a bool")
    if on_full_charge_state is not None and not callable(on_full_charge_state):
        raise TypeError("on_full_charge_state must be callable")
    if (
        isinstance(starting_state_provenance, Mapping)
        and starting_state_provenance.get("material_volume_porosity_candidate") is True
        and not material_volume_porosity_candidate
    ):
        raise ValueError(
            "M101 material_volume_porosity_candidate=True cannot be continued with the default model"
        )
    if not isinstance(starting_state_provenance, Mapping) or not _m101_provenance_is_accepted(
        starting_state_provenance,
        material_volume_porosity_candidate=material_volume_porosity_candidate,
    ):
        if material_volume_porosity_candidate:
            raise ValueError(
                "starting state must identify the accepted M101 material-volume candidate"
            )
        raise ValueError("starting state must identify the accepted cell-1 M101 completion")
    if starting_solution is None or boundary is None or handoff is None:
        raise TypeError("an M101 native state, accepted boundary, and accepted handoff are required")
    if not isinstance(reference, Mapping) or not isinstance(reference.get("reference_id"), str):
        raise TypeError("the registered cell-1 RPT reference is required")
    if full_parameter_values is None:
        raise TypeError("the caller must supply one fixed 11D/7D full parameter candidate")
    if not callable(solver_factory):
        raise TypeError("solver_factory must be callable")
    if (isinstance(mechanical_lam_increment_mol, bool)
            or not isinstance(mechanical_lam_increment_mol, Real)
            or not math.isfinite(float(mechanical_lam_increment_mol))
            or float(mechanical_lam_increment_mol) < 0):
        raise ValueError("mechanical_lam_increment_mol must be finite and nonnegative")
    for name, callback in (
        ("on_accepted_m_cycle", on_accepted_m_cycle),
        ("on_accepted_rpt_batch", on_accepted_rpt_batch),
        ("publish_progress", publish_progress),
    ):
        if callback is not None and not callable(callback):
            raise TypeError(f"{name} must be callable")

    seven_d = _freeze_log10_7d(log10_7d_parameters)
    rpt_plan = nominal_rpt_batch_plan(200, reference, anchor_at_0p1c_discharge=False)
    if rpt_plan.get("batch_count") != 38 or rpt_plan.get("step_count") != 144:
        raise RuntimeError("registered RPT200 plan must contain 38 batches and 144 named steps")

    result: dict[str, Any] = {
        "status": "running",
        "purpose": "cell_1_m102_to_m200_then_rpt200",
        "cell_id": 1,
        "protocol_code": PROTOCOL_CODE,
        "starting_state_provenance": _public_value(starting_state_provenance),
        "first_m_cycle": 102,
        "last_m_cycle": 200,
        "rpt_cycle": 200,
        "planned_m_cycle_count": 99,
        "planned_rpt_batch_count": 38,
        "planned_rpt_step_count": 144,
        "steps": [],
        "attempted_m_cycle_count": 0,
        "accepted_m_cycle_count": 0,
        "attempted_rpt_batch_count": 0,
        "accepted_rpt_batch_count": 0,
        "completed_rpt_step_count": 0,
        "completed_through_cycle": 101,
        "parameter_truth_available": False,
        "source_matched": False,
        "verdict_emitted": False,
        "full_rpt_protocol_complete": False,
        "full_cell_1_trajectory_complete": False,
        "model_time_semantics": "nominal_model_time_not_measured_source_time",
        "negative_jtot_atol_a_m2": _NEGATIVE_JTOT_ATOL_A_M2,
        "base_atol": _BASE_ATOL,
        "positive_current_candidate": True,
        "production_solver_switched": False,
    }
    if material_volume_porosity_candidate:
        result["material_volume_porosity_candidate"] = True
    state_now = _last_state(starting_solution)
    boundary_now, handoff_now = boundary, handoff
    provenance_now = dict(starting_state_provenance)
    lam_now = float(mechanical_lam_increment_mol)

    def publish(event: Mapping[str, Any]) -> None:
        if publish_progress is None:
            return
        public_event = _public_value(event)
        json.dumps(public_event, allow_nan=False)
        publish_progress(public_event)

    def m_progress(cycle_number: int, payload: Mapping[str, Any]) -> None:
        publish({"event": "m_cycle_progress", "cycle_number": cycle_number, "payload": payload})

    def rpt_progress(payload: Mapping[str, Any]) -> None:
        batches = payload.get("batches") if isinstance(payload, Mapping) else None
        if isinstance(batches, list):
            result["attempted_rpt_batch_count"] = max(
                result["attempted_rpt_batch_count"], len(batches),
            )
        publish({"event": "rpt200_progress", "payload": payload})

    def fail_execution(kind: str, identity: Mapping[str, Any], exc: Exception) -> dict[str, Any]:
        trace = traceback.format_exc()
        _clear_bounded_continuation(result)
        result["status"] = "execution_error"
        result["exception"] = f"{type(exc).__name__}: {exc}"
        result["traceback"] = trace
        result["failure"] = {"kind": kind, **identity, "status": "execution_error", "traceback": trace}
        return result

    try:
        with corrected_spatial_averages():
            for cycle_number in range(102, 201):
                step: dict[str, Any] = {
                    "kind": "m_cycle",
                    "cycle_number": cycle_number,
                    "status": "running",
                    "accepted_for_continuation": False,
                }
                result["steps"].append(step)
                result["attempted_m_cycle_count"] += 1
                publish({"event": "m_cycle_started", "cycle_number": cycle_number})
                public_record = None
                coupled_record = None

                try:
                    runner = JouleMj1WettedDomainForward(
                        full_parameter_values=full_parameter_values,
                        log10_7d_parameters=seven_d,
                        solver=solver_factory(),
                        handoff=handoff_now,
                        amount_tolerance_mol=amount_tolerance_mol,
                        volume_tolerance_m3=volume_tolerance_m3,
                        max_step_duration=max_step_duration,
                        var_pts=var_pts,
                        progress_callback=lambda payload, cycle=cycle_number: m_progress(cycle, payload),
                        positive_current_candidate=True,
                        material_volume_porosity_candidate=material_volume_porosity_candidate,
                        negative_jtot_atol_a_m2=_NEGATIVE_JTOT_ATOL_A_M2,
                        negative_jtot_atol_allow_cv=True,
                    )
                    coupled = runner.run_coupled_m_cycle(
                        cycle_number=cycle_number,
                        starting_solution=state_now,
                        starting_state_provenance=dict(provenance_now),
                        boundary=boundary_now,
                        mechanical_lam_increment_mol=lam_now,
                        ec_partial_molar_volume_m3_mol=ec_partial_molar_volume_m3_mol,
                    )
                    coupled_record = dict(coupled)
                    audit = getattr(runner, "negative_jtot_atol_audit", None)
                    coupled_record["negative_jtot_atol_audit"] = list(audit) if isinstance(audit, list) else []
                    step["status"] = coupled.get("status", "missing_status")
                    accepted = _bounded_m_cycle_is_accepted(
                        coupled_record,
                        cycle_number,
                        amount_tolerance_mol,
                        volume_tolerance_m3,
                        _NEGATIVE_JTOT_ATOL_A_M2,
                        material_volume_porosity_candidate,
                    )
                    step["accepted_for_continuation"] = accepted
                    if not accepted:
                        step["record"] = _public_value(coupled_record)
                        if step["status"] == "completed":
                            step["status"] = "m_cycle_acceptance_rejected"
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

                    if material_volume_porosity_candidate:
                        coupled_record["material_volume_porosity_candidate"] = True

                    solved = coupled["forward"]
                    next_state = _last_state(solved["continuation_solution"])
                    rebuild_record = dict(coupled_record)
                    if is_dataclass(rebuild_record.get("boundary_update")):
                        rebuild_record["boundary_update"] = asdict(rebuild_record["boundary_update"])
                    next_boundary, next_handoff = rebuild_boundary_and_handoff(rebuild_record)
                    cache_physical_state(next_state)

                    result["accepted_m_cycle_count"] += 1
                    result["completed_through_cycle"] = cycle_number
                    step["accepted_for_continuation"] = True
                    public_record = _public_value(coupled_record)
                    if on_accepted_m_cycle is not None:
                        on_accepted_m_cycle(public_record, solved)
                    step["record"] = _public_value(public_record)

                    state_now = next_state
                    boundary_now, handoff_now = next_boundary, next_handoff
                    lam_now = float(coupled["mechanical_lam_increment_mol"])
                    provenance_now = dict(solved["continuation_state_provenance"])
                    publish({"event": "m_cycle_completed", "cycle_number": cycle_number})
                except Exception as exc:
                    step["status"] = "execution_error"
                    step["exception"] = f"{type(exc).__name__}: {exc}"
                    step["traceback"] = traceback.format_exc()
                    if public_record is not None:
                        step["record"] = _public_value(public_record)
                    elif "record" not in step and coupled_record is not None:
                        step["record"] = _public_value(coupled_record)
                    return fail_execution("m_cycle", {"cycle_number": cycle_number}, exc)

            rpt_step: dict[str, Any] = {
                "kind": "rpt",
                "rpt_cycle": 200,
                "status": "running",
                "accepted_for_continuation": False,
                "anchor_at_0p1c_discharge": False,
                "accepted_batches": [],
            }
            result["steps"].append(rpt_step)
            expected_batches = rpt_plan["batches"]

            def accepted_rpt_batch(attempt: Mapping[str, Any], solved: Mapping[str, Any]) -> None:
                index = result["accepted_rpt_batch_count"]
                if material_volume_porosity_candidate and (
                    not _material_candidate_identity_matches(attempt.get("forward"), True)
                    or not isinstance(solved, Mapping)
                    or not _material_candidate_identity_matches(
                        solved.get("continuation_state_provenance"), True,
                    )
                ):
                    raise ValueError("RPT200 accepted batch material candidate identity was rejected")
                if (
                    index >= len(expected_batches)
                    or attempt.get("status") != "completed"
                    or attempt.get("accepted_for_continuation") is not True
                    or attempt.get("batch") != expected_batches[index]
                    or not isinstance(solved, Mapping)
                    or not _component_atol_audit_matches_steps(
                        attempt.get("negative_jtot_atol_audit"),
                        expected_batches[index]["steps"],
                        _NEGATIVE_JTOT_ATOL_A_M2,
                    )
                ):
                    raise ValueError("RPT200 accepted-batch order or component-atol mapping audit was rejected")
                result["accepted_rpt_batch_count"] += 1
                result["completed_rpt_step_count"] += len(expected_batches[index]["steps"])
                public_attempt = _public_value(attempt)
                if material_volume_porosity_candidate:
                    public_attempt["material_volume_porosity_candidate"] = True
                rpt_step["accepted_batches"].append(public_attempt)
                try:
                    if on_accepted_rpt_batch is not None:
                        on_accepted_rpt_batch(public_attempt, solved)
                finally:
                    rpt_step["accepted_batches"][-1] = _public_value(public_attempt)

            def retain_rpt_callback_records(rpt_result: Mapping[str, Any]) -> None:
                attempts = rpt_result.get("batches")
                if not isinstance(attempts, list):
                    return
                for index, saved in enumerate(rpt_step["accepted_batches"]):
                    if index < len(attempts) and isinstance(attempts[index], dict):
                        attempts[index].update(saved)

            try:
                publish({"event": "rpt200_started", "rpt_cycle": 200})
                rpt = run_cell_1_nominal_rpt(
                    rpt_cycle=200,
                    reference=reference,
                    starting_solution=state_now,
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
                    anchor_at_0p1c_discharge=False,
                    positive_current_candidate=True,
                    material_volume_porosity_candidate=material_volume_porosity_candidate,
                    negative_jtot_atol_a_m2=_NEGATIVE_JTOT_ATOL_A_M2,
                    method_contract=method_contract,
                    observed=observed,
                    on_accepted_batch=accepted_rpt_batch,
                    publish_progress=rpt_progress,
                    **({"on_full_charge_state": on_full_charge_state}
                       if on_full_charge_state is not None else {}),
                )
            except Exception as exc:
                rpt_step["status"] = "execution_error"
                return fail_execution("rpt", {"rpt_cycle": 200}, exc)

            retain_rpt_callback_records(rpt)
            rpt_step["record"] = _public_value(rpt)
            rpt_step["status"] = rpt.get("status", "missing_status")
            if not _rpt200_is_complete_with_component_atol(
                rpt, reference,
                material_volume_porosity_candidate=material_volume_porosity_candidate,
            ):
                if rpt_step["status"] == "completed":
                    rpt_step["status"] = "rpt200_acceptance_rejected"
                result["status"] = "stopped_at_rpt_failure"
                result["failure"] = {
                    "kind": "rpt",
                    "rpt_cycle": 200,
                    "status": rpt_step["status"],
                }
                publish({"event": "rpt200_stopped", "status": rpt_step["status"]})
                return result

            rpt_step["accepted_for_continuation"] = True
            result.update(
                status="completed",
                completed_through_cycle=200,
                full_rpt_protocol_complete=True,
                continuation_solution=_last_state(rpt["continuation_solution"]),
                final_boundary=rpt["final_boundary"],
                final_handoff=rpt["final_handoff"],
                mechanical_lam_increment_mol=float(rpt["mechanical_lam_increment_mol"]),
                continuation_state_provenance=dict(rpt["continuation_state_provenance"]),
                full_cell_1_trajectory_complete=False,
            )
            if material_volume_porosity_candidate:
                result["material_volume_porosity_candidate"] = True
            publish({
                "event": "rpt200_completed",
                "completed_rpt_batch_count": result["accepted_rpt_batch_count"],
                "completed_rpt_step_count": result["completed_rpt_step_count"],
            })
            return result
    except Exception as exc:
        return fail_execution("trajectory", {}, exc)
