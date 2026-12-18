"""Real RPT200 0.1C CC-CV batch runner for endpoint-conditioned SBI rows.

What this module does
---------------------
For one corrected endpoint candidate it builds the anchored nominal RPT plan,
takes only batch 0 (the 0.1C full discharge: CC to 2.5 V, then CV to 0.05C),
and executes that single coupled batch from the corrected native state. It does
not run the 0.5C mode, the 17 pulse points or the remaining 74-step tail; those
are irrelevant to the endpoint 0.1C Q-V observation.

The endpoint state builder applies the checkpoint's accepted source-to-target
handoff before the explicit eps_s/theta projection. The projection changes
particle inventories (and, through eps_s, the accessible pore volume), so this
runner re-evaluates the target-domain initial inventories and rebinds the
forward to a target-domain identity handoff plus a candidate boundary. The
original accepted handoff is retained separately in diagnostics and is not
applied a second time.

What is real and what is injected
---------------------------------
This module uses the real protocol plan, the real ``WettedDomainHandoff`` /
``AccessibleDomainBoundary`` accounting and the real
``evaluate_wetted_initial_state`` (model construction and initial-expression
evaluation only, no time integration). The caller injects the actual
``JouleMj1WettedDomainForward`` (or an equivalent coupled forward) through
``EndpointRPTRunnerRequest.forward``; this module never retries, replaces the
candidate or mutates the corrected state. The regression suite uses a fake
forward and fake audit, so no PyBaMM model is built or solved there.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, is_dataclass
import math
from numbers import Real
from typing import Any

import numpy as np

from identification_11d.endpoint_dataset import (
    EndpointForwardFailure,
    EndpointRPTRunnerRequest,
)
from cccv_simulation.ageing_forward import _duration_guard
from cccv_simulation.spatial_average import corrected_spatial_averages
from cccv_simulation.rpt_protocol import nominal_rpt_batch_plan
from cccv_simulation.spatial_average import corrected_spatial_averages
from cccv_simulation.endpoint_initial_state import (
    rebuild_endpoint_candidate_target_state,
)
from cccv_simulation.wetted_domain_boundary import AccessibleDomainBoundary
from cccv_simulation.wetted_domain_forward import (
    WettedDomainHandoff,
    evaluate_wetted_initial_state,
    wetted_audit_runtime_kwargs,
)


RPT_0P1C_FULL_DISCHARGE_RATE = 0.1
RPT_0P1C_FULL_DISCHARGE_STEP_COUNT = 2
REGISTERED_NEGATIVE_JTOT_ATOL_A_M2 = 1e-10


def _finite_real(value: Any, name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite real value")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be a finite real value")
    return result


def _positive_real(value: Any, name: str) -> float:
    result = _finite_real(value, name)
    if result <= 0.0:
        raise ValueError(f"{name} must be positive")
    return result


def _nonnegative_real(value: Any, name: str) -> float:
    result = _finite_real(value, name)
    if result < 0.0:
        raise ValueError(f"{name} must be nonnegative")
    return result


def _is_sequence(value: Any) -> bool:
    return isinstance(value, Sequence) and not isinstance(value, (str, bytes))


def _validate_forward_configuration(
    forward: Any,
    *,
    amount_tolerance_mol: float,
    volume_tolerance_m3: float,
    max_step_duration: Any,
    var_pts: Mapping[str, int],
    positive_current_candidate: bool,
    material_volume_porosity_candidate: bool,
    negative_jtot_atol_a_m2: float | None,
) -> None:
    """Reject a forward whose declared numerical or candidate identity differs."""
    if not callable(getattr(forward, "run_coupled_rpt_batch", None)):
        raise TypeError("endpoint forward must expose run_coupled_rpt_batch")
    missing = [
        name
        for name in ("model", "parameter_values", "solver", "var_pts")
        if not hasattr(forward, name)
    ]
    if missing:
        raise TypeError(f"endpoint forward lacks required attributes: {missing}")
    for name, expected in (
        ("positive_current_candidate", positive_current_candidate),
        ("material_volume_porosity_candidate", material_volume_porosity_candidate),
    ):
        actual = getattr(forward, name, None)
        if actual is not expected:
            raise ValueError(
                f"endpoint forward {name} differs from the runner argument"
            )
    if getattr(forward, "negative_jtot_atol_a_m2", None) != negative_jtot_atol_a_m2:
        raise ValueError(
            "endpoint forward negative_jtot_atol_a_m2 differs from the runner argument"
        )
    if (
        negative_jtot_atol_a_m2 is not None
        and getattr(forward, "negative_jtot_atol_allow_cv", None) is not True
    ):
        raise ValueError(
            "endpoint forward must enable negative_jtot_atol_allow_cv for the CC-CV batch"
        )
    forward_amount = getattr(forward, "amount_tolerance_mol", None)
    if forward_amount is not None and float(forward_amount) != amount_tolerance_mol:
        raise ValueError(
            "endpoint forward amount_tolerance_mol differs from the runner argument"
        )
    forward_volume = getattr(forward, "volume_tolerance_m3", None)
    if forward_volume is not None and float(forward_volume) != volume_tolerance_m3:
        raise ValueError(
            "endpoint forward volume_tolerance_m3 differs from the runner argument"
        )
    forward_var_pts = getattr(forward, "var_pts", None)
    if forward_var_pts is not None and dict(forward_var_pts) != dict(var_pts):
        raise ValueError("endpoint forward var_pts differs from the runner argument")
    forward_duration = getattr(forward, "max_step_duration", None)
    if forward_duration is not None and forward_duration != max_step_duration:
        raise ValueError(
            "endpoint forward max_step_duration differs from the runner argument"
        )


def _batch_zero_0p1c_discharge(plan: Any) -> Mapping[str, Any]:
    """Require the anchored plan's first batch to be the two-step 0.1C discharge."""
    if not isinstance(plan, Mapping):
        raise TypeError("nominal RPT plan must be a mapping")
    if plan.get("anchor_at_0p1c_discharge") is not True:
        raise ValueError("nominal RPT plan must be the anchored 0.1C-discharge plan")
    batches = plan.get("batches")
    if not _is_sequence(batches) or not batches:
        raise ValueError("nominal RPT plan has no batches")
    batch = batches[0]
    if not isinstance(batch, Mapping):
        raise TypeError("nominal RPT plan batch 0 must be a mapping")
    steps = batch.get("steps")
    try:
        rate = float(batch.get("mode_c_rate"))
    except (TypeError, ValueError):
        rate = math.nan
    if (
        batch.get("batch_index") != 0
        or batch.get("kind") != "full_discharge"
        or rate != RPT_0P1C_FULL_DISCHARGE_RATE
        or not _is_sequence(steps)
        or len(steps) != RPT_0P1C_FULL_DISCHARGE_STEP_COUNT
    ):
        raise ValueError(
            "nominal RPT plan batch 0 must be the 0.1C full_discharge with two steps"
        )
    first, second = steps
    if (
        not isinstance(first, Mapping)
        or not isinstance(second, Mapping)
        or first.get("control") != "CC"
        or first.get("direction") != "discharge"
        or second.get("control") != "CV"
        or second.get("direction") != "discharge"
    ):
        raise ValueError("nominal RPT plan batch 0 must be a CC-then-CV discharge")
    return batch


def _corrected_wetted_state(
    request: EndpointRPTRunnerRequest,
    *,
    solver_factory: Any,
    var_pts: Mapping[str, int],
) -> tuple[WettedDomainHandoff, AccessibleDomainBoundary, dict[str, float], dict[str, Any]]:
    """Rebind an already-mapped target state without replaying the source handoff."""
    context = request.mapping_request.native_context
    checkpoint_handoff = context.pending_handoff
    checkpoint_boundary = context.boundary
    if not isinstance(checkpoint_handoff, WettedDomainHandoff):
        raise TypeError(
            "endpoint checkpoint pending_handoff must be a WettedDomainHandoff"
        )
    if not isinstance(checkpoint_boundary, AccessibleDomainBoundary):
        raise TypeError(
            "endpoint checkpoint boundary must be an AccessibleDomainBoundary"
        )

    frozen_mechanics = getattr(request.forward, "equation_diagnostic", None) is not None
    audit_solver = request.forward.solver if frozen_mechanics else solver_factory()
    audit_var_pts = request.forward.var_pts if frozen_mechanics else dict(var_pts)
    with corrected_spatial_averages():
        audit = evaluate_wetted_initial_state(
            request.forward.model,
            request.forward.parameter_values,
            audit_solver,
            audit_var_pts,
            fraction=float(request.accessible_fraction),
            **wetted_audit_runtime_kwargs(
                request.forward,
                model=request.forward.model,
                solver=audit_solver,
                var_pts=audit_var_pts,
            ),
        )
    return rebuild_endpoint_candidate_target_state(
        checkpoint_boundary,
        checkpoint_handoff,
        accessible_fraction=float(request.accessible_fraction),
        audit=audit,
    )


def _step_event_summary(
    batch: Mapping[str, Any], forward: Any
) -> list[dict[str, Any]]:
    """Project each named step's actual event fields and final observed point."""
    raw_steps = forward.get("step_results") if isinstance(forward, Mapping) else None
    steps = list(raw_steps) if _is_sequence(raw_steps) else []
    summary = []
    for index, spec in enumerate(batch["steps"]):
        step = steps[index] if index < len(steps) and isinstance(steps[index], Mapping) else {}
        last_point = {}
        for key in ("time_s", "terminal_voltage_v", "current_a"):
            values = step.get(key)
            try:
                array = np.asarray(values, dtype=np.float64).reshape(-1)
                last = float(array[-1]) if array.size else None
            except (TypeError, ValueError, OverflowError):
                last = None
            if last is not None and not math.isfinite(last):
                last = None
            last_point[key] = last

        event_completed = step.get("event_completed")
        step_target = step.get("target")
        summary.append({
            "step_index": index,
            "expected": {
                "phase": spec.get("phase"),
                "control": spec.get("control"),
                "direction": spec.get("direction"),
                "c_rate": spec.get("c_rate"),
                "until_voltage_v": spec.get("until_voltage_v"),
                "voltage_v": spec.get("voltage_v"),
                "until_current_c_rate": spec.get("until_current_c_rate"),
                "nominal_current_a": spec.get("nominal_current_a"),
                "nominal_cutoff_current_a": spec.get("nominal_cutoff_current_a"),
            },
            "step_result": {
                "phase": step.get("phase") if isinstance(step.get("phase"), str) else None,
                "control": step.get("control") if isinstance(step.get("control"), str) else None,
                "direction": step.get("direction") if isinstance(step.get("direction"), str) else None,
                "target": dict(step_target) if isinstance(step_target, Mapping) else None,
                "expected_termination": (
                    step.get("expected_termination")
                    if isinstance(step.get("expected_termination"), str)
                    else None
                ),
                "actual_termination": (
                    step.get("actual_termination")
                    if isinstance(step.get("actual_termination"), str)
                    else None
                ),
                "event_completed": (
                    bool(event_completed)
                    if isinstance(event_completed, (bool, np.bool_))
                    else None
                ),
                "execution_status": (
                    step.get("execution_status")
                    if isinstance(step.get("execution_status"), str)
                    else None
                ),
                "last_point": last_point,
            },
        })
    return summary


def _ledger_record(value: Any) -> dict[str, Any] | None:
    """Copy one explicit dry-out ledger record without serializing native states."""
    if isinstance(value, Mapping):
        return dict(value)
    if is_dataclass(value) and not isinstance(value, type):
        return asdict(value)
    return None


def _field(value: Any, name: str, default: Any = None) -> Any:
    if isinstance(value, Mapping):
        return value.get(name, default)
    return getattr(value, name, default)


def _boundary_update_detail(coupled: Any) -> dict[str, Any] | None:
    """Project accepted boundary ledgers/residuals only; never include a Solution."""
    update = _field(coupled, "boundary_update")
    if update is None:
        return None
    external_update = _field(update, "external_update")
    external_state = _field(external_update, "state")
    return {
        "accepted": _field(update, "accepted"),
        "rejection_reasons": list(_field(update, "rejection_reasons", ()) or ()),
        "source_dfn_end_liquid_lithium_mol": _field(
            update, "source_dfn_end_liquid_lithium_mol"
        ),
        "target_mixed_liquid_lithium_mol": _field(
            update, "target_mixed_liquid_lithium_mol"
        ),
        "diagnostics": dict(_field(update, "diagnostics", {}) or {}),
        "external_batch": _ledger_record(_field(update, "external_batch")),
        "external_update": (
            None
            if external_update is None
            else {
                "accepted": _field(external_update, "accepted"),
                "rejection_reasons": list(
                    _field(external_update, "rejection_reasons", ()) or ()
                ),
                "diagnostics": dict(_field(external_update, "diagnostics", {}) or {}),
                "state": _ledger_record(external_state),
            }
        ),
        "solid_transfer": _ledger_record(_field(update, "solid_transfer")),
    }


def _dryout_observables_detail(coupled: Any) -> dict[str, Any] | None:
    """Copy the existing compact endpoint observables and balance ledgers."""
    observables = _field(coupled, "dryout_observables")
    if not isinstance(observables, Mapping):
        return None
    summary = {
        key: observables.get(key)
        for key in (
            "physical_state_valid",
            "physical_state_rejection_reasons",
            "pore_volume_scope",
            "porosity_semantics",
            "mechanism_balance_claimed",
            "lithium_amounts_scaled_again",
            "external_reservoir_update_applied",
        )
        if key in observables
    }
    for key in (
        "pore_volume_m3",
        "liquid_filled_pore_volume_m3",
        "physical_total_pore_volume_m3",
        "dry_pore_volume_m3",
        "time_interval_s",
    ):
        if key in observables:
            summary[key] = observables[key]
    for key in ("loss_increments_mol", "lithium_balance_diagnostics_mol"):
        if isinstance(observables.get(key), Mapping):
            summary[key] = dict(observables[key])
    endpoint = observables.get("endpoint_values")
    if isinstance(endpoint, Mapping):
        summary["endpoint_values"] = {
            key: endpoint[key]
            for key in (
                "negative_porosity",
                "separator_porosity",
                "positive_porosity",
                "electrolyte_lithium_mol",
                "particle_lithium_mol",
                "total_lithium_lost_mol",
            )
            if key in endpoint
        }
    return summary


def _failure_detail(*, batch: Mapping[str, Any], coupled: Any) -> dict[str, Any]:
    forward = coupled.get("forward") if isinstance(coupled, Mapping) else None
    residual = (
        coupled.get("whole_cell_lithium_balance_residual_mol")
        if isinstance(coupled, Mapping)
        else None
    )
    return {
        "batch_index": batch.get("batch_index"),
        "rpt_cycle": batch.get("rpt_cycle"),
        "mode_c_rate": batch.get("mode_c_rate"),
        "kind": batch.get("kind"),
        "coupled_status": (
            coupled.get("status")
            if isinstance(coupled, Mapping)
            else type(coupled).__name__
        ),
        "accepted_for_continuation": (
            coupled.get("accepted_for_continuation")
            if isinstance(coupled, Mapping)
            else None
        ),
        "forward_status": (
            forward.get("status") if isinstance(forward, Mapping) else None
        ),
        "forward_failure_message": (
            forward.get("failure_message") if isinstance(forward, Mapping) else None
        ),
        "forward_failure_traceback": (
            forward.get("failure_traceback") if isinstance(forward, Mapping) else None
        ),
        "failure_step_diagnostic": (
            forward.get("failure_step_diagnostic")
            if isinstance(forward, Mapping)
            else None
        ),
        "solver_error_event": (
            forward.get("solver_error_event") if isinstance(forward, Mapping) else None
        ),
        "step_event_summary": _step_event_summary(batch, forward),
        "boundary_update": _boundary_update_detail(coupled),
        "dryout_observables": _dryout_observables_detail(coupled),
        "whole_cell_lithium_balance_residual_mol": (
            float(residual)
            if isinstance(residual, Real)
            and not isinstance(residual, (bool, np.bool_))
            and math.isfinite(float(residual))
            else None
        ),
    }


def _require_completed_batch(
    coupled: Any, *, batch: Mapping[str, Any], amount_tolerance_mol: float
) -> tuple[Sequence[Any], dict[str, Any]]:
    """Accept exactly one completed, inventory-consistent coupled batch."""
    detail = _failure_detail(batch=batch, coupled=coupled)
    reasons: list[str] = []
    if not isinstance(coupled, Mapping):
        reasons.append("coupled batch result is not a mapping")
        forward = None
        residual = None
    else:
        forward = coupled.get("forward")
        if coupled.get("status") != "completed":
            reasons.append(f"coupled status is {coupled.get('status')!r}")
        if coupled.get("accepted_for_continuation") is not True:
            reasons.append("coupled batch was not accepted for continuation")
        update = coupled.get("boundary_update")
        if update is not None and getattr(update, "accepted", None) is not True:
            reasons.append("boundary update was not accepted")
        observables = coupled.get("dryout_observables")
        if (
            isinstance(observables, Mapping)
            and observables.get("physical_state_valid") is not True
        ):
            reasons.append("dryout observables are not physically valid")
        residual = coupled.get("whole_cell_lithium_balance_residual_mol")
        if (
            isinstance(residual, (bool, np.bool_))
            or not isinstance(residual, Real)
            or not math.isfinite(float(residual))
        ):
            reasons.append(
                "whole-cell lithium balance residual is missing or nonfinite"
            )
        elif abs(float(residual)) > amount_tolerance_mol:
            reasons.append(
                "whole-cell lithium balance residual "
                f"{float(residual):.6g} mol exceeds tolerance "
                f"{amount_tolerance_mol:.6g} mol"
            )
        if not isinstance(forward, Mapping):
            reasons.append("coupled batch has no forward result")
        else:
            if forward.get("status") != "completed":
                reasons.append(f"forward status is {forward.get('status')!r}")
            step_results = forward.get("step_results")
            if not _is_sequence(step_results) or not step_results:
                reasons.append("forward has no ordered step_results")
            elif len(step_results) != len(batch["steps"]):
                reasons.append(
                    f"forward completed {len(step_results)} of "
                    f"{len(batch['steps'])} named steps"
                )
            if forward.get("cycle_number") not in (None, batch["rpt_cycle"]):
                reasons.append("forward cycle number differs from the RPT batch")

    if reasons:
        raise EndpointForwardFailure(
            "endpoint RPT200 0.1C full-discharge batch did not complete: "
            + "; ".join(reasons)
            + f"; detail={detail!r}",
            failure_detail=detail,
        )
    return forward["step_results"], detail


def _observables_summary(observables: Any) -> dict[str, Any] | None:
    if not isinstance(observables, Mapping):
        return None
    summary: dict[str, Any] = {
        "physical_state_valid": observables.get("physical_state_valid"),
    }
    loss = observables.get("loss_increments_mol")
    if isinstance(loss, Mapping):
        summary["loss_increments_mol"] = {
            str(key): float(value)
            for key, value in loss.items()
            if isinstance(value, Real)
            and not isinstance(value, (bool, np.bool_))
            and math.isfinite(float(value))
        }
    pore = observables.get("pore_volume_m3")
    if isinstance(pore, (list, tuple)):
        summary["pore_volume_m3"] = [
            float(value)
            for value in pore
            if isinstance(value, Real)
            and not isinstance(value, (bool, np.bool_))
            and math.isfinite(float(value))
        ]
    return summary


def run_endpoint_rpt200_0p1c_batch(
    request: EndpointRPTRunnerRequest,
    *,
    reference: Mapping[str, Any],
    solver_factory: Any,
    amount_tolerance_mol: float,
    volume_tolerance_m3: float,
    ec_partial_molar_volume_m3_mol: float,
    max_step_duration: Any,
    var_pts: Mapping[str, int],
    mechanical_lam_increment_mol: float,
    positive_current_candidate: bool = True,
    material_volume_porosity_candidate: bool = True,
    negative_jtot_atol_a_m2: float | None = REGISTERED_NEGATIVE_JTOT_ATOL_A_M2,
) -> dict[str, Any]:
    """Run only the RPT200 0.1C full-discharge (CC-CV) coupled batch.

    The supplied ``request.forward`` must be the corrected same-domain forward;
    its ``handoff`` is rebound to the inventory totals re-evaluated from the
    corrected model and the passed checkpoint boundary is updated the same way.
    Any non-completed, rejected or inventory-inconsistent batch raises
    :class:`EndpointForwardFailure`; nothing is retried or replaced.
    """
    if not isinstance(request, EndpointRPTRunnerRequest):
        raise TypeError("request must be an EndpointRPTRunnerRequest")
    if not isinstance(reference, Mapping):
        raise TypeError("reference must be the nominal RPT voltage reference mapping")
    if not callable(solver_factory):
        raise TypeError("solver_factory must be callable")
    if not isinstance(var_pts, Mapping) or not var_pts:
        raise ValueError("var_pts must be a non-empty domain-to-points mapping")
    amount_tol = _positive_real(amount_tolerance_mol, "amount_tolerance_mol")
    volume_tol = _positive_real(volume_tolerance_m3, "volume_tolerance_m3")
    ec_volume = _positive_real(
        ec_partial_molar_volume_m3_mol, "ec_partial_molar_volume_m3_mol"
    )
    lam = _nonnegative_real(
        mechanical_lam_increment_mol, "mechanical_lam_increment_mol"
    )
    duration = _duration_guard(max_step_duration)
    if type(positive_current_candidate) is not bool:
        raise ValueError("positive_current_candidate must be boolean")
    if type(material_volume_porosity_candidate) is not bool:
        raise ValueError("material_volume_porosity_candidate must be boolean")
    if negative_jtot_atol_a_m2 is not None:
        atol = _positive_real(
            negative_jtot_atol_a_m2, "negative_jtot_atol_a_m2"
        )
        if atol != REGISTERED_NEGATIVE_JTOT_ATOL_A_M2:
            raise ValueError(
                "negative_jtot_atol_a_m2 must be the registered "
                f"{REGISTERED_NEGATIVE_JTOT_ATOL_A_M2:g} candidate or None"
            )
    else:
        atol = None

    _validate_forward_configuration(
        request.forward,
        amount_tolerance_mol=amount_tol,
        volume_tolerance_m3=volume_tol,
        max_step_duration=duration,
        var_pts=var_pts,
        positive_current_candidate=positive_current_candidate,
        material_volume_porosity_candidate=material_volume_porosity_candidate,
        negative_jtot_atol_a_m2=atol,
    )

    plan = nominal_rpt_batch_plan(
        request.rpt_cycle, reference, anchor_at_0p1c_discharge=True
    )
    batch = _batch_zero_0p1c_discharge(plan)

    corrected_handoff, corrected_boundary, projection_delta, accepted_handoff = _corrected_wetted_state(
        request, solver_factory=solver_factory, var_pts=var_pts
    )
    request.forward.handoff = corrected_handoff

    try:
        with corrected_spatial_averages():
            coupled = request.forward.run_coupled_rpt_batch(
                batch=batch,
                starting_solution=request.corrected_state.solution,
                starting_state_provenance=request.corrected_state.provenance,
                boundary=corrected_boundary,
                mechanical_lam_increment_mol=lam,
                ec_partial_molar_volume_m3_mol=ec_volume,
            )
    except Exception as exc:
        raise EndpointForwardFailure(
            "endpoint RPT200 0.1C full-discharge batch raised "
            f"{type(exc).__name__}: {exc}; "
            f"detail={_failure_detail(batch=batch, coupled=None)!r}"
        ) from exc

    step_results, _ = _require_completed_batch(
        coupled, batch=batch, amount_tolerance_mol=amount_tol
    )
    forward = coupled["forward"]
    observables = coupled.get("dryout_observables")
    diagnostics = {
        "batch_index": int(batch["batch_index"]),
        "rpt_cycle": int(batch["rpt_cycle"]),
        "initialization_semantics": request.corrected_state.provenance.get(
            "initialization_semantics"
        ),
        "mode_c_rate": float(batch["mode_c_rate"]),
        "kind": batch["kind"],
        "reference_id": batch["reference_id"],
        "step_count": len(step_results),
        "coupled_status": coupled.get("status"),
        "accepted_for_continuation": True,
        "forward_status": forward.get("status"),
        "completed_event_count": forward.get("completed_event_count"),
        "whole_cell_lithium_balance_residual_mol": float(
            coupled["whole_cell_lithium_balance_residual_mol"]
        ),
        "physical_state_valid": (
            observables.get("physical_state_valid")
            if isinstance(observables, Mapping)
            else None
        ),
        "boundary_update_accepted": bool(
            getattr(coupled.get("boundary_update"), "accepted", False)
        ),
        "accepted_handoff": accepted_handoff,
        "candidate_projection_delta": projection_delta,
        "corrected_handoff_delta": projection_delta,
        "step_event_summary": _step_event_summary(batch, forward),
        "observables": _observables_summary(observables),
        "accessible_fraction": float(request.accessible_fraction),
        "material_volume_porosity_candidate": material_volume_porosity_candidate,
        "positive_current_candidate": positive_current_candidate,
        "negative_jtot_atol_a_m2": atol,
        "scope": "single_rpt_batch",
        "source_matched": False,
        "full_rpt_protocol_complete": False,
        "note": (
            "0.1C full_discharge batch only; the 0.5C mode and the remaining "
            "74-step tail were not executed"
        ),
    }
    return {
        "status": "completed",
        "initialization_semantics": request.corrected_state.provenance.get(
            "initialization_semantics"
        ),
        "step_results": step_results,
        "diagnostics": diagnostics,
        "accepted_for_continuation": True,
        "whole_cell_lithium_balance_residual_mol": float(
            coupled["whole_cell_lithium_balance_residual_mol"]
        ),
        "accepted_handoff": accepted_handoff,
        "candidate_projection_delta": projection_delta,
        "corrected_handoff_delta": projection_delta,
        "step_event_summary": _step_event_summary(batch, forward),
    }
