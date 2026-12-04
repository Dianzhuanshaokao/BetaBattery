"""MSCC-specific assembly of shared, protocol-neutral endpoint states."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

from mscc_simulation.endpoint_initial_state import (
    _ENDPOINT_EXPLICIT_ENGINE_KEYS,
    _ENDPOINT_EXPLICIT_RPT_KEYS,
    _endpoint_qv_diagnostic,
    prepare_post_rpt_state,
)
from mscc_simulation.mscc_engine import JouleMj1MSCCEngine
from mscc_simulation.rpt_protocol import run_nominal_rpt
from mscc_simulation.wetted_domain_boundary import AccessibleDomainBoundary
from mscc_simulation.wetted_domain_forward import WettedDomainHandoff


def run_endpoint_rpt_and_prepare(
    request: EndpointStateMappingRequest,
    *,
    forward: Any,
    accessible_fraction: float,
    reference: Mapping[str, Any],
    rpt_run_kwargs: Mapping[str, Any],
    engine_kwargs: Mapping[str, Any],
) -> dict[str, Any]:
    """Run shared post-RPT preparation and assemble the MSCC engine."""
    prepared = prepare_post_rpt_state(
        request,
        forward=forward,
        accessible_fraction=accessible_fraction,
        reference=reference,
        rpt_run_kwargs=rpt_run_kwargs,
        engine_kwargs=engine_kwargs,
    )
    if prepared.status != "completed":
        return {
            "status": "rpt_failed",
            "failure_message": prepared.failure_message,
            "rpt": prepared.rpt,
            "corrected": prepared.corrected,
            "initialization_semantics": prepared.initialization_semantics,
            "accepted_handoff": prepared.accepted_handoff,
            "candidate_projection_delta": prepared.candidate_projection_delta,
            "corrected_handoff_delta": prepared.candidate_projection_delta,
        }
    engine = JouleMj1MSCCEngine.from_rpt_endpoint(
        native_state=(
            prepared.candidate_engine_state
            if prepared.candidate_engine_state is not None
            else prepared.native_state
        ),
        boundary=prepared.boundary,
        mechanical_lam_increment_mol=prepared.mechanical_lam_increment_mol,
        pending_handoff=prepared.pending_handoff,
        zero_anchor_discharge_capacity_ah=prepared.zero_anchor_discharge_capacity_ah,
        model_time_s=prepared.model_time_s,
        state_provenance=prepared.state_provenance,
        **dict(prepared.engine_diagnostic_kwargs),
        **dict(prepared.engine_kwargs),
    )
    if hasattr(engine, "__dict__") or hasattr(type(engine), "_baseline_0p1c_discharge_capacity_ah"):
        engine._baseline_0p1c_discharge_capacity_ah = prepared.baseline_0p1c_discharge_capacity_ah
    workflow = {
        "status": "completed",
        "corrected": prepared.corrected,
        "rpt": prepared.rpt,
        "engine": engine,
        "anchor": prepared.zero_anchor_discharge_capacity_ah,
        "anchor_delta_capacity_ah": prepared.baseline_0p1c_discharge_capacity_ah,
        "model_time_s": prepared.model_time_s,
        "qv_diagnostic": prepared.qv_diagnostic,
        "initialization_semantics": prepared.initialization_semantics,
        "accepted_handoff": prepared.accepted_handoff,
        "candidate_projection_delta": prepared.candidate_projection_delta,
        "corrected_handoff_delta": prepared.candidate_projection_delta,
        "engine_candidate_handoff_rebind": prepared.engine_candidate_handoff_rebind,
    }
    if prepared.equation_diagnostic is not None:
        workflow.update({
            "equation_diagnostic_reservoir_injection": prepared.reservoir_injection,
            "equation_diagnostic": prepared.equation_diagnostic.as_record(),
        })
    return workflow

def run_bol_rpt_and_prepare(
    *,
    cell_id: int,
    rpt_cycle: int,
    reference: Mapping[str, Any],
    observation_qv: Any | None,
    candidate: Any,
    boundary: AccessibleDomainBoundary,
    handoff: WettedDomainHandoff,
    mechanical_lam_increment_mol: float,
    rpt_run_kwargs: Mapping[str, Any],
    engine_kwargs: Mapping[str, Any],
    nominal_rpt_runner: Any | None = None,
) -> dict[str, Any]:
    """Mode B cold-start from external 0.1C Q-V + inferred 11D BOL ParameterValues.

    Initializes the conserved wetted-domain PyBaMM state via the coupled 0.1C
    anchor + 0.5C RPT tail (``starting_solution=None, anchor_at_0p1c_discharge=True``)
    and returns a prepared-ready :class:`JouleMj1MSCCEngine` without a prior
    ``native_state.pkl``.
    """
    from mscc_simulation.ageing_forward import PARAMETER_VALUES_STATE_KIND
    if isinstance(cell_id, bool) or not isinstance(cell_id, int) or cell_id <= 0:
        raise ValueError(f"cell_id must be a positive integer, got {cell_id!r}")
    if isinstance(rpt_cycle, bool) or not isinstance(rpt_cycle, int) or rpt_cycle < 0:
        raise ValueError(f"rpt_cycle must be a non-negative integer, got {rpt_cycle!r}")

    duplicates = sorted(set(rpt_run_kwargs) & _ENDPOINT_EXPLICIT_RPT_KEYS)
    if duplicates:
        raise ValueError(f"rpt_run_kwargs may not override explicit keys: {duplicates}")
    eng_dups = sorted(set(engine_kwargs) & _ENDPOINT_EXPLICIT_ENGINE_KEYS)
    if eng_dups:
        raise ValueError(f"engine_kwargs may not override explicit keys: {eng_dups}")

    starting_prov = {
        "cell_id": int(cell_id),
        "rpt_cycle": int(rpt_cycle),
        "completed_event": f"rpt{int(rpt_cycle)}_effective_full_charge_state",
        "state_kind": PARAMETER_VALUES_STATE_KIND,
        "state_semantics": f"rpt{int(rpt_cycle)}_effective_state_plus_explicit_7d_degradation_initial_conditions",
        "complete_7d_initial_conditions": True,
        "material_volume_porosity_candidate": bool(rpt_run_kwargs.get("material_volume_porosity_candidate", True)),
        "source": "mscc_simulation.mscc_endpoint_runtime.run_bol_rpt_and_prepare",
    }
    rpt_kwargs = dict(rpt_run_kwargs)
    rpt_kwargs.setdefault("boundary", boundary)
    rpt_kwargs.setdefault("handoff", handoff)
    rpt_kwargs.setdefault("mechanical_lam_increment_mol", float(mechanical_lam_increment_mol))
    rpt_kwargs.update(
        rpt_cycle=int(rpt_cycle),
        reference=reference,
        starting_solution=None,
        starting_state_provenance=starting_prov,
        anchor_at_0p1c_discharge=True,
    )
    runner = nominal_rpt_runner or run_nominal_rpt
    rpt = runner(**rpt_kwargs)
    if rpt.get("status") != "completed":
        return {
            "status": "rpt_failed",
            "failure_message": rpt.get("failure_message"),
            "rpt": rpt,
            "corrected": None,
            "initialization_semantics": "bol_11d_snapshot_wetted_domain_anchor",
            "accepted_handoff": None,
            "candidate_projection_delta": None,
            "corrected_handoff_delta": None,
        }
    try:
        anchor = float(
            rpt["batches"][0]["forward"]["step_results"][-1]["discharge_capacity_ah"][-1]
        )
    except (KeyError, IndexError, TypeError, ValueError) as exc:
        raise ValueError("BOL RPT anchor tail has no finite 0.1C discharge capacity") from exc
    if not math.isfinite(anchor):
        raise ValueError("BOL RPT anchor tail has no finite 0.1C discharge capacity")
    model_time_s = float(rpt.get("completed_model_time_s", 0.0))
    engine_init = dict(engine_kwargs)
    engine_init.setdefault("candidate", candidate)
    engine = JouleMj1MSCCEngine.from_rpt_endpoint(
        native_state=rpt["continuation_solution"],
        boundary=rpt["final_boundary"],
        mechanical_lam_increment_mol=rpt["mechanical_lam_increment_mol"],
        pending_handoff=rpt["final_handoff"],
        zero_anchor_discharge_capacity_ah=anchor,
        model_time_s=model_time_s,
        state_provenance=rpt["continuation_state_provenance"],
        **engine_init,
    )
    qv_diagnostic = _endpoint_qv_diagnostic(
        rpt["batches"][0]["forward"]["step_results"], observation_qv
    )
    baseline_cap = (
        float(qv_diagnostic["model_capacity_ah"])
        if qv_diagnostic.get("status") == "completed"
        and qv_diagnostic.get("model_capacity_ah") is not None
        else float(anchor)
    )
    if hasattr(engine, "__dict__") or hasattr(type(engine), "_baseline_0p1c_discharge_capacity_ah"):
        engine._baseline_0p1c_discharge_capacity_ah = baseline_cap
    return {
        "status": "completed",
        "corrected": None,
        "rpt": rpt,
        "engine": engine,
        "anchor": anchor,
        "anchor_delta_capacity_ah": baseline_cap,
        "model_time_s": model_time_s,
        "qv_diagnostic": qv_diagnostic,
        "initialization_semantics": "bol_11d_snapshot_wetted_domain_anchor",
        "accepted_handoff": None,
        "candidate_projection_delta": None,
        "corrected_handoff_delta": None,
    }
