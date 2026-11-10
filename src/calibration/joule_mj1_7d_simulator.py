"""Conditional cell-1 7D candidate simulation adapter.

This thin layer reuses the registered RPT100 parameter anchor, fixed-parameter
builder, cell-1 trajectory runner, and observation prediction builder. It does
not sample parameters or manage checkpoints.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict
import math
from typing import Any

import numpy as np

from degradation.joule_mj1_7d_comparison import (
    build_cell_1_7d_candidate_prediction_from_trajectory,
    compare_cell_1_7d_candidate_prediction,
)
from degradation.joule_mj1_7d_fixed_parameters import (
    Cell1RPT10011DDraw,
    PyBaMMFunctionHypothesis,
    RPT100MechanisticInitialState,
    RPT100ReservoirState,
    build_joule_mj1_7d_fixed_parameter_candidate,
)
from degradation.joule_mj1_7d_forward import (
    PARAMETER_VALUES_STATE_KIND,
    RPT100_EFFECTIVE_FULL_CHARGE_EVENT,
    RPT100_EFFECTIVE_STATE_SEMANTICS,
)
from degradation.joule_mj1_trajectory import run_cell_1_nominal_trajectory
from degradation.joule_mj1_wetted_domain import SolidLithiumInventory
from degradation.joule_mj1_wetted_domain_boundary import AccessibleDomainBoundary
from degradation.li2025_7d_parameters import PARAMETER_ORDER


_REGISTERED_NEGATIVE_JTOT_ATOL_A_M2 = 1e-10


def simulate_cell_1_7d_candidate(
    *,
    log10_7d_values: Sequence[float] | Mapping[str, float],
    eleven_d_draw: Cell1RPT10011DDraw,
    mechanistic_state: RPT100MechanisticInitialState,
    reservoir_state: RPT100ReservoirState,
    seven_d_role: str,
    plating_state_scale_mol_m3: float,
    function_overrides: Mapping[str, PyBaMMFunctionHypothesis],
    initial_boundary: AccessibleDomainBoundary,
    reference: Mapping[str, Any],
    method_contract: Mapping[str, Any],
    observed: Mapping[str, Any],
    solver_factory: Callable[[], Any],
    max_step_duration: str | float,
    var_pts: Mapping[str, int],
    amount_tolerance_mol: float,
    volume_tolerance_m3: float,
    ec_partial_molar_volume_m3_mol: float,
    positive_current_candidate: bool,
    material_volume_porosity_candidate: bool,
    negative_jtot_atol_a_m2: float | None,
    on_accepted_step: Callable[[Mapping[str, Any], Any], None] | None = None,
    publish_progress: Callable[[Mapping[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Build one independent φ candidate and predict its accepted trajectory.

    The caller supplies the already verified draw and fixed RPT100 hidden-state,
    reservoir, method, reference, and solver inputs. Every call assembles a new
    ``ParameterValues`` candidate and starts from the RPT100 parameter anchor;
    this API deliberately has no native-state or checkpoint argument.
    """
    if not isinstance(eleven_d_draw, Cell1RPT10011DDraw):
        raise TypeError("an explicitly verified 11D draw is required")
    if (eleven_d_draw.draw_index != 942 or eleven_d_draw.cell_id != 1
            or eleven_d_draw.rpt_cycle != 100):
        raise ValueError("the registered fixed condition requires cell-1 RPT100 draw 942")
    if not isinstance(mechanistic_state, RPT100MechanisticInitialState):
        raise TypeError("explicit fixed RPT100 mechanistic initial conditions are required")
    if not isinstance(reservoir_state, RPT100ReservoirState):
        raise TypeError("explicit fixed RPT100 reservoir state is required")
    if not isinstance(initial_boundary, AccessibleDomainBoundary):
        raise TypeError("an explicit fixed RPT100 accessible-domain boundary is required")
    if not _boundary_matches_reservoir_anchor(initial_boundary, reservoir_state):
        raise ValueError("initial boundary differs from the fixed RPT100 reservoir anchor")
    if not isinstance(function_overrides, Mapping):
        raise TypeError("fixed, provenance-labelled model function overrides are required")
    if not isinstance(reference, Mapping) or not isinstance(method_contract, Mapping):
        raise TypeError("registered RPT reference and method contract mappings are required")
    if not isinstance(observed, Mapping):
        raise TypeError("verified observation metadata is required for masked prediction")
    if not callable(solver_factory):
        raise TypeError("the registered solver factory must be callable")
    if type(positive_current_candidate) is not bool or type(material_volume_porosity_candidate) is not bool:
        raise TypeError("candidate identity flags must be explicit booleans")
    if positive_current_candidate is not True or material_volume_porosity_candidate is not True:
        raise ValueError("this adapter requires the registered positive-current material candidate")
    if (isinstance(negative_jtot_atol_a_m2, bool)
            or not isinstance(negative_jtot_atol_a_m2, (int, float, np.integer, np.floating))
            or not math.isfinite(float(negative_jtot_atol_a_m2))
            or float(negative_jtot_atol_a_m2) != _REGISTERED_NEGATIVE_JTOT_ATOL_A_M2):
        raise ValueError("this adapter requires the registered 1e-10 negative-jtot atol candidate")
    if on_accepted_step is not None and not callable(on_accepted_step):
        raise TypeError("on_accepted_step must be callable")
    if publish_progress is not None and not callable(publish_progress):
        raise TypeError("publish_progress must be callable")

    vector = _ordered_log10_vector(log10_7d_values)
    candidate = build_joule_mj1_7d_fixed_parameter_candidate(
        eleven_d_draw=eleven_d_draw,
        mechanistic_state=mechanistic_state,
        reservoir_state=reservoir_state,
        seven_d_log10_values=vector,
        seven_d_role=seven_d_role,
        plating_state_scale_mol_m3=plating_state_scale_mol_m3,
        function_overrides=function_overrides,
    )
    if candidate.draw_index != 942 or not candidate.parameter_keys_complete_for_audited_dfn:
        raise ValueError("fixed-parameter candidate does not qualify draw 942 for the audited DFN")
    if (candidate.seven_d_role != seven_d_role
            or not np.array_equal(np.asarray(candidate.seven_d_log10_values), np.asarray(vector))):
        raise ValueError("fixed-parameter assembly changed the explicit 7D vector or role")

    trajectory = run_cell_1_nominal_trajectory(
        reference=reference,
        starting_state_provenance={
            "cell_id": 1,
            "rpt_cycle": 100,
            "completed_event": RPT100_EFFECTIVE_FULL_CHARGE_EVENT,
            "state_kind": PARAMETER_VALUES_STATE_KIND,
            "state_semantics": RPT100_EFFECTIVE_STATE_SEMANTICS,
            "complete_7d_initial_conditions": True,
            "material_volume_porosity_candidate": True,
            "source": "calibration.joule_mj1_7d_simulator fixed draw-942 candidate",
        },
        boundary=initial_boundary,
        mechanical_lam_increment_mol=0.0,
        full_parameter_values=candidate.parameter_values,
        log10_7d_parameters=vector,
        solver_factory=solver_factory,
        max_step_duration=max_step_duration,
        var_pts=var_pts,
        amount_tolerance_mol=amount_tolerance_mol,
        volume_tolerance_m3=volume_tolerance_m3,
        ec_partial_molar_volume_m3_mol=ec_partial_molar_volume_m3_mol,
        method_contract=method_contract,
        observed=observed,
        end_cycle=500,
        completed_rpt200_checkpoint=None,
        positive_current_candidate=positive_current_candidate,
        material_volume_porosity_candidate=material_volume_porosity_candidate,
        negative_jtot_atol_a_m2=negative_jtot_atol_a_m2,
        on_accepted_step=on_accepted_step,
        publish_progress=publish_progress,
    )
    prediction = build_cell_1_7d_candidate_prediction_from_trajectory(
        observed, trajectory, reference_voltages=reference,
    )
    comparison = compare_cell_1_7d_candidate_prediction(
        observed, prediction, require_complete=False, reference_voltages=reference,
    )
    return {
        "status": trajectory["status"],
        "candidate_identity": {
            "cell_id": 1,
            "rpt_cycle": 100,
            "draw_index": candidate.draw_index,
            "parameter_semantics": eleven_d_draw.parameter_semantics,
            "parameter_names": list(eleven_d_draw.parameter_names),
            "physical_values": list(eleven_d_draw.physical_values),
            "source_member": eleven_d_draw.source_member,
            "posterior_sha256": eleven_d_draw.posterior_sha256,
            "observation_sha256": eleven_d_draw.observation_sha256,
            "training_manifest_sha256": eleven_d_draw.training_manifest_sha256,
            "seven_d_role": candidate.seven_d_role,
            "seven_d_log10_values": list(candidate.seven_d_log10_values),
            "mechanistic_state": asdict(mechanistic_state),
            "reservoir_state": asdict(reservoir_state),
            "initial_boundary": asdict(initial_boundary),
            "plating_state_scale_mol_m3": float(plating_state_scale_mol_m3),
            "function_hypotheses": {
                name: {
                    "source_reference": item.source_reference,
                    "status": item.status,
                    "rationale": item.rationale,
                }
                for name, item in function_overrides.items()
            },
            "positive_current_candidate": True,
            "material_volume_porosity_candidate": True,
            "negative_jtot_atol_a_m2": _REGISTERED_NEGATIVE_JTOT_ATOL_A_M2,
        },
        "conditioned_prefix_not_simulated": True,
        "eleven_d_uncertainty_propagated": False,
        "hidden_state_uncertainty_propagated": False,
        "initial_inventory_policy": "reassemble_for_each_phi_from_fixed_physical_coordinates",
        "likelihood_defined": False,
        "trajectory": trajectory,
        "prediction": prediction,
        "comparison": comparison,
        "source_matched": False,
        "parameter_truth_available": False,
        "verdict_emitted": False,
    }


def _ordered_log10_vector(values: Sequence[float] | Mapping[str, float]) -> tuple[float, ...]:
    try:
        if isinstance(values, Mapping):
            if set(values) != set(PARAMETER_ORDER):
                raise ValueError("named 7D vector must match the registered parameter order")
            raw = [values[name] for name in PARAMETER_ORDER]
        else:
            raw = values
        vector = tuple(float(value) for value in raw)
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("log10_7d_values must be the registered finite seven-coordinate vector") from exc
    if len(vector) != 7 or not all(math.isfinite(value) for value in vector):
        raise ValueError("log10_7d_values must be the registered finite seven-coordinate vector")
    return vector


def _boundary_matches_reservoir_anchor(
    boundary: AccessibleDomainBoundary,
    reservoir: RPT100ReservoirState,
) -> bool:
    local = boundary.local
    expected = (
        (boundary.accessible_fraction, 1.0),
        (boundary.dry_pore_volume_m3, 0.0),
        (local.pore_volume_m3, reservoir.jelly_roll_electrolyte_volume_m3),
        (local.jelly_roll_liquid_volume_m3, reservoir.jelly_roll_electrolyte_volume_m3),
        (local.reservoir_volume_m3, reservoir.external_reservoir_volume_m3),
        (local.jelly_roll_lithium_mol, reservoir.jelly_roll_lithium_mol),
        (local.jelly_roll_ec_mol, reservoir.jelly_roll_ec_mol),
        (local.reservoir_lithium_mol, reservoir.external_reservoir_lithium_mol),
        (local.reservoir_ec_mol, reservoir.external_reservoir_ec_mol),
        (local.effective_wetted_fraction, reservoir.effective_wetted_fraction),
    )
    return (
        all(math.isclose(float(actual), float(wanted), rel_tol=0.0, abs_tol=0.0)
            for actual, wanted in expected)
        and boundary.dry_solid_increment == SolidLithiumInventory(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    )


def simulate_interval_candidate(*, eleven_d_draw, end_rpt_cycle, log10_7d_values,
                                mechanistic_state, reservoir_state, function_overrides,
                                plating_state_scale_mol_m3,
                                seven_d_role="explicit_prior_draw",
                                on_full_charge_state=None, **trajectory_inputs):
    """Run one adjacent interval from its own SBI state, with no parameter truth.

    Hidden mechanism/reservoir coordinates remain caller-supplied hypotheses.
    Each candidate is assembled afresh; no evolved cell-1 state is substituted.
    """
    from degradation.joule_mj1_trajectory import run_nominal_trajectory

    start = eleven_d_draw.rpt_cycle
    if end_rpt_cycle != start + 100:
        raise ValueError("an adjacent RPT interval must span 100 cycles")
    reference = trajectory_inputs["reference"]
    if reference["cell_id"] != eleven_d_draw.cell_id:
        raise ValueError("SBI initial state and Fresh reference must identify the same cell")
    candidate = build_joule_mj1_7d_fixed_parameter_candidate(
        eleven_d_draw=eleven_d_draw, mechanistic_state=mechanistic_state,
        reservoir_state=reservoir_state, seven_d_log10_values=log10_7d_values,
        seven_d_role=seven_d_role, function_overrides=function_overrides,
        plating_state_scale_mol_m3=plating_state_scale_mol_m3,
    )
    return run_nominal_trajectory(
        start_rpt_cycle=start, end_cycle=end_rpt_cycle,
        starting_state_provenance={
            "cell_id": eleven_d_draw.cell_id, "rpt_cycle": start,
            "completed_event": f"rpt{start}_effective_full_charge_state",
            "state_kind": PARAMETER_VALUES_STATE_KIND,
            "state_semantics": f"rpt{start}_effective_state_plus_explicit_7d_degradation_initial_conditions",
            "complete_7d_initial_conditions": True,
            "source": eleven_d_draw.source_member + "; SBI posterior mean, not truth",
        },
        full_parameter_values=candidate.parameter_values,
        log10_7d_parameters=log10_7d_values,
        mechanical_lam_increment_mol=0.0,
        on_full_charge_state=on_full_charge_state,
        **trajectory_inputs,
    )
