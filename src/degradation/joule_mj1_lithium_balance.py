"""Relative whole-cell lithium balance across one accepted MJ1 ageing batch.

The source RPT100 state has unknown pre-existing SEI, plated/dead lithium and
inactive LAM amounts. This module tracks *increments since that anchor*;
it does not assign those unknown absolute pools a zero physical amount.
"""

from __future__ import annotations

from math import isfinite
from typing import Any, Mapping

from degradation.joule_mj1_dryout_bridge import DryoutBoundary


def reconcile_relative_lithium(
    before: DryoutBoundary,
    after: DryoutBoundary,
    observables: Mapping[str, Any],
    *,
    prior_inactive_lam_increment_mol: float = 0.0,
    prior_balance_residual_mol: float = 0.0,
) -> dict[str, float | bool | str]:
    """Account for accessible Li, external Li, SEI, plating and inactive LAM.

    ``after`` must be an accepted post-mixing dry-out sidecar, while the DFN
    observable endpoints refer to reaction start/end *before* external mixing.
    The cumulative LAM pool records Li removed from active material since the
    RPT100 anchor; it is not returned to cyclable particle concentration.
    """
    if not isinstance(before, DryoutBoundary) or not isinstance(after, DryoutBoundary):
        raise TypeError("explicit pre/post dry-out boundary states are required")
    if observables.get("physical_state_valid") is not True:
        raise ValueError("DFN batch failed its physical state gate")
    values = observables["endpoint_values"]
    losses = observables["loss_increments_mol"]
    particle_start, particle_end = map(float, values["particle_lithium_mol"])
    electrolyte_start, electrolyte_end = map(float, values["electrolyte_lithium_mol"])
    delta_particle = particle_end - particle_start
    delta_jr_liquid = after.jelly_roll_lithium_mol - before.jelly_roll_lithium_mol
    delta_reservoir = after.reservoir_lithium_mol - before.reservoir_lithium_mol
    delta_sei = (
        float(losses["planar_sei_lithium_loss_mol"])
        + float(losses["crack_sei_lithium_loss_mol"])
    )
    delta_plated_dead = float(losses["plating_lithium_loss_mol"])
    delta_inactive_lam = (
        float(losses["negative_lam_lithium_loss_mol"])
        + float(losses["positive_lam_lithium_loss_mol"])
    )
    delta_total_physical = (
        delta_particle + delta_jr_liquid + delta_reservoir
        + delta_sei + delta_plated_dead + delta_inactive_lam
    )
    result = {
        "particle_lithium_change_mol": delta_particle,
        "jelly_roll_liquid_lithium_change_mol": delta_jr_liquid,
        "external_reservoir_lithium_change_mol": delta_reservoir,
        "sei_lithium_pool_change_mol": delta_sei,
        "plated_plus_dead_lithium_pool_change_mol": delta_plated_dead,
        "inactive_lam_lithium_pool_change_mol": delta_inactive_lam,
        "inactive_lam_increment_since_rpt100_anchor_mol": (
            prior_inactive_lam_increment_mol + delta_inactive_lam
        ),
        "whole_cell_lithium_balance_residual_mol": delta_total_physical,
        "cumulative_balance_residual_since_rpt100_anchor_mol": (
            prior_balance_residual_mol + delta_total_physical
        ),
        "dfn_initial_electrolyte_vs_sidecar_mol": (
            electrolyte_start - before.jelly_roll_lithium_mol
        ),
        "dfn_final_electrolyte_vs_postmix_mol": (
            electrolyte_end - after.jelly_roll_lithium_mol
        ),
        "absolute_pre_rpt100_inactive_lam_inventory_known": False,
        "lam_pool_is_cyclable": False,
        "pool_scope": "increments_since_cell_1_rpt100_anchor",
    }
    if any(not isfinite(value) for value in result.values() if isinstance(value, float)):
        raise ValueError("nonfinite whole-cell lithium balance")
    return result
