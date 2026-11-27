"""Map one completed MJ1 DFN batch into the explicit Li/EC reservoir ledger.

This is a cycle-boundary transfer hypothesis. It keeps fixed MJ1 geometry,
uses model amounts only once, and records all numerical balance residuals.
The returned wetting fraction can be passed to the next DFN batch, but this
bridge alone does not change a solved trajectory or establish Li2025 equivalence.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from numbers import Real
from typing import Any, Mapping

from mscc_simulation.dryout import (
    DryoutConsumption,
    JouleMj1DryoutBatch,
    JouleMj1DryoutState,
    JouleMj1DryoutUpdate,
    update_joule_mj1_dryout,
)


@dataclass(frozen=True)
class DryoutBoundary:
    """External post-mixing state, separate from PyBaMM's structural porosity."""

    pore_volume_m3: float
    jelly_roll_liquid_volume_m3: float
    reservoir_volume_m3: float
    jelly_roll_lithium_mol: float
    jelly_roll_ec_mol: float
    reservoir_lithium_mol: float
    reservoir_ec_mol: float
    effective_wetted_fraction: float

    @classmethod
    def from_seed(cls, seed: Mapping[str, Any]) -> "DryoutBoundary":
        fraction = float(seed["effective_wetted_fraction"])
        liquid = float(seed["jelly_roll_electrolyte_volume_m3"])
        if not isfinite(fraction) or not 0 < fraction <= 1 or not isfinite(liquid) or liquid <= 0:
            raise ValueError("explicit dry-out seed has invalid liquid volume or wetting")
        return cls(
            pore_volume_m3=liquid / fraction,
            jelly_roll_liquid_volume_m3=liquid,
            reservoir_volume_m3=float(seed["external_reservoir_volume_m3"]),
            jelly_roll_lithium_mol=float(seed["jelly_roll_lithium_mol"]),
            jelly_roll_ec_mol=float(seed["jelly_roll_ec_mol"]),
            reservoir_lithium_mol=float(seed["external_reservoir_lithium_mol"]),
            reservoir_ec_mol=float(seed["external_reservoir_ec_mol"]),
            effective_wetted_fraction=fraction,
        )

    @classmethod
    def from_accepted(cls, state: JouleMj1DryoutState) -> "DryoutBoundary":
        return cls(
            pore_volume_m3=state.pore_volume_m3,
            jelly_roll_liquid_volume_m3=state.jelly_roll_liquid_volume_m3,
            reservoir_volume_m3=state.reservoir_volume_m3,
            jelly_roll_lithium_mol=state.jelly_roll_lithium_mol,
            jelly_roll_ec_mol=state.jelly_roll_ec_mol,
            reservoir_lithium_mol=state.reservoir_lithium_mol,
            reservoir_ec_mol=state.reservoir_ec_mol,
            effective_wetted_fraction=state.effective_wetted_fraction,
        )


def advance_dryout_boundary(
    boundary: DryoutBoundary,
    observables: Mapping[str, Any],
    *,
    sei_partial_molar_volume_m3_mol: float,
    lithium_metal_partial_molar_volume_m3_mol: float,
    ec_partial_molar_volume_m3_mol: float,
    amount_tolerance_mol: float,
    volume_tolerance_m3: float,
    reaction_lithium_identity_policy: str = "reject",
    metal_porosity_lambda: float = 1.0,
) -> tuple[JouleMj1DryoutBatch, JouleMj1DryoutUpdate]:
    """Check one source-backed reaction stage and independent mixing candidate.

    Assumptions are explicit: one EC mole per SEI lithium mole for both planar
    and crack SEI, half an SEI mole per lithium mole in the solid-volume term,
    and ``metal_porosity_lambda`` times net plated-plus-dead lithium pool change
    times the registered lithium metal partial molar volume for pore-occupying
    solid displacement. Plating does not consume EC in this ledger.
    """
    if not isinstance(boundary, DryoutBoundary):
        raise TypeError("a prior explicit dry-out boundary is required")
    metal_volume = lithium_metal_partial_molar_volume_m3_mol
    if (
        isinstance(metal_volume, bool)
        or type(metal_volume).__name__ == "bool_"
        or not isinstance(metal_volume, Real)
        or not isfinite(float(metal_volume))
        or float(metal_volume) <= 0
    ):
        raise ValueError(
            "lithium metal partial molar volume must be finite and positive"
        )
    if (
        isinstance(metal_porosity_lambda, bool)
        or type(metal_porosity_lambda).__name__ == "bool_"
        or not isinstance(metal_porosity_lambda, Real)
    ):
        raise TypeError("metal_porosity_lambda must be a finite real number in [0, 1]")
    lam = float(metal_porosity_lambda)
    if not isfinite(lam) or not 0.0 <= lam <= 1.0:
        raise ValueError("metal_porosity_lambda must be finite and in [0, 1]")
    if observables.get("physical_state_valid") is not True:
        raise ValueError("DFN cycle failed its physical state gate")
    pore_before, pore_after = map(float, observables["pore_volume_m3"])
    endpoints = observables["endpoint_values"]
    losses = observables["loss_increments_mol"]
    if abs(boundary.pore_volume_m3 - pore_before) > volume_tolerance_m3:
        raise ValueError("prior physical pore capacity differs from new DFN start")
    if abs(
        boundary.jelly_roll_liquid_volume_m3
        - pore_before * boundary.effective_wetted_fraction
    ) > volume_tolerance_m3:
        raise ValueError("prior jelly-roll liquid volume differs from new DFN pore capacity")
    electrolyte_before, electrolyte_after = map(float, endpoints["electrolyte_lithium_mol"])
    if abs(boundary.jelly_roll_lithium_mol - electrolyte_before) > amount_tolerance_mol:
        raise ValueError("prior jelly-roll lithium differs from new DFN start")
    planar = float(losses["planar_sei_lithium_loss_mol"])
    crack = float(losses["crack_sei_lithium_loss_mol"])
    plated_dead_net = float(losses["plating_lithium_loss_mol"])
    lam_loss = (
        float(losses["negative_lam_lithium_loss_mol"])
        + float(losses["positive_lam_lithium_loss_mol"])
    )
    particle_before, particle_after = map(float, endpoints["particle_lithium_mol"])
    other_pool_change = (
        particle_after - particle_before
        + plated_dead_net
        + lam_loss
    )
    sei_volume = float(sei_partial_molar_volume_m3_mol)
    ec_volume = float(ec_partial_molar_volume_m3_mol)
    full_metal_solid_volume = plated_dead_net * float(metal_volume)
    plated_dead_solid_volume = lam * full_metal_solid_volume
    ec_postreaction = boundary.jelly_roll_ec_mol - planar - crack

    # Build the proposed reservoir state independently of the validator below.
    jr_before = pore_before * boundary.effective_wetted_fraction
    unmixed_jr = jr_before - (planar + crack) * ec_volume
    need = pore_after - unmixed_jr
    added = min(max(need, 0.0), boundary.reservoir_volume_m3)
    squeezed = max(-need, 0.0)
    if added and boundary.reservoir_volume_m3 <= 0:
        raise ValueError("cannot draw liquid from a zero-volume reservoir")
    if squeezed and unmixed_jr <= 0:
        raise ValueError("cannot squeeze liquid from an empty jelly roll")
    reservoir_draw_fraction = (
        added / boundary.reservoir_volume_m3 if added else 0.0
    )
    # Match the validator's amount-times-volume-fraction ordering.
    added_li = boundary.reservoir_lithium_mol * reservoir_draw_fraction
    added_ec = boundary.reservoir_ec_mol * reservoir_draw_fraction
    squeezed_li = squeezed * electrolyte_after / unmixed_jr if squeezed else 0.0
    squeezed_ec = squeezed * ec_postreaction / unmixed_jr if squeezed else 0.0
    batch = JouleMj1DryoutBatch(
        pore_volume_before_m3=pore_before,
        pore_volume_after_m3=pore_after,
        effective_wetted_fraction_before=boundary.effective_wetted_fraction,
        reservoir_volume_before_m3=boundary.reservoir_volume_m3,
        reservoir_lithium_before_mol=boundary.reservoir_lithium_mol,
        reservoir_ec_before_mol=boundary.reservoir_ec_mol,
        jelly_roll_lithium_before_reaction_mol=boundary.jelly_roll_lithium_mol,
        jelly_roll_lithium_after_reaction_before_mixing_mol=electrolyte_after,
        jelly_roll_ec_before_reaction_mol=boundary.jelly_roll_ec_mol,
        jelly_roll_ec_after_reaction_before_mixing_mol=ec_postreaction,
        planar_sei=DryoutConsumption(planar, planar, 0.5 * planar * sei_volume),
        crack_sei=DryoutConsumption(crack, crack, 0.5 * crack * sei_volume),
        other_lithium_pool_change_mol=other_pool_change,
        plated_lithium_solid_volume_change_m3=plated_dead_solid_volume,
        other_solid_volume_change_m3=0.0,
        sei_partial_molar_volume_m3_mol=sei_volume,
        ec_partial_molar_volume_m3_mol=ec_volume,
        reservoir_volume_after_candidate_m3=(
            boundary.reservoir_volume_m3 - added + squeezed
        ),
        reservoir_lithium_after_candidate_mol=(
            boundary.reservoir_lithium_mol - added_li + squeezed_li
        ),
        reservoir_ec_after_candidate_mol=(
            boundary.reservoir_ec_mol - added_ec + squeezed_ec
        ),
        volume_tolerance_m3=volume_tolerance_m3,
        amount_tolerance_mol=amount_tolerance_mol,
        source_test_v_policy="record_only",
        reaction_lithium_identity_policy=reaction_lithium_identity_policy,
        metal_porosity_lambda=lam,
        full_metal_solid_volume_change_m3=full_metal_solid_volume,
    )
    return batch, update_joule_mj1_dryout(batch)
