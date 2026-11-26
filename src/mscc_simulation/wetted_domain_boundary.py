"""Cycle-boundary bookkeeping for a shrinking accessible MJ1 domain.

The external dry-out ledger owns the reaction and reservoir balance. This
module only converts its accepted, possibly partially wetted old-domain state
into a smaller fully wetted accessible domain, and records the excluded pore
and solid inventories. It does not rescale reaction amounts or solve a DFN.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from numbers import Real
from typing import Any, Mapping

from mscc_simulation.dryout_bridge import (
    DryoutBoundary,
    advance_dryout_boundary,
)
from mscc_simulation.dryout import (
    JouleMj1DryoutBatch,
    JouleMj1DryoutUpdate,
)
from mscc_simulation.wetted_domain import (
    SolidDomainTransfer,
    SolidLithiumInventory,
    transfer_solid_to_dry_domain,
)


@dataclass(frozen=True)
class AccessibleDomainBoundary:
    """Explicit accessible-domain state anchored at the caller's RPT100 state.

    ``dry_pore_volume_m3`` and ``dry_solid_increment`` contain only increments
    accumulated after that explicit anchor. Unknown pre-anchor dry inventory
    is not represented as a physical zero. ``local`` is normalized to the
    accessible domain and therefore must be completely liquid-filled.
    """

    accessible_fraction: float
    dry_pore_volume_m3: float
    local: DryoutBoundary
    dry_solid_increment: SolidLithiumInventory

    def __post_init__(self) -> None:
        fraction = _finite_real_value(self.accessible_fraction, "accessible_fraction")
        dry_pore = _finite_real_value(self.dry_pore_volume_m3, "dry_pore_volume_m3")
        if not 0 < fraction <= 1:
            raise ValueError("accessible_fraction must be in (0, 1]")
        if dry_pore < 0:
            raise ValueError("dry_pore_volume_m3 must be nonnegative")
        if not isinstance(self.local, DryoutBoundary):
            raise TypeError("local must be a DryoutBoundary")
        if not isinstance(self.dry_solid_increment, SolidLithiumInventory):
            raise TypeError("dry_solid_increment must be a SolidLithiumInventory")

        local_values = {
            name: _finite_real_value(getattr(self.local, name), f"local.{name}")
            for name in (
                "pore_volume_m3",
                "jelly_roll_liquid_volume_m3",
                "reservoir_volume_m3",
                "jelly_roll_lithium_mol",
                "jelly_roll_ec_mol",
                "reservoir_lithium_mol",
                "reservoir_ec_mol",
                "effective_wetted_fraction",
            )
        }
        if local_values["pore_volume_m3"] <= 0:
            raise ValueError("local.pore_volume_m3 must be positive")
        for name in (
            "jelly_roll_liquid_volume_m3",
            "reservoir_volume_m3",
            "jelly_roll_lithium_mol",
            "jelly_roll_ec_mol",
            "reservoir_lithium_mol",
            "reservoir_ec_mol",
        ):
            if local_values[name] < 0:
                raise ValueError(f"local.{name} must be nonnegative")
        if local_values["effective_wetted_fraction"] != 1.0:
            raise ValueError("local boundary must be fully wetted")
        if local_values["jelly_roll_liquid_volume_m3"] != local_values["pore_volume_m3"]:
            raise ValueError("fully wetted local liquid volume must equal local pore volume")
        if local_values["reservoir_volume_m3"] == 0 and (
            local_values["reservoir_lithium_mol"] != 0
            or local_values["reservoir_ec_mol"] != 0
        ):
            raise ValueError("zero-volume reservoir must have zero Li and EC amounts")

        object.__setattr__(self, "accessible_fraction", fraction)
        object.__setattr__(self, "dry_pore_volume_m3", dry_pore)


@dataclass(frozen=True)
class AccessibleDomainBoundaryUpdate:
    """Dry-out batch/update plus the optional normalized next boundary."""

    accepted: bool
    state: AccessibleDomainBoundary | None
    external_batch: JouleMj1DryoutBatch | None
    external_update: JouleMj1DryoutUpdate | None
    solid_transfer: SolidDomainTransfer | None
    diagnostics: Mapping[str, float | None]
    rejection_reasons: tuple[str, ...]
    source_dfn_end_liquid_lithium_mol: float | None
    target_mixed_liquid_lithium_mol: float | None


def advance_accessible_domain_boundary(
    boundary: AccessibleDomainBoundary,
    observables: Mapping[str, Any],
    wetted_solid_end: SolidLithiumInventory,
    *,
    sei_partial_molar_volume_m3_mol: float,
    lithium_metal_partial_molar_volume_m3_mol: float,
    ec_partial_molar_volume_m3_mol: float,
    amount_tolerance_mol: float,
    volume_tolerance_m3: float,
    reaction_lithium_identity_policy: str = "reject",
    metal_porosity_lambda: float = 1.0,
    metal_porosity_reference_profile: Any | None = None,
) -> AccessibleDomainBoundaryUpdate:
    """Advance one explicit boundary without rescaling its domain ledger twice.

    ``observables['pore_volume_m3']`` is interpreted in the old accessible
    domain. Lithium and loss increments are already totals for that domain and
    are passed unchanged to :func:`advance_dryout_boundary`.
    """
    if not isinstance(boundary, AccessibleDomainBoundary):
        raise TypeError("boundary must be an AccessibleDomainBoundary")

    try:
        # This ledger is authoritative for reaction losses and reservoir mixing.
        dryout_kwargs = {}
        if float(metal_porosity_lambda) != 1.0 or metal_porosity_reference_profile is not None:
            dryout_kwargs = {
                "metal_porosity_lambda": float(metal_porosity_lambda),
                "metal_porosity_reference_profile": metal_porosity_reference_profile,
            }
        batch, update = advance_dryout_boundary(
            boundary.local,
            observables,
            sei_partial_molar_volume_m3_mol=sei_partial_molar_volume_m3_mol,
            lithium_metal_partial_molar_volume_m3_mol=(
                lithium_metal_partial_molar_volume_m3_mol
            ),
            ec_partial_molar_volume_m3_mol=ec_partial_molar_volume_m3_mol,
            amount_tolerance_mol=amount_tolerance_mol,
            volume_tolerance_m3=volume_tolerance_m3,
            reaction_lithium_identity_policy=reaction_lithium_identity_policy,
            **dryout_kwargs,
        )
    except (AttributeError, KeyError, TypeError, ValueError, OverflowError) as exc:
        source_li = _source_end_liquid_lithium(observables)
        return AccessibleDomainBoundaryUpdate(
            accepted=False,
            state=None,
            external_batch=None,
            external_update=None,
            solid_transfer=None,
            diagnostics={},
            rejection_reasons=(f"external_dryout_precondition_failed: {exc}",),
            source_dfn_end_liquid_lithium_mol=source_li,
            target_mixed_liquid_lithium_mol=None,
        )

    source_li = batch.jelly_roll_lithium_after_reaction_before_mixing_mol
    diagnostics: dict[str, float | None] = dict(update.diagnostics)
    if not update.accepted or update.state is None:
        return AccessibleDomainBoundaryUpdate(
            accepted=False,
            state=None,
            external_batch=batch,
            external_update=update,
            solid_transfer=None,
            diagnostics=diagnostics,
            rejection_reasons=update.rejection_reasons,
            source_dfn_end_liquid_lithium_mol=source_li,
            target_mixed_liquid_lithium_mol=None,
        )

    external_state = update.state
    pore_end = external_state.pore_volume_m3
    liquid_end = external_state.jelly_roll_liquid_volume_m3
    beta = liquid_end / pore_end
    next_fraction = boundary.accessible_fraction * beta
    dry_pore_increment = pore_end - liquid_end
    next_dry_pore = boundary.dry_pore_volume_m3 + dry_pore_increment
    physical_pore_before = boundary.dry_pore_volume_m3 + pore_end
    physical_pore_after = next_dry_pore + liquid_end
    pore_conservation_residual = physical_pore_after - physical_pore_before

    diagnostics.update({
        "old_accessible_fraction": boundary.accessible_fraction,
        "new_accessible_fraction": next_fraction,
        "cycle_end_liquid_to_old_domain_pore_ratio": beta,
        "old_domain_end_pore_volume_m3": pore_end,
        "dry_pore_increment_m3": dry_pore_increment,
        "physical_pore_volume_before_m3": physical_pore_before,
        "physical_pore_volume_after_m3": physical_pore_after,
        "physical_pore_volume_conservation_residual_m3": pore_conservation_residual,
    })

    tol = float(volume_tolerance_m3)
    if not isfinite(pore_conservation_residual) or abs(pore_conservation_residual) > tol:
        return AccessibleDomainBoundaryUpdate(
            accepted=False,
            state=None,
            external_batch=batch,
            external_update=update,
            solid_transfer=None,
            diagnostics=diagnostics,
            rejection_reasons=("full_physical_pore_volume_conservation_failed",),
            source_dfn_end_liquid_lithium_mol=source_li,
            target_mixed_liquid_lithium_mol=None,
        )

    try:
        transfer = transfer_solid_to_dry_domain(
            wetted_solid_end,
            boundary.dry_solid_increment,
            fraction_before=boundary.accessible_fraction,
            fraction_after=next_fraction,
        )
        # The external result's local values are retained verbatim apart from
        # the capacity normalization and its corresponding wet fraction.
        local = DryoutBoundary(
            pore_volume_m3=liquid_end,
            jelly_roll_liquid_volume_m3=liquid_end,
            reservoir_volume_m3=external_state.reservoir_volume_m3,
            jelly_roll_lithium_mol=external_state.jelly_roll_lithium_mol,
            jelly_roll_ec_mol=external_state.jelly_roll_ec_mol,
            reservoir_lithium_mol=external_state.reservoir_lithium_mol,
            reservoir_ec_mol=external_state.reservoir_ec_mol,
            effective_wetted_fraction=1.0,
        )
        next_state = AccessibleDomainBoundary(
            accessible_fraction=next_fraction,
            dry_pore_volume_m3=next_dry_pore,
            local=local,
            dry_solid_increment=transfer.dry_increment,
        )
    except (TypeError, ValueError, OverflowError) as exc:
        return AccessibleDomainBoundaryUpdate(
            accepted=False,
            state=None,
            external_batch=batch,
            external_update=update,
            solid_transfer=None,
            diagnostics=diagnostics,
            rejection_reasons=(f"accessible_domain_transition_failed: {exc}",),
            source_dfn_end_liquid_lithium_mol=source_li,
            target_mixed_liquid_lithium_mol=None,
        )

    return AccessibleDomainBoundaryUpdate(
        accepted=True,
        state=next_state,
        external_batch=batch,
        external_update=update,
        solid_transfer=transfer,
        diagnostics=diagnostics,
        rejection_reasons=(),
        source_dfn_end_liquid_lithium_mol=source_li,
        target_mixed_liquid_lithium_mol=external_state.jelly_roll_lithium_mol,
    )


def _finite_real_value(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real) or not isfinite(float(value)):
        raise ValueError(f"{name} must be a finite real value")
    return float(value)


def _source_end_liquid_lithium(observables: object) -> float | None:
    try:
        value = observables["endpoint_values"]["electrolyte_lithium_mol"][1]  # type: ignore[index]
        if isinstance(value, bool) or not isinstance(value, Real) or not isfinite(float(value)):
            return None
        return float(value)
    except (IndexError, KeyError, TypeError, AttributeError):
        return None
