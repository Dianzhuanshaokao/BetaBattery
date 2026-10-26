"""Tests for reservoir and solid handoff across accessible-domain shrinkage."""

import pytest

from degradation.joule_mj1_dryout_bridge import DryoutBoundary
from degradation.joule_mj1_wetted_domain import SolidLithiumInventory
from degradation.joule_mj1_wetted_domain_boundary import (
    AccessibleDomainBoundary,
    advance_accessible_domain_boundary,
)


ZERO_SOLID = SolidLithiumInventory(0, 0, 0, 0, 0, 0)


def _boundary(*, reservoir_volume=0.0, reservoir_li=0.0, reservoir_ec=0.0, jelly_roll_ec=0.2):
    local = DryoutBoundary(
        pore_volume_m3=1.0,
        jelly_roll_liquid_volume_m3=1.0,
        reservoir_volume_m3=reservoir_volume,
        jelly_roll_lithium_mol=10.0,
        jelly_roll_ec_mol=jelly_roll_ec,
        reservoir_lithium_mol=reservoir_li,
        reservoir_ec_mol=reservoir_ec,
        effective_wetted_fraction=1.0,
    )
    return AccessibleDomainBoundary(
        accessible_fraction=0.8,
        dry_pore_volume_m3=0.25,
        local=local,
        dry_solid_increment=SolidLithiumInventory(0.01, 0.02, 1e-5, 2e-5, 1e-6, 2e-6),
    )


def _observables(*, pore_after=0.9, sei_li=0.2):
    return {
        "physical_state_valid": True,
        "pore_volume_m3": (1.0, pore_after),
        "endpoint_values": {
            "electrolyte_lithium_mol": (10.0, 10.0 - sei_li),
            "particle_lithium_mol": (5.0, 5.0),
        },
        "loss_increments_mol": {
            "planar_sei_lithium_loss_mol": sei_li,
            "crack_sei_lithium_loss_mol": 0.0,
            "negative_lam_lithium_loss_mol": 0.0,
            "positive_lam_lithium_loss_mol": 0.0,
            "plating_lithium_loss_mol": 0.0,
        },
    }


def _advance(boundary, observables, *, lithium_metal_partial_molar_volume_m3_mol=1.3e-5):
    return advance_accessible_domain_boundary(
        boundary,
        observables,
        SolidLithiumInventory(0.08, 0.07, 1e-4, 2e-4, 1e-6, 2e-6),
        sei_partial_molar_volume_m3_mol=1.0,
        lithium_metal_partial_molar_volume_m3_mol=lithium_metal_partial_molar_volume_m3_mol,
        ec_partial_molar_volume_m3_mol=1.0,
        amount_tolerance_mol=1e-9,
        volume_tolerance_m3=1e-12,
    )


def test_first_state_requires_explicit_fully_wetted_local_state_and_anchor_inventory():
    boundary = _boundary()
    assert boundary.accessible_fraction == 0.8
    assert boundary.dry_pore_volume_m3 == 0.25
    assert boundary.local.effective_wetted_fraction == 1.0
    assert boundary.dry_solid_increment.negative_particles_mol == pytest.approx(0.01)


@pytest.mark.parametrize(
    "changes",
    [
        {"accessible_fraction": 0.0},
        {"accessible_fraction": float("nan")},
        {"dry_pore_volume_m3": -1e-12},
        {"dry_pore_volume_m3": float("inf")},
    ],
)
def test_illegal_accessible_boundary_is_rejected(changes):
    values = {
        "accessible_fraction": 0.8,
        "dry_pore_volume_m3": 0.25,
        "local": _boundary().local,
        "dry_solid_increment": ZERO_SOLID,
    }
    values.update(changes)
    with pytest.raises((TypeError, ValueError)):
        AccessibleDomainBoundary(**values)


def test_local_boundary_must_be_fully_wetted():
    local = _boundary().local
    with pytest.raises(ValueError, match="fully wetted"):
        AccessibleDomainBoundary(
            accessible_fraction=0.8,
            dry_pore_volume_m3=0.0,
            local=DryoutBoundary(**{**local.__dict__, "effective_wetted_fraction": 0.9}),
            dry_solid_increment=ZERO_SOLID,
        )


def test_unchanged_domain_preserves_all_pools_without_creating_dry_increment():
    boundary = _boundary(reservoir_volume=0.1, reservoir_li=0.1, reservoir_ec=0.1)
    obs = _observables(pore_after=0.9, sei_li=0.2)
    result = _advance(boundary, obs)

    assert result.accepted
    assert result.external_batch is not None
    assert result.external_update is not None and result.external_update.accepted
    assert result.state is not None
    assert result.solid_transfer is not None
    assert result.state.accessible_fraction == pytest.approx(boundary.accessible_fraction)
    assert result.state.dry_pore_volume_m3 == pytest.approx(boundary.dry_pore_volume_m3)
    assert result.state.local.pore_volume_m3 == pytest.approx(0.9)
    assert result.state.local.jelly_roll_liquid_volume_m3 == pytest.approx(0.9)
    assert result.state.local.effective_wetted_fraction == 1.0
    for name in ZERO_SOLID.__dataclass_fields__:
        assert getattr(result.solid_transfer.transferred, name) == pytest.approx(0.0)
        assert getattr(result.state.dry_solid_increment, name) == pytest.approx(
            getattr(boundary.dry_solid_increment, name)
        )
    assert result.diagnostics["physical_pore_volume_conservation_residual_m3"] == pytest.approx(0.0)


@pytest.mark.parametrize(
    "reservoir_volume,reservoir_li,reservoir_ec,expected_beta",
    [(0.0, 0.0, 0.0, 0.8 / 0.9), (0.075, 0.075, 0.075, 0.875 / 0.9)],
)
def test_domain_shrink_accounts_pools_liquid_mapping_and_full_pore_conservation(
    reservoir_volume, reservoir_li, reservoir_ec, expected_beta
):
    boundary = _boundary(
        reservoir_volume=reservoir_volume,
        reservoir_li=reservoir_li,
        reservoir_ec=reservoir_ec,
    )
    result = _advance(
        boundary,
        _observables(),
    )

    assert result.accepted
    assert result.state is not None
    assert result.solid_transfer is not None
    assert result.external_batch.pore_volume_before_m3 == pytest.approx(1.0)
    assert result.external_batch.pore_volume_after_m3 == pytest.approx(0.9)
    # The 0.2 mol old-domain loss is passed through once, despite alpha=0.8.
    assert result.external_batch.planar_sei.lithium_mol == pytest.approx(0.2)
    assert result.external_batch.jelly_roll_lithium_after_reaction_before_mixing_mol == pytest.approx(9.8)
    assert result.diagnostics["old_accessible_fraction"] == pytest.approx(0.8)
    assert result.diagnostics["new_accessible_fraction"] == pytest.approx(
        0.8 * expected_beta
    )
    assert result.diagnostics["old_domain_end_pore_volume_m3"] == pytest.approx(0.9)
    assert result.diagnostics["dry_pore_increment_m3"] == pytest.approx(0.9 * (1 - expected_beta))
    assert result.state.local.pore_volume_m3 == pytest.approx(0.9 * expected_beta)
    assert result.state.local.jelly_roll_liquid_volume_m3 == pytest.approx(0.9 * expected_beta)
    assert result.state.local.effective_wetted_fraction == 1.0
    assert result.source_dfn_end_liquid_lithium_mol == pytest.approx(9.8)
    assert result.target_mixed_liquid_lithium_mol == pytest.approx(
        result.external_update.state.jelly_roll_lithium_mol
    )
    if reservoir_volume:
        assert result.target_mixed_liquid_lithium_mol != pytest.approx(
            result.source_dfn_end_liquid_lithium_mol
        )
    else:
        assert result.target_mixed_liquid_lithium_mol == pytest.approx(9.8)

    assert result.state.local.reservoir_volume_m3 == pytest.approx(max(reservoir_volume - 0.1, 0.0))
    for name in result.solid_transfer.wetted.__dataclass_fields__:
        assert getattr(result.solid_transfer.wetted, name) + getattr(
            result.solid_transfer.dry_increment, name
        ) == pytest.approx(
            getattr(SolidLithiumInventory(0.08, 0.07, 1e-4, 2e-4, 1e-6, 2e-6), name)
            + getattr(boundary.dry_solid_increment, name)
        )
        assert getattr(result.state.dry_solid_increment, name) == pytest.approx(
            getattr(result.solid_transfer.dry_increment, name)
        )

    assert result.diagnostics["physical_pore_volume_before_m3"] == pytest.approx(0.25 + 0.9)
    assert result.diagnostics["physical_pore_volume_after_m3"] == pytest.approx(
        result.state.dry_pore_volume_m3 + result.state.local.pore_volume_m3
    )
    assert result.diagnostics["physical_pore_volume_conservation_residual_m3"] == pytest.approx(0.0)


def test_external_ledger_rejection_has_no_state_or_partial_solid_handoff():
    boundary = _boundary()
    obs = _observables()
    obs["loss_increments_mol"]["planar_sei_lithium_loss_mol"] = -0.2
    result = _advance(boundary, obs)

    assert not result.accepted
    assert result.state is None
    assert result.solid_transfer is None
    assert result.external_batch is not None
    assert result.external_update is not None
    assert not result.external_update.accepted
    assert result.rejection_reasons == result.external_update.rejection_reasons


def test_starting_pore_mismatch_is_rejected_without_continuation():
    boundary = _boundary()
    obs = _observables()
    obs["pore_volume_m3"] = (0.95, 0.9)
    result = _advance(boundary, obs)
    assert not result.accepted
    assert result.state is None
    assert result.external_batch is None
    assert result.external_update is None
    assert any("prior physical pore capacity differs" in reason for reason in result.rejection_reasons)


def test_net_plated_lithium_volume_is_counted_once_in_full_domain_displacement():
    boundary = _boundary(
        reservoir_volume=0.125, reservoir_li=0.125, reservoir_ec=0.125,
        jelly_roll_ec=0.5,
    )
    obs = _observables(pore_after=0.8125, sei_li=0.25)
    obs["endpoint_values"]["electrolyte_lithium_mol"] = (10.0, 9.625)
    obs["loss_increments_mol"]["plating_lithium_loss_mol"] = 0.125

    result = _advance(boundary, obs, lithium_metal_partial_molar_volume_m3_mol=0.5)

    assert result.accepted
    assert result.external_batch is not None
    assert result.external_batch.plated_lithium_solid_volume_change_m3 == pytest.approx(0.0625)
    assert result.external_batch.planar_sei.solid_volume_change_m3 == pytest.approx(0.125)
    assert result.diagnostics["solid_displacement_pore_residual_m3"] == pytest.approx(0.0)


@pytest.mark.parametrize(
    "net_change,pore_after,expected_volume",
    [(0.125, 0.8125, 0.0625), (-0.125, 0.9375, -0.0625)],
)
def test_net_plated_and_dead_lithium_change_keeps_its_sign(
    net_change, pore_after, expected_volume
):
    boundary = _boundary(
        reservoir_volume=0.25, reservoir_li=0.25, reservoir_ec=0.25,
        jelly_roll_ec=0.5,
    )
    obs = _observables(pore_after=pore_after, sei_li=0.25)
    obs["endpoint_values"]["electrolyte_lithium_mol"] = (10.0, 10.0 - 0.25 - net_change)
    obs["loss_increments_mol"]["plating_lithium_loss_mol"] = net_change

    result = _advance(boundary, obs, lithium_metal_partial_molar_volume_m3_mol=0.5)

    assert result.accepted
    assert result.external_batch.plated_lithium_solid_volume_change_m3 == pytest.approx(
        expected_volume
    )
    assert result.diagnostics["solid_displacement_pore_residual_m3"] == pytest.approx(0.0)


def test_zero_net_plated_to_dead_internal_transfer_has_no_extra_volume_or_ec_consumption():
    boundary = _boundary(reservoir_volume=0.1, reservoir_li=0.1, reservoir_ec=0.1)
    obs = _observables(pore_after=0.9, sei_li=0.2)

    result = _advance(boundary, obs, lithium_metal_partial_molar_volume_m3_mol=1.0)

    assert result.accepted
    assert result.external_batch.plated_lithium_solid_volume_change_m3 == 0.0
    assert result.external_batch.planar_sei.ec_mol == pytest.approx(0.2)
    assert result.external_batch.crack_sei.ec_mol == 0.0
    assert result.diagnostics["conserved_ec_moles_consumed_mol"] == pytest.approx(0.2)


@pytest.mark.parametrize("pore_after", [0.0, -0.1, float("nan"), float("inf")])
def test_nonpositive_or_nonfinite_endpoint_pore_volume_is_rejected(pore_after):
    result = _advance(_boundary(), _observables(pore_after=pore_after))
    assert not result.accepted
    assert result.state is None
    assert result.rejection_reasons
    if result.external_update is not None:
        assert not result.external_update.accepted
        assert result.external_batch is not None

