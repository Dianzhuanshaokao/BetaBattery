"""Scalar ledger tests for explicit lithium-metal solid displacement."""

import pytest

from degradation.joule_mj1_dryout_bridge import DryoutBoundary, advance_dryout_boundary


def _case(*, net_plated_dead_lithium_mol, pore_after, reservoir_volume):
    boundary = DryoutBoundary(
        pore_volume_m3=1.0,
        jelly_roll_liquid_volume_m3=1.0,
        reservoir_volume_m3=reservoir_volume,
        jelly_roll_lithium_mol=10.0,
        jelly_roll_ec_mol=0.5,
        reservoir_lithium_mol=reservoir_volume,
        reservoir_ec_mol=reservoir_volume,
        effective_wetted_fraction=1.0,
    )
    observables = {
        "physical_state_valid": True,
        "pore_volume_m3": (1.0, pore_after),
        "endpoint_values": {
            "electrolyte_lithium_mol": (
                10.0,
                10.0 - 0.25 - net_plated_dead_lithium_mol,
            ),
            "particle_lithium_mol": (5.0, 5.0),
        },
        "loss_increments_mol": {
            "planar_sei_lithium_loss_mol": 0.25,
            "crack_sei_lithium_loss_mol": 0.0,
            "negative_lam_lithium_loss_mol": 0.0,
            "positive_lam_lithium_loss_mol": 0.0,
            # This input is the net plated-plus-dead lithium pool change.
            "plating_lithium_loss_mol": net_plated_dead_lithium_mol,
        },
    }
    return boundary, observables


def _advance(boundary, observables, **kwargs):
    return advance_dryout_boundary(
        boundary,
        observables,
        sei_partial_molar_volume_m3_mol=1.0,
        ec_partial_molar_volume_m3_mol=1.0,
        amount_tolerance_mol=1e-9,
        volume_tolerance_m3=1e-12,
        **kwargs,
    )


@pytest.mark.parametrize(
    "net_change,metal_volume,pore_after,reservoir_volume",
    [(0.125, 0.5, 0.8125, 0.125), (-0.125, 0.5, 0.9375, 0.25)],
)
def test_signed_net_plated_dead_change_contributes_metal_volume_once(
    net_change, metal_volume, pore_after, reservoir_volume
):
    boundary, observables = _case(
        net_plated_dead_lithium_mol=net_change,
        pore_after=pore_after,
        reservoir_volume=reservoir_volume,
    )

    batch, update = _advance(
        boundary,
        observables,
        lithium_metal_partial_molar_volume_m3_mol=metal_volume,
    )

    assert update.accepted
    assert batch.plated_lithium_solid_volume_change_m3 == pytest.approx(
        net_change * metal_volume
    )
    assert batch.planar_sei.solid_volume_change_m3 == pytest.approx(0.125)
    assert update.diagnostics["solid_displacement_pore_residual_m3"] == pytest.approx(0.0)
    # Metal deposition is a solid-volume term only; EC remains SEI-derived.
    assert batch.planar_sei.ec_mol == pytest.approx(0.25)
    assert batch.crack_sei.ec_mol == 0.0
    assert update.diagnostics["conserved_ec_moles_consumed_mol"] == pytest.approx(0.25)


def test_zero_net_plated_to_dead_transfer_has_no_duplicate_solid_or_ec_term():
    # A gross plating-to-dead transfer can be nonzero while the combined pool
    # increment is zero. The bridge receives that net increment once.
    boundary, observables = _case(
        net_plated_dead_lithium_mol=0.0,
        pore_after=0.875,
        reservoir_volume=0.25,
    )

    batch, update = _advance(
        boundary,
        observables,
        lithium_metal_partial_molar_volume_m3_mol=1.3e-5,
    )

    assert update.accepted
    assert batch.plated_lithium_solid_volume_change_m3 == 0.0
    assert update.diagnostics["conserved_ec_moles_consumed_mol"] == pytest.approx(0.25)


def test_lithium_metal_molar_volume_is_required():
    boundary, observables = _case(
        net_plated_dead_lithium_mol=0.0,
        pore_after=0.875,
        reservoir_volume=0.25,
    )

    with pytest.raises(TypeError):
        _advance(boundary, observables)


@pytest.mark.parametrize("metal_volume", [0.0, -1e-5, float("nan"), float("inf"), True, "1e-5"])
def test_invalid_lithium_metal_molar_volume_is_rejected(metal_volume):
    boundary, observables = _case(
        net_plated_dead_lithium_mol=0.0,
        pore_after=0.875,
        reservoir_volume=0.25,
    )

    with pytest.raises((TypeError, ValueError)):
        _advance(
            boundary,
            observables,
            lithium_metal_partial_molar_volume_m3_mol=metal_volume,
        )
