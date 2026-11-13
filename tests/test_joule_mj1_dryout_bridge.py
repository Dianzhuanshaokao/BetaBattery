"""Scalar ledger tests for explicit lithium-metal solid displacement."""

from dataclasses import replace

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


def _advance(
    boundary,
    observables,
    *,
    sei_partial_molar_volume_m3_mol=1.0,
    ec_partial_molar_volume_m3_mol=1.0,
    amount_tolerance_mol=1e-9,
    volume_tolerance_m3=1e-12,
    **kwargs,
):
    return advance_dryout_boundary(
        boundary,
        observables,
        sei_partial_molar_volume_m3_mol=sei_partial_molar_volume_m3_mol,
        ec_partial_molar_volume_m3_mol=ec_partial_molar_volume_m3_mol,
        amount_tolerance_mol=amount_tolerance_mol,
        volume_tolerance_m3=volume_tolerance_m3,
        **kwargs,
    )


def _saved_39632_arithmetic_case():
    """Scalar replay of the reservoir boundary in the closed 39632 run."""
    boundary = DryoutBoundary(
        pore_volume_m3=4.156334250988314e-6,
        jelly_roll_liquid_volume_m3=4.156334250988314e-6,
        reservoir_volume_m3=1.2023497634578971e-11,
        jelly_roll_lithium_mol=0.004994553554122782,
        jelly_roll_ec_mol=0.018813460340347254,
        reservoir_lithium_mol=1.4445877222295326e-8,
        reservoir_ec_mol=5.4445018170904244e-8,
        effective_wetted_fraction=1.0,
    )
    observables = {
        "physical_state_valid": True,
        "pore_volume_m3": (4.156334250988314e-6, 4.156219197463236e-6),
        "endpoint_values": {
            "electrolyte_lithium_mol": (
                0.004994553554122784,
                0.004994553554122783,
            ),
            "particle_lithium_mol": (
                0.15265501709239498,
                0.15264935842955235,
            ),
        },
        "loss_increments_mol": {
            "planar_sei_lithium_loss_mol": 2.1816163155317364e-7,
            "crack_sei_lithium_loss_mol": 2.9487872632369953e-6,
            "negative_lam_lithium_loss_mol": 7.830221843006463e-10,
            "positive_lam_lithium_loss_mol": 6.08427888997764e-28,
            "plating_lithium_loss_mol": 2.4909309257120985e-6,
        },
    }
    return boundary, observables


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


def test_saved_full_reservoir_depletion_arithmetic_replay_is_accepted():
    boundary, observables = _saved_39632_arithmetic_case()

    batch, update = _advance(
        boundary,
        observables,
        sei_partial_molar_volume_m3_mol=5.220895493033446e-5,
        lithium_metal_partial_molar_volume_m3_mol=1.3e-5,
        ec_partial_molar_volume_m3_mol=6.667e-5,
        amount_tolerance_mol=2e-9,
        volume_tolerance_m3=1e-11,
    )

    assert update.accepted, update.rejection_reasons
    assert batch.reservoir_volume_after_candidate_m3 == 0.0
    assert batch.reservoir_lithium_after_candidate_mol == 0.0
    assert batch.reservoir_ec_after_candidate_mol == 0.0
    assert update.state is not None
    assert update.state.reservoir_lithium_mol == 0.0
    assert update.state.reservoir_ec_mol == 0.0
    assert update.diagnostics["volume_added_from_reservoir_m3"] == (
        batch.reservoir_volume_before_m3
    )
    assert update.diagnostics["lithium_added_from_reservoir_mol"] == (
        batch.reservoir_lithium_before_mol
    )
    assert update.diagnostics["ec_added_from_reservoir_mol"] == (
        batch.reservoir_ec_before_mol
    )
    assert (
        update.diagnostics["post_reservoir_lithium_candidate_residual_mol"] == 0.0
    )
    assert update.diagnostics["post_reservoir_ec_candidate_residual_mol"] == 0.0


def test_partial_reservoir_draw_preserves_liquid_amounts():
    boundary, observables = _case(
        net_plated_dead_lithium_mol=0.125,
        pore_after=0.8125,
        reservoir_volume=0.125,
    )

    batch, update = _advance(
        boundary,
        observables,
        lithium_metal_partial_molar_volume_m3_mol=0.5,
    )

    assert update.accepted
    assert update.state is not None
    assert update.diagnostics["volume_added_from_reservoir_m3"] == pytest.approx(0.0625)
    assert update.diagnostics["lithium_added_from_reservoir_mol"] == pytest.approx(
        0.0625
    )
    assert update.diagnostics["ec_added_from_reservoir_mol"] == pytest.approx(0.0625)
    assert update.state.reservoir_lithium_mol == pytest.approx(0.0625)
    assert update.state.reservoir_ec_mol == pytest.approx(0.0625)
    assert (
        update.diagnostics["post_reservoir_lithium_candidate_residual_mol"] == 0.0
    )
    assert update.diagnostics["post_reservoir_ec_candidate_residual_mol"] == 0.0


def test_zero_reservoir_causes_no_transfer_or_nonzero_residual_amount():
    boundary, observables = _case(
        net_plated_dead_lithium_mol=0.0,
        pore_after=0.875,
        reservoir_volume=0.0,
    )

    batch, update = _advance(
        boundary,
        observables,
        lithium_metal_partial_molar_volume_m3_mol=1.0,
    )

    assert update.accepted
    assert update.state is not None
    assert batch.reservoir_volume_after_candidate_m3 == 0.0
    assert update.diagnostics["volume_added_from_reservoir_m3"] == 0.0
    assert update.diagnostics["lithium_added_from_reservoir_mol"] == 0.0
    assert update.diagnostics["ec_added_from_reservoir_mol"] == 0.0
    assert update.state.reservoir_lithium_mol == 0.0
    assert update.state.reservoir_ec_mol == 0.0


def test_zero_reservoir_draw_preserves_existing_reservoir_amounts():
    boundary, observables = _case(
        net_plated_dead_lithium_mol=0.0,
        pore_after=0.75,
        reservoir_volume=0.25,
    )

    batch, update = _advance(
        boundary,
        observables,
        sei_partial_molar_volume_m3_mol=2.0,
        lithium_metal_partial_molar_volume_m3_mol=1.0,
    )

    assert update.accepted
    assert update.state is not None
    assert update.diagnostics["volume_added_from_reservoir_m3"] == 0.0
    assert update.state.reservoir_volume_m3 == 0.25
    assert update.state.reservoir_lithium_mol == 0.25
    assert update.state.reservoir_ec_mol == 0.25
    assert batch.reservoir_lithium_after_candidate_mol == 0.25
    assert batch.reservoir_ec_after_candidate_mol == 0.25


def test_segment_lithium_identity_gap_is_recorded_and_still_rejected_by_default():
    boundary, observables = _case(
        net_plated_dead_lithium_mol=0.0,
        pore_after=0.875,
        reservoir_volume=0.0,
    )
    start, end = observables["endpoint_values"]["electrolyte_lithium_mol"]
    observables["endpoint_values"]["electrolyte_lithium_mol"] = (start, end + 3e-9)

    _, rejected = _advance(
        boundary,
        observables,
        lithium_metal_partial_molar_volume_m3_mol=1.0,
        amount_tolerance_mol=1e-9,
    )
    _, recorded = _advance(
        boundary,
        observables,
        lithium_metal_partial_molar_volume_m3_mol=1.0,
        amount_tolerance_mol=1e-9,
        reaction_lithium_identity_policy="record",
    )

    assert rejected.accepted is False
    assert rejected.rejection_reasons == ("reaction_lithium_amount_balance_failed",)
    assert recorded.accepted is True
    assert recorded.state is not None
    assert recorded.diagnostics["reaction_lithium_balance_residual_mol"] == pytest.approx(-3e-9)
    boundary, observables = _case(
        net_plated_dead_lithium_mol=0.0,
        pore_after=0.875,
        reservoir_volume=0.25,
    )
    boundary = replace(boundary, reservoir_lithium_mol=-1e-8)

    _, update = _advance(
        boundary,
        observables,
        lithium_metal_partial_molar_volume_m3_mol=1.0,
    )

    assert not update.accepted
    assert update.state is None
    assert (
        "reservoir_lithium_before_mol_must_be_nonnegative"
        in update.rejection_reasons
    )
