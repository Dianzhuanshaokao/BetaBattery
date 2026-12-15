from __future__ import annotations

from dataclasses import asdict

import numpy as np
import pytest

from cccv_simulation.dryout_bridge import DryoutBoundary
from cccv_simulation.issue37_experiments import ArmSpec
from cccv_simulation.issue37_official_twin import scale_boundary, scale_handoff
from cccv_simulation.issue37_twin import pack_combined_state, unpack_branch_states
from cccv_simulation.wetted_domain import SolidLithiumInventory
from cccv_simulation.wetted_domain_boundary import AccessibleDomainBoundary
from cccv_simulation.wetted_domain_forward import WettedDomainHandoff


def test_pack_and_unpack_preserve_branch_states_and_currents() -> None:
    y_a = np.arange(180, dtype=float)
    y_b = np.arange(180, 360, dtype=float)
    X, Z = pack_combined_state([y_a, y_b], q_ah=1.5)
    # Set algebraic current guesses explicitly for the roundtrip check.
    Z[-2:] = [2.0, -0.5]
    y = np.concatenate([X, Z])
    states, q_ah, currents = unpack_branch_states(y, n_branches=2)
    assert q_ah == 1.5
    assert np.array_equal(states[0], y_a)
    assert np.array_equal(states[1], y_b)
    assert currents == [2.0, -0.5]


def test_p3_r4_weighted_mean_preserves_k0_and_stays_inside_registered_prior() -> None:
    base_lam = 10.0 ** -8.4
    fractions = [0.8, 0.2]
    ratio = 4.0
    k_a = base_lam / (fractions[0] + fractions[1] * ratio)
    k_b = ratio * k_a
    arm = ArmSpec("p3", fractions, [k_a, k_b])
    record = arm.record(base_lam)
    assert record["area_weighted_mean_lam"] == base_lam
    assert all(-18.0 <= value <= -8.0 for value in record["lam_log10"])
    assert np.isclose(k_a / base_lam, 0.625)
    assert np.isclose(k_b / base_lam, 2.5)


def test_arm_spec_contact_resistances_default_and_validation() -> None:
    arm = ArmSpec("p2", [0.8, 0.2], [1.0, 1.0], contact_resistances_ohm_m2=[0.0, 5e-4])
    assert arm.contact_resistances() == [0.0, 5e-4]
    assert arm.record(1.0)["contact_resistances_ohm_m2"] == [0.0, 5e-4]
    assert ArmSpec("u", [1.0], [1.0]).contact_resistances() == [0.0]
    with pytest.raises(ValueError):
        ArmSpec("bad", [0.8, 0.2], [1.0, 1.0], contact_resistances_ohm_m2=[1.0]).contact_resistances()


def test_scale_boundary_and_handoff_split_extensive_ledgers_by_weight() -> None:
    boundary = AccessibleDomainBoundary(
        accessible_fraction=0.95,
        dry_pore_volume_m3=4.0e-9,
        local=DryoutBoundary(
            pore_volume_m3=1.0e-8,
            jelly_roll_liquid_volume_m3=1.0e-8,
            reservoir_volume_m3=3.0e-9,
            jelly_roll_lithium_mol=4.0e-3,
            jelly_roll_ec_mol=5.0e-4,
            reservoir_lithium_mol=6.0e-3,
            reservoir_ec_mol=7.0e-4,
            effective_wetted_fraction=1.0,
        ),
        dry_solid_increment=SolidLithiumInventory(
            negative_particles_mol=1.0e-5,
            positive_particles_mol=2.0e-5,
            planar_sei_mol=3.0e-6,
            crack_sei_mol=4.0e-6,
            plated_mol=5.0e-7,
            dead_mol=6.0e-7,
        ),
    )
    handoff = WettedDomainHandoff(
        source_fraction=0.95,
        target_fraction=0.95,
        source_liquid_lithium_mol=1.1e-3,
        target_liquid_lithium_mol=1.2e-3,
        target_pore_volume_m3=1.3e-8,
        target_solid_lithium=SolidLithiumInventory(
            negative_particles_mol=1.0e-3,
            positive_particles_mol=2.0e-3,
            planar_sei_mol=3.0e-4,
            crack_sei_mol=4.0e-4,
            plated_mol=0.0,
            dead_mol=0.0,
        ),
    )
    weights = [0.8, 0.2]
    scaled_boundaries = [scale_boundary(boundary, w) for w in weights]
    scaled_handoffs = [scale_handoff(handoff, w) for w in weights]
    assert np.isclose(sum(b.accessible_fraction for b in scaled_boundaries), boundary.accessible_fraction)
    assert np.isclose(sum(b.local.pore_volume_m3 for b in scaled_boundaries), boundary.local.pore_volume_m3)
    assert np.isclose(sum(b.local.jelly_roll_lithium_mol for b in scaled_boundaries), boundary.local.jelly_roll_lithium_mol)
    for b in scaled_boundaries:
        assert b.local.effective_wetted_fraction == boundary.local.effective_wetted_fraction
    for field in asdict(boundary.dry_solid_increment):
        assert np.isclose(
            sum(asdict(b.dry_solid_increment)[field] for b in scaled_boundaries),
            getattr(boundary.dry_solid_increment, field),
        )
    assert np.isclose(sum(h.target_liquid_lithium_mol for h in scaled_handoffs), handoff.target_liquid_lithium_mol)
    assert np.isclose(sum(h.target_pore_volume_m3 for h in scaled_handoffs), handoff.target_pore_volume_m3)
    for field in asdict(handoff.target_solid_lithium):
        assert np.isclose(
            sum(asdict(h.target_solid_lithium)[field] for h in scaled_handoffs),
            getattr(handoff.target_solid_lithium, field),
        )
    with pytest.raises(ValueError):
        scale_boundary(boundary, 0.0)


def test_single_break_fit_recovers_synthetic_late_knee() -> None:
    from cccv_simulation.issue37_stage3_summary import _single_break_fit

    cycles = np.arange(401.0, 501.0)
    values = 3028.0 - 0.5 * (cycles - 401.0) - 0.5 * np.maximum(0.0, cycles - 428.0)
    fit = _single_break_fit(cycles, values)
    assert fit is not None
    assert abs(fit["knee_cycle"] - 428.0) <= 0.5
    assert np.isclose(fit["early_slope_mah_per_cycle"], -0.5, atol=1e-9)
    assert np.isclose(fit["late_slope_mah_per_cycle"], -1.0, atol=1e-9)
    assert fit["delta_bic"] > 10.0
