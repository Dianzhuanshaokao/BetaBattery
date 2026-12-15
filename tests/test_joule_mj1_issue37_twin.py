from __future__ import annotations

import numpy as np

from cccv_simulation.issue37_experiments import ArmSpec
from cccv_simulation.issue37_twin import pack_combined_state, unpack_branch_states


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
