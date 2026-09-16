import numpy as np

from degradation.boundary_discovery import (
    CANONICAL_ACTION_HIGH,
    CANONICAL_ACTION_LOW,
    build_boundary_actions,
    build_boundary_cases,
    build_boundary_states,
    build_low_ambient_boundary_cases,
    summarize_boundary_arrays,
)


def test_boundary_action_grid_is_deterministic_unique_and_in_contract():
    first = np.asarray([action.to_array() for action in build_boundary_actions()])
    second = np.asarray([action.to_array() for action in build_boundary_actions()])

    assert first.shape == (16, 4)
    np.testing.assert_array_equal(first, second)
    assert np.unique(first, axis=0).shape[0] == 16
    assert np.all(first >= CANONICAL_ACTION_LOW)
    assert np.all(first <= CANONICAL_ACTION_HIGH)


def test_boundary_cases_cover_three_regimes_and_sixteen_actions_each():
    states = build_boundary_states()
    cases = build_boundary_cases()

    assert tuple(states) == ("bol_nominal", "mid_cold", "eol_cold")
    assert len(cases) == 48
    assert {case.regime for case in cases} == set(states)
    assert {case.case_id for case in cases} == {
        f"{regime}_{index:02d}"
        for regime in states
        for index in range(16)
    }
    for regime in states:
        regime_cases = [case for case in cases if case.regime == regime]
        assert len(regime_cases) == 16
        assert all(case.state == states[regime] for case in regime_cases)


def test_low_ambient_extension_has_two_states_and_32_cases():
    cases = build_low_ambient_boundary_cases(ambient_temperature_k=283.15)

    assert len(cases) == 32
    assert {case.regime for case in cases} == {
        "mid_low_ambient_283k",
        "eol_low_ambient_283k",
    }
    assert {case.state.temperature_k for case in cases} == {283.15}
    assert {case.case_id for case in cases} == {
        f"{regime}_{index:02d}"
        for regime in ("mid_low_ambient_283k", "eol_low_ambient_283k")
        for index in range(16)
    }


def test_boundary_states_are_physical_and_ordered_by_degradation():
    states = build_boundary_states()
    assert states["bol_nominal"].soh == 100.0
    assert states["mid_cold"].soh == 90.0
    assert states["eol_cold"].soh == 80.0
    assert states["bol_nominal"].temperature_k == 298.15
    assert states["mid_cold"].temperature_k == 293.15
    assert states["eol_cold"].temperature_k == 293.15
    assert states["eol_cold"].resistance_ohm > states["mid_cold"].resistance_ohm


def test_boundary_summary_marks_missing_negative_eta_as_not_excited():
    diagnostics = np.asarray(
        [[1.0, 300.0, 4.2], [1.1, 301.0, 4.2], [1.2, 302.0, 4.2]],
        dtype=float,
    )
    risks = np.asarray([[0.01, 0.0, 0.0], [0.01, 0.2, 0.0], [0.01, 0.0, 0.1]], dtype=float)
    priv_obs = np.asarray(
        [[0.02, 0.0, 0.0, 0.0, 0.0, 0.0], [0.03, 0.0, 0.0, 0.0, 0.0, 0.0], [0.04, 0.0, 0.0, 0.0, 0.0, 0.0]],
        dtype=float,
    )

    report = summarize_boundary_arrays(diagnostics, risks, priv_obs)

    assert report["sample_count"] == 3
    assert report["negative_eta_count"] == 0
    assert report["nonnegative_eta_count"] == 3
    assert report["nonzero_plating_risk_count"] == 1
    assert report["safety_excitation_pass"] is False


def test_boundary_summary_requires_both_eta_signs_and_nonzero_risk():
    diagnostics = np.asarray([[1.0, 300.0, 4.2], [1.1, 301.0, 4.2]], dtype=float)
    risks = np.asarray([[0.01, 0.0, 0.0], [0.01, 0.2, 0.0]], dtype=float)
    priv_obs = np.asarray([[-0.01, 0.0, 0.0, 0.0, 0.0, 0.0], [0.03, 0.0, 0.0, 0.0, 0.0, 0.0]], dtype=float)

    report = summarize_boundary_arrays(diagnostics, risks, priv_obs)

    assert report["negative_eta_count"] == 1
    assert report["nonnegative_eta_count"] == 1
    assert report["nonzero_plating_risk_count"] == 1
    assert report["safety_excitation_pass"] is True
