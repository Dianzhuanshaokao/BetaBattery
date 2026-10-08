from pathlib import Path

import numpy as np
import pytest

from calibration.sbi_0p1c_diagnostics import (
    qv_pair_metrics, solid_inventory_limits, qv_residual_components, pareto_curve_start_indices,
)
from calibration.sbi_0p1c_observation import encode_qv, load_config


ROOT = Path(__file__).resolve().parents[1]
CONFIG = load_config(ROOT / "configs/sbi_0p1c_physical_prior.json")


def test_inventory_is_a_variable_charge_ceiling_not_a_fixed_lithium_prior():
    z = np.array([[-13, -13, -5, -5, 1, 1, -3, .6, .6, .7, .2]])
    before = z.copy()
    result = solid_inventory_limits(z, CONFIG)
    assert result["negative_initial_capacity_ah"][0] == pytest.approx(3.0615639164529025, rel=1e-12)
    assert result["positive_vacancy_capacity_ah"][0] == pytest.approx(3.588420721717587, rel=1e-12)
    assert result["capacity_ceiling_ah"][0] == pytest.approx(3.0615639164529025, rel=1e-12)
    z[0, 7] = .66
    changed = solid_inventory_limits(z, CONFIG)
    assert changed["negative_initial_capacity_ah"][0] == pytest.approx(1.1 * result["negative_initial_capacity_ah"][0])
    assert np.array_equal(before[0, :7], z[0, :7])


def test_identical_curve_has_zero_errors_with_absolute_capacity_and_unclipped_voltage():
    x = encode_qv([0, 1, 2, 3], [4.202, 3.8, 3.3, 2.4985], CONFIG)
    result = qv_pair_metrics(x, x, CONFIG)
    assert result["capacity_delta_ah"] == 0
    assert result["initial_voltage_delta_v"] == 0
    assert result["voltage_rmse_v"] == 0
    assert result["mean_voltage_delta_v"] == 0
    assert result["common_capacity_point_count"] == 100
    assert result["full_measured_capacity_covered"] is True


def test_short_curve_is_not_extrapolated_or_hidden_by_a_small_overlap_error():
    measured = encode_qv([0, 3], [4.2, 2.5], CONFIG)
    simulated = encode_qv([0, 1], [4.2, 4.2 - 1.7 / 3], CONFIG)
    result = qv_pair_metrics(measured, simulated, CONFIG)
    assert result["capacity_delta_ah"] == pytest.approx(-2, abs=2e-7)
    assert result["common_capacity_point_count"] == 34
    assert result["common_capacity_point_fraction"] == .34
    assert result["full_measured_capacity_covered"] is False
    assert result["voltage_rmse_v"] < 2e-7


def test_voltage_and_capacity_errors_are_separate_and_have_physical_units():
    measured = encode_qv([0, 3], [4.2, 2.5], CONFIG)
    simulated = encode_qv([0, 3], [4.1, 2.4], CONFIG)
    result = qv_pair_metrics(measured, simulated, CONFIG)
    assert result["capacity_delta_ah"] == 0
    assert result["initial_voltage_delta_v"] == pytest.approx(-.1, abs=2e-7)
    assert result["mean_voltage_delta_v"] == pytest.approx(-.1, abs=2e-7)
    assert result["voltage_rmse_v"] == pytest.approx(.1, abs=2e-7)


@pytest.mark.parametrize("change", ["shape", "nonfinite", "nonzero_start", "duplicate_capacity"])
def test_pair_metrics_reject_invalid_observations_without_repair(change):
    x = encode_qv([0, 3], [4.2, 2.5], CONFIG)
    bad = x.copy()
    if change == "shape":
        bad = bad.ravel()
    elif change == "nonfinite":
        bad[1, 1] = np.nan
    elif change == "nonzero_start":
        bad[0, 0] = .01
    else:
        bad[1, 0] = bad[0, 0]
    with pytest.raises(ValueError, match="observation|capacity"):
        qv_pair_metrics(bad, x, CONFIG)


def test_residual_components_expose_start_only_error_without_dropping_it():
    measured = encode_qv([0, 3], [4.2, 2.5], CONFIG)
    simulated = measured.copy()
    simulated[0, 1] -= np.float32(.1 / 1.7)
    before = simulated.copy()
    result = qv_residual_components(measured, simulated, CONFIG)
    assert result["common_point_count"] == 100
    assert result["start_voltage_residual_v"] == pytest.approx(-.1, abs=2e-7)
    assert result["start_squared_error_fraction"] == 1
    assert result["remaining_common_voltage_rmse_v"] == 0
    assert np.array_equal(simulated, before)


def test_residual_components_keep_body_error_and_do_not_invent_zero_error_share():
    measured = encode_qv([0, 3], [4.2, 2.5], CONFIG)
    shifted = encode_qv([0, 3], [4.1, 2.4], CONFIG)
    result = qv_residual_components(measured, shifted, CONFIG)
    assert result["start_squared_error_fraction"] == pytest.approx(.01, abs=1e-7)
    assert result["remaining_common_voltage_rmse_v"] == pytest.approx(.1, abs=2e-7)
    identical = qv_residual_components(measured, measured, CONFIG)
    assert identical["squared_voltage_error_sum_v2"] == 0
    assert identical["start_squared_error_fraction"] is None


def test_residual_components_mark_missing_remaining_overlap_without_extrapolation():
    measured = encode_qv([0, 3], [4.2, 2.5], CONFIG)
    short = encode_qv([0, .01], [4.1, 4.0], CONFIG)
    result = qv_residual_components(measured, short, CONFIG)
    assert result["common_point_count"] == 1
    assert result["start_squared_error_fraction"] == 1
    assert result["remaining_common_voltage_rmse_v"] is None


def test_curve_start_pareto_keeps_tradeoffs_without_weights_and_excludes_unsupported():
    curve = np.array([.02, .03, .04, .04, np.inf])
    start = np.array([.08, .05, .09, .05, .001])
    assert pareto_curve_start_indices(curve, start).tolist() == [0, 1]
    assert np.isinf(curve[-1])


def test_curve_start_pareto_preserves_equal_points_and_stable_original_identity():
    assert pareto_curve_start_indices([.03, .02, .02], [.04, .08, .08]).tolist() == [1, 2, 0]
    assert pareto_curve_start_indices([], []).dtype.kind == "i"


@pytest.mark.parametrize("curve,start", [([.1], [.2, .3]), ([[.1]], [[.2]]),
                                        ([-.1], [.2]), ([np.nan], [.2]), ([.1], [-.2])])
def test_curve_start_pareto_rejects_invalid_diagnostic_coordinates(curve, start):
    with pytest.raises(ValueError, match="diagnostic"):
        pareto_curve_start_indices(curve, start)
