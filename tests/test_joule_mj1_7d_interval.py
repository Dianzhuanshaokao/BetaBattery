"""Component tests for adjacent-RPT interval features."""

import numpy as np
import pytest

from calibration import joule_mj1_7d_interval as interval


def test_decode_and_resample_preserve_endpoints():
    encoded = np.column_stack((
        np.linspace(0.0, 1.0, 100),
        np.linspace(0.0, 1.0, 100),
    ))
    capacity, voltage = interval.decode_observation_qv(encoded)
    assert capacity[0] == 0.0 and capacity[-1] == pytest.approx(3.5)
    assert voltage[0] == pytest.approx(2.5) and voltage[-1] == pytest.approx(4.2)
    curve = interval.resample_qv(capacity, voltage)
    assert curve.shape == (interval.QV_POINTS,)
    assert np.all(np.isfinite(curve))


def test_resample_rejects_non_increasing_capacity():
    with pytest.raises(ValueError, match="strictly increasing"):
        interval.resample_qv(np.array([0.0, 1.0, 0.9]), np.array([3.0, 3.1, 3.2]))


def test_assembled_feature_has_registered_dimension_and_is_finite():
    values = np.linspace(3.0, 3.4, interval.QV_POINTS)
    cycles = np.linspace(3.2, 3.0, interval.CYCLE_POINTS)
    eleven = np.linspace(-18.0, -7.0, interval.ELEVEN_D_DIMENSION)
    pulse_start = np.zeros((2, 2))
    pulse_end = np.full((2, 2), 0.001)
    feature = interval._assemble(3.2, 3.0, values, values - 0.05, cycles, 200, 300,
                                 eleven_start=eleven, eleven_end=eleven + 0.1,
                                 pulse_start=pulse_start, pulse_end=pulse_end)
    assert feature.shape == (interval.FEATURE_DIMENSION,)
    assert np.isfinite(feature).all()
    assert feature[0] == pytest.approx(3.2)
    assert feature[1] == pytest.approx(3.0)
    assert feature[2] == pytest.approx(-0.2)
    assert feature[3] == pytest.approx(3.0)
    assert feature[3 + interval.QV_POINTS] == pytest.approx(2.95)
    assert feature[3 + 3 * interval.QV_POINTS + interval.CYCLE_POINTS - 1] == pytest.approx(3.0 / 3.2)
    eleven_delta_last = 3 + 3 * interval.QV_POINTS + interval.CYCLE_POINTS + 1 + 3 * interval.ELEVEN_D_DIMENSION - 1
    assert feature[eleven_delta_last] == pytest.approx(0.1)
    assert feature[-1] == pytest.approx(0.001)


def test_feature_names_match_dimension():
    assert len(interval.FEATURE_NAMES) == interval.FEATURE_DIMENSION
    assert interval.FEATURE_NAMES[:3] == (
        "rpt_capacity_start", "rpt_capacity_end", "rpt_capacity_delta",
    )
    assert "interval_cycles" in interval.FEATURE_NAMES
    assert interval.FEATURE_NAMES[-1] == "pulse_0p1c_mean_delta"
