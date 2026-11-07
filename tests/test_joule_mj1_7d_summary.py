"""Fixed 19D summary operator and its projected working-error covariance."""

import numpy as np
import pytest

from calibration import joule_mj1_7d_summary as summary


def _difference():
    vector = np.zeros(488, dtype=np.float64)
    for cycle, value in ((200, 0.1), (300, 0.2), (400, 0.3), (500, 0.4)):
        vector[cycle - 102] = value
    vector[399:403] = (1.0, 2.0, 3.0, 4.0)
    for block in range(3):
        start = 403 + 17 * block
        vector[start:start + 17] = 0.01 + 0.001 * np.arange(17)
    for block in range(2):
        start = 454 + 17 * block
        vector[start:start + 17] = 0.02 + 0.002 * np.arange(17)
    return vector


def test_summary_operator_is_fixed_and_matches_registered_hash():
    operator = summary.summary_operator()
    assert operator.shape == (19, 488)
    assert summary.summary_operator_sha256() == "45b1aea6a5174a68700b1a688f37871b60472118760f4e5333c167a315bff1bd"
    assert summary.SUMMARY_DIMENSION == 19
    assert len(summary.FEATURE_NAMES) == 19


def test_summary_projects_capacity_rpt_and_pulse_features():
    values, valid = summary.summarize(_difference())
    assert valid.all()
    assert values[:4] == pytest.approx([0.1, 0.2, 0.3, 0.4])
    assert values[4:7] == pytest.approx([0.001, 0.001, 0.001])
    assert values[7:11] == pytest.approx([1.0, 2.0, 3.0, 4.0])
    assert values[11:14] == pytest.approx(np.full(3, 0.018))
    assert values[14:17] == pytest.approx(np.full(3, 0.014))
    assert values[17:19] == pytest.approx(np.full(2, 0.036))


def test_missing_entry_invalidates_only_features_that_touch_it():
    vector = _difference()
    mask = np.ones(488, dtype=bool)
    mask[300 - 102] = False
    vector[300 - 102] = np.nan
    values, valid = summary.summarize(vector, mask)
    assert valid[0] and valid[2] and valid[3]
    assert not valid[1]
    assert not valid[4] and not valid[5]
    assert valid[6]
    assert np.isfinite(values[[0, 2, 3, 6]]).all()
    assert np.isnan(values[[1, 4, 5]]).all()


def test_projected_working_error_covariance_is_symmetric_and_psd():
    rng = np.random.default_rng(7)
    factor = np.tril(rng.normal(size=(488, 488)))
    covariance = summary.summary_covariance(factor)
    assert covariance.shape == (19, 19)
    assert np.allclose(covariance, covariance.T)
    eigenvalues = np.linalg.eigvalsh(covariance)
    assert eigenvalues.min() >= -1e-12 * max(1.0, eigenvalues.max())


def test_single_rpt_summary_is_a_row_subset_of_the_19d_operator():
    full_values, full_valid = summary.summarize(_difference())
    for cycle in (200, 300, 400, 500):
        names = summary.single_rpt_feature_names(cycle)
        indices = list(summary.single_rpt_indices(cycle))
        values, valid = summary.summarize_single_rpt(_difference(), rpt_cycle=cycle)
        assert values.shape == (len(names),)
        assert np.array_equal(values, full_values[indices])
        assert np.array_equal(valid, full_valid[indices])
        operator = summary.single_rpt_operator(cycle)
        assert operator.shape == (len(names), 488)
        assert np.array_equal(operator, summary.summary_operator()[indices])
        assert summary.single_rpt_operator_sha256(cycle) == summary.single_rpt_operator_sha256(cycle)


def test_single_rpt_missing_pulse_invalidates_only_that_rpt_features():
    vector = _difference()
    mask = np.ones(488, dtype=bool)
    # RPT400 0.5C block starts at 403 + 17*2; drop one SOC entry there.
    mask[403 + 34] = False
    vector[403 + 34] = np.nan
    values, valid = summary.summarize_single_rpt(vector, mask, rpt_cycle=400)
    names = summary.single_rpt_feature_names(400)
    status = dict(zip(names, valid))
    assert not status["pulse_r_0p5c_mean_400"]
    assert not status["pulse_r_0p5c_soc_span_400"]
    assert status["pulse_r_0p1c_mean_400"]
    assert status["m_capacity_200"]
