import numpy as np
import pytest

from scripts.diagnose_mj1_conditioning import (
    candidate_audit,
    observation_audit,
    support_audit,
)


def test_observation_audit_uses_actual_training_rows_not_centroids():
    train = np.stack([np.zeros(100), np.ones(100), np.full(100, 2.0)])
    obs = np.full((1, 100), 0.9)
    report = observation_audit(train, obs, 0.5, 0.25)
    assert report["nearest_training_index"] == 1
    assert report["nearest_rms_in_embedding_units"] == pytest.approx(0.4)
    assert report["outside_pointwise_training_range_count"] == 0
    assert report["rate_applicability_certified"] is False


def test_parameter_audit_counts_overlap_and_single_dimension_rejections():
    x = np.full((4, 11), 0.5)
    x[0, 0] = -1.0
    x[1, :2] = 2.0
    x[2, 1] = 2.0
    saved = x.copy()
    report = support_audit(x, np.zeros(11), np.ones(11))
    assert report["joint_in_support"] == 1
    assert report["below"][0] == 1
    assert report["above"][:2] == [1, 2]
    assert report["only_this_dimension_outside"][:2] == [1, 1]
    assert report["violated_dimension_count_histogram"][:3] == [1, 2, 1]
    np.testing.assert_array_equal(saved, x)


def test_nonfinite_values_cannot_look_like_inside_prior():
    with pytest.raises(ValueError, match="finite"):
        support_audit(np.full((1, 11), np.nan), np.zeros(11), np.ones(11))


def test_embedding_scale_must_not_be_refit_or_zero():
    with pytest.raises(ValueError):
        observation_audit(np.ones((3, 100)), np.ones((1, 100)), 0.5, 0.0)


def test_candidate_audit_keeps_conditions_separate_and_counts_all_draws():
    candidates = {
        "cell78_actual": np.zeros((1024, 11)),
        "nearest_training_48158": np.ones((1024, 11)),
        "fixed_training_0": np.full((1024, 11), 0.5),
    }
    report = candidate_audit(candidates, np.zeros(11), np.ones(11))
    assert report["condition_order"] == list(candidates)
    assert report["candidate_count_per_condition"] == 1024
    assert report["generated_candidate_count"] == 3072
    assert report["conditions"]["cell78_actual"]["joint_in_support"] == 1024
    assert report["conditions"]["nearest_training_48158"]["joint_in_support"] == 1024
    assert report["conditions"]["fixed_training_0"]["joint_in_support"] == 1024


def test_candidate_audit_rejects_inconsistent_or_wrong_sized_conditions():
    valid = np.zeros((1024, 11))
    with pytest.raises(ValueError, match="exactly three"):
        candidate_audit({"only": valid}, np.zeros(11), np.ones(11))
    with pytest.raises(ValueError, match="1024"):
        candidate_audit(
            {"a": valid, "b": valid[:1], "c": valid}, np.zeros(11), np.ones(11)
        )


def test_candidate_audit_accepts_nflows_single_context_axis():
    values = np.zeros((1, 1024, 11))
    report = candidate_audit(
        {"a": values, "b": values, "c": values}, np.zeros(11), np.ones(11)
    )
    assert report["conditions"]["a"]["count"] == 1024
