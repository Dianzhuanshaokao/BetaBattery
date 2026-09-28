import numpy as np
import pandas as pd
import pytest

from calibration.mj1_degradation_likelihood import (
    channel_spans,
    masked_student_t_nll,
    relative_observations,
)


def _observations():
    return pd.DataFrame(
        [
            [78, 0, 100.0, 0.050, 0.0, 0.0, 0.0, True, True, True, True, True],
            [78, 1, 95.0, 0.055, np.nan, np.nan, np.nan, True, True, False, False, False],
            [78, 2, 90.0, 0.060, 2.0, 3.0, 4.0, True, True, True, True, True],
            [91, 0, np.nan, 0.040, 0.0, 0.0, 0.0, False, True, True, True, True],
            [91, 1, 100.0, np.nan, np.nan, np.nan, np.nan, True, False, False, False, False],
        ],
        columns=[
            "cell_id", "rpt_id", "soh_pct", "resistance_ohm", "lli_pct",
            "lam_ne_pct", "lam_pe_pct", "soh_mask", "resistance_mask",
            "lli_mask", "lam_ne_mask", "lam_pe_mask",
        ],
    )


def test_relative_observations_use_per_cell_channel_references_without_filling():
    values, mask, references = relative_observations(_observations())

    assert values.shape == mask.shape == (5, 5)
    assert values[0].tolist() == pytest.approx([0.0, 0.0, 0.0, 0.0, 0.0])
    assert values[1, :2].tolist() == pytest.approx([-5.0, 0.1])
    assert np.isnan(values[1, 2:]).all()
    assert values[2].tolist() == pytest.approx([-10.0, 0.2, 2.0, 3.0, 4.0])
    assert np.isnan(values[3, 0])
    assert values[3, 1:].tolist() == pytest.approx([0.0, 0.0, 0.0, 0.0])
    assert values[4, 0] == pytest.approx(0.0)
    assert np.isnan(values[4, 1:]).all()
    assert references["91"]["soh_pct"]["rpt_id"] == 1
    assert references["91"]["resistance_ohm"]["rpt_id"] == 0


def test_relative_observations_reject_mask_value_disagreement():
    observations = _observations()
    observations.loc[1, "lli_mask"] = True

    with pytest.raises(ValueError, match="mask/value disagreement"):
        relative_observations(observations)


def test_likelihood_reference_keeps_source_id_and_display_label():
    observations = _observations()
    observations["rpt_label"] = ["RPT0", "RPT1", "RPT2", "RPT1", "RPT2"]

    _, _, references = relative_observations(observations)

    assert references["91"]["resistance_ohm"]["rpt_id"] == 0
    assert references["91"]["resistance_ohm"]["rpt_label"] == "RPT1"
    assert references["91"]["soh_pct"]["rpt_id"] == 1
    assert references["91"]["soh_pct"]["rpt_label"] == "RPT2"


def test_masked_student_t_is_channel_balanced_and_ignores_missing_buffers():
    observed, mask, _ = relative_observations(_observations())
    scales = channel_spans(observed, mask)
    prediction = observed.copy()
    base = masked_student_t_nll(prediction, observed, mask, scales=scales, dof=4.0)

    shifted = prediction.copy()
    for feature_idx, scale in enumerate(scales):
        shifted[mask[:, feature_idx], feature_idx] += scale
    offset = masked_student_t_nll(shifted, observed, mask, scales=scales, dof=4.0)

    assert offset["total_nll"] > base["total_nll"]
    assert base["counts"] == [4, 4, 3, 3, 3]
    assert base["weights"] == pytest.approx([0.2] * 5)

    observed_buffer = np.where(mask, observed, 1e12)
    prediction_buffer = np.where(mask, prediction, -1e12)
    buffered = masked_student_t_nll(
        prediction_buffer, observed_buffer, mask, scales=scales, dof=4.0
    )
    assert buffered["total_nll"] == pytest.approx(base["total_nll"])
