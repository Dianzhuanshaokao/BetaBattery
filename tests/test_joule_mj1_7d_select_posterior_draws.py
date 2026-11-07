"""Selection of three descriptive forward draws from a posterior sample matrix."""

import json

import numpy as np
import pytest

from scripts.joule_mj1_7d_select_posterior_draws import select_draws, select_local_draws


def test_selection_uses_exact_mean_and_nearest_quantile_rows():
    rng = np.random.default_rng(4)
    samples = rng.normal(size=(200, 7))
    samples[:, 5] *= 10.0
    payload = select_draws(samples)
    axis = int(np.argmax(samples.std(axis=0, ddof=1)))
    assert payload["quantile_axis_index"] == axis
    mean_draw, low_draw, high_draw = payload["draws"]
    assert np.array_equal(np.asarray(mean_draw["seven_d_log10"]), samples.mean(axis=0))
    assert np.array_equal(
        np.asarray(low_draw["seven_d_log10"]), samples[low_draw["sample_row"]]
    )
    assert np.array_equal(
        np.asarray(high_draw["seven_d_log10"]), samples[high_draw["sample_row"]]
    )
    q10, q90 = np.percentile(samples[:, axis], [10, 90])
    low_row = int(np.argmin(np.abs(samples[:, axis] - q10)))
    high_row = int(np.argmin(np.abs(samples[:, axis] - q90)))
    assert low_draw["sample_row"] == low_row
    assert high_draw["sample_row"] == high_row


def test_local_selection_returns_rows_nearest_anchor():
    samples = np.zeros((10, 7))
    samples[:, 0] = np.arange(10, dtype=float)
    anchor = np.array([1.2, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    payload = select_local_draws(samples, anchor, count=3)
    assert payload["selection_method"] == "local_posterior_nearest_anchor_rows"
    rows = [draw["sample_row"] for draw in payload["draws"]]
    assert rows == [1, 2, 0]
    for draw in payload["draws"]:
        assert np.array_equal(
            np.asarray(draw["seven_d_log10"]), samples[draw["sample_row"]]
        )
        assert draw["anchor_max_abs_distance_log10"] == pytest.approx(
            np.max(np.abs(samples[draw["sample_row"]] - anchor))
        )


def test_selection_rejects_non_finite_or_wrong_shape():
    with pytest.raises(ValueError):
        select_draws(np.zeros((20, 6)))
    bad = np.zeros((20, 7))
    bad[0, 0] = np.nan
    with pytest.raises(ValueError):
        select_draws(bad)
