"""Observation-level series resistance used by the pulse comparison."""

import numpy as np
import pytest

from calibration.joule_mj1_7d_series_resistance import (
    apply_series_resistance,
    difference_cancels,
    load_series_resistance,
)


def test_registered_value_is_the_median_offset():
    contract = load_series_resistance()
    assert contract["series_resistance_ohm"] == pytest.approx(0.01285)
    assert contract["scientific_acceptance"] is False
    assert contract["source_matched"] is False


def test_absolute_resistance_shifts_by_the_registered_value():
    array = np.asarray([[0.029, 0.031], [0.030, 0.032]])
    shifted = apply_series_resistance(array)
    assert np.allclose(shifted - array, 0.01285, rtol=0.0, atol=1e-15)


def test_target_reference_difference_is_invariant():
    assert difference_cancels() is True
