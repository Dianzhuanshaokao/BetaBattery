import numpy as np
import pandas as pd
import pytest

from calibration.vito_observation import select_qualified_constant_current_curves


def _traces():
    rows = []
    source_row = 0
    for cycle, current in [(0, -3.5), (0, -1.75), (1, -3.5), (2, -3.5)]:
        step = {(-3.5, 0): 10, (-1.75, 0): 11, (-3.5, 1): 20, (-3.5, 2): 30}[(current, cycle)]
        for point in range(3):
            rows.append({
                "time_s": float(source_row),
                "step_index": step,
                "current_a": current,
                "voltage_v": 4.1 - 0.1 * point,
                "temperature_k": 298.15,
                "cycle": cycle,
                "source_row": source_row,
            })
            source_row += 1
    return pd.DataFrame(rows)


def test_selector_uses_first_two_qualified_near_1c_discharge_curves():
    inference, blind = select_qualified_constant_current_curves(_traces())

    assert inference["cycle"].iat[0] == 0
    assert blind["cycle"].iat[0] == 1
    assert inference["current_a"].mean() == pytest.approx(-3.5)
    assert blind["current_a"].mean() == pytest.approx(-3.5)


def test_selector_rejects_nearest_rate_substitution():
    traces = _traces()
    traces.loc[traces["current_a"] == -3.5, "current_a"] = -1.75

    with pytest.raises(ValueError, match="two qualified"):
        select_qualified_constant_current_curves(traces)


def test_selector_rejects_non_constant_discharge_segment():
    traces = _traces()
    for cycle, step in [(0, 10), (1, 20)]:
        mask = (traces["cycle"] == cycle) & (traces["step_index"] == step)
        traces.loc[mask, "current_a"] = [-3.5, -3.0, -3.5]

    with pytest.raises(ValueError, match="two qualified"):
        select_qualified_constant_current_curves(traces)
