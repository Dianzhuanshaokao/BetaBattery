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
                "voltage_v": 4.2 - 0.85 * point,
                "temperature_k": 298.15,
                "cycle": cycle,
                "source_row": source_row,
            })
            source_row += 1
    return pd.DataFrame(rows)


def test_selector_uses_first_two_qualified_constant_current_rates():
    inference, blind = select_qualified_constant_current_curves(_traces())

    assert inference["cycle"].iat[0] == 0
    assert blind["cycle"].iat[0] == 0
    assert inference["current_a"].mean() == pytest.approx(-3.5)
    assert blind["current_a"].mean() == pytest.approx(-1.75)


def test_selector_rejects_when_fewer_than_two_constant_current_curves_exist():
    traces = _traces().query("step_index == 10").copy()

    with pytest.raises(ValueError, match="two qualified"):
        select_qualified_constant_current_curves(traces)


def test_selector_rejects_non_constant_discharge_segment():
    traces = _traces().query("step_index in [10, 11]").copy()
    for cycle, step in [(0, 10), (0, 11)]:
        mask = (traces["cycle"] == cycle) & (traces["step_index"] == step)
        traces.loc[mask, "current_a"] = [-3.5, -3.0, -3.5]

    with pytest.raises(ValueError, match="two qualified"):
        select_qualified_constant_current_curves(traces)


def test_selector_rejects_partial_constant_current_segment():
    traces = _traces().query("step_index in [10, 11]").copy()
    traces.loc[traces["step_index"] == 11, "voltage_v"] = [4.1, 3.9, 3.7]

    with pytest.raises(ValueError, match="two qualified"):
        select_qualified_constant_current_curves(traces)


def test_selector_rejects_unvalidated_constant_current_rate():
    traces = _traces().query("step_index in [10, 11]").copy()
    traces.loc[:, "current_a"] = -2.8  # 0.8C is not in the validated VITO rate set.

    with pytest.raises(ValueError, match="two qualified"):
        select_qualified_constant_current_curves(traces)


def test_selector_rejects_brief_interior_rest_hidden_by_point_fraction():
    traces = pd.DataFrame({"time_s": np.arange(100, dtype=float),
                           "voltage_v": np.linspace(4.2, 2.5, 100),
                           "current_a": [-.175] * 100, "source_row": np.arange(100),
                           "step_index": 98, "cycle": 0})
    interrupted = traces.assign(step_index=108, source_row=np.arange(100, 200),
                                time_s=np.arange(100, 200, dtype=float))
    interrupted.loc[50, "current_a"] = 0.
    with pytest.raises(ValueError, match="two qualified"):
        select_qualified_constant_current_curves(pd.concat([traces, interrupted], ignore_index=True))
