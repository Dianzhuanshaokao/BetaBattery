import numpy as np
import pandas as pd
import pytest

from calibration.mj1_ageing_exposure import (
    build_intervals, integrate_ageing_traces,
    outside_ageing_runs, summarize_intervals,
)
from calibration.mj1_resistance_protocol import (
    build_pulse_contracts,
    matched_pulse_steps,
    endpoint_resistance_ohm,
    simulated_pulse_resistance_ohm,
)


def test_exposure_integrates_only_ageing_rows_within_each_run(tmp_path):
    summary = pd.DataFrame([
        {"rpt_id": 0, "source_row_start": 0, "source_row_end": 1,
         "timestamp_start_s": 0.0, "timestamp_end_s": 10.0},
        {"rpt_id": 1, "source_row_start": 8, "source_row_end": 9,
         "timestamp_start_s": 30.0, "timestamp_end_s": 40.0},
    ])
    runs = pd.DataFrame([
        {"measurement_id": 1, "source_row_start": 2, "source_row_end": 4,
         "row_count": 3, "phase": "ageing", "measurement_role": "charge_other",
         "duration_s": 2.0},
        {"measurement_id": 2, "source_row_start": 5, "source_row_end": 7,
         "row_count": 3, "phase": "ageing", "measurement_role": "discharge_other",
         "duration_s": 2.0},
    ])
    intervals, selected = build_intervals(summary, runs)
    assert len(intervals) == 1
    assert intervals.iloc[0].elapsed_s == 20.0
    assert selected.measurement_id.tolist() == [1, 2]

    traces = pd.DataFrame([
        [0, 0, 0.0, 0.0, 4.0, 0.0, 0.0, "ECU"],
        [1, 0, 10.0, 0.0, 4.0, 0.0, 0.0, "ECU"],
        [2, 1, 11.0, 1.0, 3.9, 0.0, 0.0, "ageing"],
        [3, 1, 12.0, 1.0, 3.9, 1/3600, 0.0, "ageing"],
        [4, 1, 13.0, 1.0, 3.9, 2/3600, 0.0, "ageing"],
        [5, 2, 14.0, -2.0, 3.8, 0.0, 0.0, "ageing"],
        [6, 2, 15.0, -2.0, 3.8, 0.0, 2/3600, "ageing"],
        [7, 2, 16.0, -2.0, 3.8, 0.0, 4/3600, "ageing"],
        [8, 3, 30.0, 0.0, 3.8, 0.0, 0.0, "SCU"],
    ], columns=["source_row", "measurement_id", "timestamp_s", "current_a", "voltage_v",
                "charge_capacity_ah", "discharge_capacity_ah", "phase"])
    trace_path = tmp_path / "traces.csv"
    traces.to_csv(trace_path, index=False)

    integrated, endpoints = integrate_ageing_traces(trace_path, selected, (), chunksize=2)
    assert endpoints == {}
    assert integrated.measurement_span_s.tolist() == pytest.approx([2.0, 2.0])
    assert integrated.charge_ah.tolist() == pytest.approx([2 / 3600, 0.0])
    assert integrated.discharge_ah.tolist() == pytest.approx([0.0, 4 / 3600])
    assert integrated.trace_row_count.tolist() == [3, 3]
    aggregate = summarize_intervals(intervals, integrated)
    assert aggregate.iloc[0].other_measurement_span_s == 0
    assert aggregate.iloc[0].outside_measurement_spans_s == pytest.approx(16.0)


def test_stable_capacity_counters_do_not_invent_ah_across_a_long_gap(tmp_path):
    runs = pd.DataFrame([{"measurement_id": 1, "source_row_start": 0,
                          "source_row_end": 1, "row_count": 2, "phase": "ageing",
                          "duration_s": 1_000_000.0}])
    trace = pd.DataFrame([
        [0, 1, 0.0, 0.2, 4.0, 0.5, 0.1, "ageing"],
        [1, 1, 1_000_000.0, 0.0, 3.8, 0.5, 0.1, "ageing"],
    ], columns=["source_row", "measurement_id", "timestamp_s", "current_a", "voltage_v",
                "charge_capacity_ah", "discharge_capacity_ah", "phase"])
    path = tmp_path / "traces.csv"
    trace.to_csv(path, index=False)

    integrated, _ = integrate_ageing_traces(path, runs, (), chunksize=1)

    assert integrated.charge_ah.iloc[0] == 0.0
    assert integrated.discharge_ah.iloc[0] == 0.0
    assert integrated.max_sample_gap_s.iloc[0] == pytest.approx(1_000_000.0)


def test_ageing_before_first_and_after_last_rpt_are_separate_windows():
    rpt = pd.DataFrame([
        {"rpt_id": 0, "source_row_start": 4, "source_row_end": 5},
        {"rpt_id": 1, "source_row_start": 8, "source_row_end": 9},
    ])
    runs = pd.DataFrame([
        {"measurement_id": 0, "source_row_start": 0, "source_row_end": 3, "phase": "ageing"},
        {"measurement_id": 1, "source_row_start": 6, "source_row_end": 7, "phase": "ageing"},
        {"measurement_id": 2, "source_row_start": 10, "source_row_end": 11, "phase": "ageing"},
    ])
    outside = outside_ageing_runs(rpt, runs, selected_count=1)

    assert outside.measurement_id.tolist() == [0, 2]
    assert outside.window.tolist() == ["before_first_rpt", "after_last_rpt"]


def test_pulse_contract_and_simulated_r_share_the_same_endpoints():
    summary = pd.DataFrame([{"rpt_id": 0, "resistance_ohm": 0.06,
                             "resistance_measurement_id": 5}])
    dcir = pd.DataFrame([{"rpt_id": 0, "measurement_id": 5, "direction": "discharge",
                          "baseline_source_row": 10, "source_row_start": 11, "source_row_end": 12,
                          "pulse_duration_s": 30.0, "delta_voltage_v": -0.21,
                          "delta_current_a": -3.5, "resistance_ohm": 0.06}])
    measurements = pd.DataFrame([
        {"measurement_id": 4, "source_row_start": 9, "source_row_end": 10,
         "duration_s": 600.0, "phase": "SCU", "measurement_role": "rest",
         "current_median_a": 0.0},
        {"measurement_id": 5, "source_row_start": 11, "source_row_end": 12,
         "duration_s": 30.0, "phase": "SCU", "measurement_role": "pulse_candidate",
         "current_median_a": -3.5},
    ])
    endpoints = {10: (100.0, 4.0, 0.0, 4), 11: (100.0, 3.99, -3.5, 5),
                 12: (130.0, 3.79, -3.5, 5)}

    pulse = build_pulse_contracts(summary, dcir, measurements, endpoints).iloc[0]
    assert pulse.rest_measurement_id == 4
    assert pulse.rest_duration_s == 600.0
    assert pulse.soc_pct != pulse.soc_pct  # source does not establish pulse SOC
    assert pulse.measured_resistance_ohm == pytest.approx(0.06)
    assert endpoint_resistance_ohm(4.0, 0.0, 3.79, -3.5) == pytest.approx(0.06)

    class Variable:
        def __init__(self, values):
            self.entries = np.asarray(values)

    rest = {"Terminal voltage [V]": Variable([4.0]), "Current [A]": Variable([0.0])}
    discharge = {"Terminal voltage [V]": Variable([3.99, 3.79]),
                 "Current [A]": Variable([3.5, 3.5]),
                 "Time [s]": Variable([100.0, 130.0])}
    assert simulated_pulse_resistance_ohm(rest, discharge) == pytest.approx(0.06)


def test_matched_pulse_steps_use_source_rest_and_discharge_current():
    import pybamm

    contract = pd.Series({"rest_duration_s": 299.9, "pulse_duration_s": 29.998,
                          "pulse_current_median_a": -3.4996})
    rest, pulse = matched_pulse_steps(pybamm, contract)

    assert rest.duration == pytest.approx(299.9)
    assert pulse.duration == pytest.approx(29.998)
    assert pulse.value == pytest.approx(3.4996)  # PyBaMM discharge is positive
