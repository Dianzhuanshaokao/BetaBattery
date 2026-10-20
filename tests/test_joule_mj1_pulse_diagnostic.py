"""Check model pulse sampling and prevent unqualified source-R claims."""

from types import SimpleNamespace

import numpy as np
import pybamm
import pytest

from degradation.joule_mj1_pulse_diagnostic import (
    build_model_rpt_pulse_definition,
    diagnose_model_rpt_pulse,
    extract_nominal_pulse_diagnostic,
)


def _step(start, duration, voltage, current):
    model = pybamm.BaseModel()
    model.variables = {
        "Terminal voltage [V]": pybamm.StateVector(slice(0, 1)),
        "Current [A]": pybamm.Scalar(current),
    }
    # These scalar/StateVector expressions already use the solution state.
    model._variables_processed.update(model.variables)
    return pybamm.Solution(
        np.array([start, start + duration]),
        np.array([voltage], dtype=float),
        model,
        {},
    )


def _triplet(*, rest_current=0, pulse_duration=10, pulse_current=7, gap=0):
    before = _step(0, 600, [3.8, 3.8], rest_current)
    pulse = _step(600 + gap, pulse_duration, [3.73, 3.66], pulse_current)
    after = _step(600 + gap + pulse_duration, 1200, [3.7, 3.79], 0)
    after.cycles = [SimpleNamespace(steps=[before, pulse, after])]
    return after


def test_model_first_sample_and_10s_endpoint_are_distinct_and_unqualified():
    result = extract_nominal_pulse_diagnostic(_triplet(), preparation_charge_c_rate=0.1)
    assert result["model_first_sample_drop_ohm"] == pytest.approx(0.01)
    assert result["model_10s_endpoint_drop_ohm"] == pytest.approx(0.02)
    assert result["source_matched_resistance_claimed"] is False
    assert result["source_selected_voltage_row_elapsed_time_verified"] is False
    assert result["source_preparation_soc_state_verified"] is False


@pytest.mark.parametrize("kwargs,message", [
    ({"rest_current": 0.1}, "zero current"),
    ({"pulse_duration": 9}, "nominal durations"),
    ({"pulse_current": -7}, "2C discharge"),
    ({"gap": 1}, "consecutive"),
])
def test_incomplete_or_mismatched_pulse_protocol_is_rejected(kwargs, message):
    with pytest.raises(ValueError, match=message):
        extract_nominal_pulse_diagnostic(_triplet(**kwargs), preparation_charge_c_rate=0.1)


def test_existing_strict_event_api_remains_available_and_rejects_missing_events():
    definition = build_model_rpt_pulse_definition(
        rpt_cycle=100,
        preparation_charge_c_rate=0.1,
        nominal_soc_target_pct=40,
        actual_soc_target_pct=39.5,
        soc_definition_id="official_v1.0.4_SOC_Data",
        initial_state={"explicit": "test model state"},
    )
    record = diagnose_model_rpt_pulse(definition, {})
    assert record["model_dcir_candidate_available"] is False
    assert record["cross_source_dcir_likelihood_qualified"] is False
