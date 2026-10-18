import pytest

from degradation.joule_mj1_protocol import (
    CELL_1_STAGE_CODES,
    cell_1_stage_list,
    cycle_step_list,
    pybamm_cycle_steps,
    rpt_mode_list,
)


@pytest.mark.parametrize(
    ("code", "first_rate", "first_voltage"),
    [("M", 0.5, 3.8), ("D", 2.0, 3.9), ("H", 2.0, 4.0)],
)
def test_table_s19_and_methods_define_six_ordered_cycle_steps(code, first_rate, first_voltage):
    steps = cycle_step_list(code)
    assert [step["phase"] for step in steps] == [
        "CC1", "CV1", "CC2", "CV2", "discharge_CC", "discharge_CV"
    ]
    assert (steps[0]["c_rate"], steps[0]["until_voltage_v"]) == (first_rate, first_voltage)
    assert (steps[1]["voltage_v"], steps[1]["until_current_c_rate"]) == (first_voltage, 0.1)
    assert (steps[2]["c_rate"], steps[2]["until_voltage_v"]) == (0.5, 4.2)
    assert (steps[3]["voltage_v"], steps[3]["until_current_c_rate"]) == (4.2, 0.05)
    assert (steps[4]["c_rate"], steps[4]["until_voltage_v"]) == (1.0, 2.5)
    assert (steps[5]["voltage_v"], steps[5]["until_current_c_rate"]) == (2.5, 0.1)
    assert [step["direction"] for step in steps] == ["charge"] * 4 + ["discharge"] * 2
    assert steps[0]["nominal_current_a"] == first_rate * 3.5


def test_table_s1_assigns_cell_1_dmmmm_and_100_cycle_conditional_range():
    assert CELL_1_STAGE_CODES == ("D", "M", "M", "M", "M")
    full = cell_1_stage_list()
    assert [(part["first_cycle"], part["last_cycle"], part["protocol_code"]) for part in full] == [
        (1, 100, "D"), (101, 200, "M"), (201, 300, "M"),
        (301, 400, "M"), (401, 500, "M"),
    ]
    assert [part["rpt_after_cycle"] for part in full] == [100, 200, 300, 400, 500]
    conditional = cell_1_stage_list(start_cycle=101)
    assert len(conditional) == 4
    assert all(part["protocol_code"] == "M" and part["repeat_cycles"] == 100 for part in conditional)
    assert sum(part["repeat_cycles"] for part in conditional) == 400


@pytest.mark.parametrize("start,end", [(0, 100), (101, 501), (200, 100), (True, 100)])
def test_stage_list_rejects_invalid_cycle_range(start, end):
    with pytest.raises(ValueError):
        cell_1_stage_list(start, end)


def test_rpt_modes_keep_pulse_preparation_separate_from_aging_cycle():
    low, high = rpt_mode_list()
    assert low["soc_targets_pct"] == [40.0 + 2.5 * index for index in range(17)]
    assert high["soc_targets_pct"] == low["soc_targets_pct"]
    assert (low["charge_c_rate"], low["rest_before_pulse_min"]) == (0.1, 10)
    assert (high["charge_c_rate"], high["rest_before_pulse_min"]) == (0.5, 30)
    assert low["pulse_c_rate"] == high["pulse_c_rate"] == 2.0
    assert low["pulse_duration_s"] == high["pulse_duration_s"] == 10
    assert low["rest_after_pulse_min"] == high["rest_after_pulse_min"] == 20
    assert low["full_discharge_steps"][-1]["until_current_c_rate"] == 0.05
    assert high["full_discharge_steps"][-1]["until_current_c_rate"] == 0.2


def test_pybamm_adapter_preserves_charge_discharge_sign_and_parses_one_cycle():
    import pybamm

    steps = pybamm_cycle_steps("D")
    assert [step.direction for step in steps] == ["charge"] * 4 + ["discharge"] * 2
    assert steps[0].value == -2.0
    assert steps[2].value == -0.5
    assert steps[4].value == 1.0
    assert len(pybamm.Experiment([tuple(steps)]).steps) == 6
