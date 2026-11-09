import pytest
import numpy as np

from degradation import joule_mj1_protocol as protocol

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


@pytest.mark.parametrize("source_voltage_v", [3.900004, 3.912345])
def test_pybamm_cycle_builder_round_trips_source_voltage_cutoffs(monkeypatch, source_voltage_v):
    from types import SimpleNamespace
    import sys

    calls = []

    def c_rate(value, **kwargs):
        calls.append(("CC", value, kwargs))
        return SimpleNamespace(value=value, **kwargs)

    def voltage(value, **kwargs):
        calls.append(("CV", value, kwargs))
        return SimpleNamespace(value=value, **kwargs)

    monkeypatch.setitem(
        sys.modules,
        "pybamm",
        SimpleNamespace(step=SimpleNamespace(c_rate=c_rate, voltage=voltage)),
    )
    specs = cycle_step_list("D")
    specs[0]["until_voltage_v"] = source_voltage_v
    monkeypatch.setattr(protocol, "cycle_step_list", lambda _code: specs)

    steps = pybamm_cycle_steps("D", max_step_duration="48 hours")

    assert len(steps) == 6
    assert [call[0] for call in calls] == ["CC", "CV", "CC", "CV", "CC", "CV"]
    assert [step.value for step in steps] == [-2.0, 3.9, -0.5, 4.2, 1.0, 2.5]
    assert [step.duration for step in steps] == ["48 hours"] * 6
    assert steps[0].termination == f"{source_voltage_v!r} V"
    assert float(steps[0].termination.removesuffix(" V")) == source_voltage_v
    assert steps[2].termination == "4.2 V"


def _fresh_reference():
    return {
        "cell_id": 1,
        "protocol_code": "DMMMM",
        "nominal_soc_targets_pct": np.arange(40.0, 80.1, 2.5),
        "charge_c_rates": np.asarray([0.1, 0.5]),
        "reference_voltage_v": np.vstack(
            (
                np.linspace(3.60, 4.00, 17),
                np.linspace(3.70, 4.10, 17),
            )
        ),
        "reference_id": "cell_1_fresh_first_logged_voltage",
        "source": {
            "relative_path": "raw/relaxation data/F/RAW CSV/F_1.csv",
            "sha256": "a" * 64,
            "row_zero_based": 0,
            "columns_zero_based_by_mode": {
                "0.1C": list(range(1, 18)),
                "0.5C": list(range(18, 35)),
            },
        },
        "source_matched": False,
        "controller_stop_event_verified": False,
    }


def test_full_nominal_rpt_plan_has_two_ordered_modes_and_unique_phases():
    plan = protocol.nominal_rpt_batch_plan(100, _fresh_reference())
    batches = plan["batches"]

    assert plan["rpt_cycle"] == 100
    assert plan["reference_id"] == "cell_1_fresh_first_logged_voltage"
    assert plan["reference_source"] == _fresh_reference()["source"]
    assert plan["source_matched"] is False
    assert plan["controller_stop_event_verified"] is False
    assert plan["batch_count"] == len(batches) == 38
    assert plan["step_count"] == sum(len(batch["steps"]) for batch in batches) == 144
    assert [batch["batch_index"] for batch in batches] == list(range(38))
    assert [batch["kind"] for batch in batches[:19]] == ["pulse_point"] * 17 + [
        "full_charge", "full_discharge",
    ]
    assert [batch["kind"] for batch in batches[19:]] == ["pulse_point"] * 17 + [
        "full_charge", "full_discharge",
    ]
    assert {batch["mode_c_rate"] for batch in batches[:19]} == {0.1}
    assert {batch["mode_c_rate"] for batch in batches[19:]} == {0.5}
    assert [batch["soc_index"] for batch in batches[:17]] == list(range(17))
    assert batches[9]["nominal_soc_target_pct"] == 62.5
    assert batches[9]["steps"][0]["until_voltage_v"] == pytest.approx(3.60 + 9 * 0.025)
    assert batches[9]["steps"][0]["termination_kind"] == "event"
    rest1 = batches[9]["steps"][1]
    assert rest1["control"] == "REST"
    assert rest1["direction"] == "rest"
    assert rest1["termination_kind"] == "duration"
    assert rest1["duration_s"] == 600
    pulse_step = batches[9]["steps"][2]
    assert pulse_step["control"] == "CC"
    assert pulse_step["direction"] == "discharge"
    assert pulse_step["c_rate"] == 2.0
    assert pulse_step["termination_kind"] == "duration"
    assert pulse_step["duration_s"] == 10
    assert "until_voltage_v" not in pulse_step
    rest2 = batches[9]["steps"][3]
    assert rest2["control"] == "REST" and rest2["duration_s"] == 1200
    assert batches[28]["steps"][0]["until_voltage_v"] == pytest.approx(3.70 + 9 * 0.025)
    assert batches[28]["steps"][1]["duration_s"] == 1800
    assert batches[17]["steps"][0]["until_voltage_v"] == 4.2
    assert batches[17]["steps"][1]["until_current_c_rate"] == 0.05
    assert batches[18]["steps"][0]["until_voltage_v"] == 2.5
    assert batches[18]["steps"][1]["until_current_c_rate"] == 0.05
    assert batches[36]["steps"][1]["until_current_c_rate"] == 0.2
    assert all(step["termination_kind"] == "event" for step in batches[17]["steps"])
    assert all(step["termination_kind"] == "event" for step in batches[18]["steps"])
    phases = [step["phase"] for batch in batches for step in batch["steps"]]
    assert len(phases) == len(set(phases))
    assert all(phase.isascii() for phase in phases)


def test_rpt100_anchor_plan_keeps_only_point_one_discharge_and_full_point_five_mode():
    plan = protocol.nominal_rpt_batch_plan(
        100, _fresh_reference(), anchor_at_0p1c_discharge=True,
    )
    batches = plan["batches"]

    assert plan["batch_count"] == len(batches) == 20
    assert plan["step_count"] == sum(len(batch["steps"]) for batch in batches) == 74
    assert batches[0]["mode_c_rate"] == 0.1
    assert batches[0]["kind"] == "full_discharge"
    assert len(batches[0]["steps"]) == 2
    assert all(batch["mode_c_rate"] == 0.5 for batch in batches[1:])
    assert [batch["kind"] for batch in batches[1:]] == ["pulse_point"] * 17 + [
        "full_charge", "full_discharge",
    ]


@pytest.mark.parametrize("cycle", [200, 300, 400, 500])
def test_any_rpt_accepts_explicit_zero_point_one_c_discharge_anchor(cycle):
    plan = protocol.nominal_rpt_batch_plan(
        cycle, _fresh_reference(), anchor_at_0p1c_discharge=True,
    )
    assert plan["batch_count"] == 20 and plan["step_count"] == 74


def test_rpt500_reference_plan_does_not_add_m501():
    plan = protocol.nominal_rpt_batch_plan(500, _fresh_reference())
    phases = [step["phase"] for batch in plan["batches"] for step in batch["steps"]]
    assert all("M501" not in phase for phase in phases)


@pytest.mark.parametrize("mutation", [
    lambda reference: reference.update(reference_id="other"),
    lambda reference: reference.update(cell_id=2),
    lambda reference: reference.update(protocol_code="INVALID"),
    lambda reference: reference.update(nominal_soc_targets_pct=np.arange(41.0, 81.1, 2.5)),
    lambda reference: reference.update(source_matched=True),
    lambda reference: reference.update(controller_stop_event_verified=True),
    lambda reference: reference["source"].update(relative_path="raw/other.csv"),
    lambda reference: reference["source"].update(row_zero_based=1),
    lambda reference: reference["source"].update(
        columns_zero_based_by_mode={"0.1C": [], "0.5C": []},
    ),
    lambda reference: reference["reference_voltage_v"].__setitem__((0, 2), np.nan),
    lambda reference: reference["reference_voltage_v"].__setitem__((1, 4), 4.25),
    lambda reference: reference["reference_voltage_v"].__setitem__((0, 4), 3.60),
])
def test_rpt_plan_rejects_wrong_reference_identity_axis_or_voltage_domain(mutation):
    reference = _fresh_reference()
    mutation(reference)
    with pytest.raises(ValueError):
        protocol.nominal_rpt_batch_plan(100, reference)


def test_generic_stage_list_uses_each_cell_history():
    blocks = protocol.cell_stage_list("DMMMD", 7, start_cycle=101, end_cycle=500)
    assert [block["protocol_code"] for block in blocks] == ["M", "M", "M", "D"]
    assert [block["cell_id"] for block in blocks] == [7, 7, 7, 7]
    assert blocks[0]["first_cycle"] == 101 and blocks[-1]["last_cycle"] == 500
    assert blocks[0]["cycle_steps"][0]["c_rate"] == 0.5
    assert blocks[-1]["cycle_steps"][0]["c_rate"] == 2.0


def test_generic_stage_list_rejects_bad_history():
    with pytest.raises(ValueError, match="five M/D/H"):
        protocol.cell_stage_list("DMMMX", 1)
