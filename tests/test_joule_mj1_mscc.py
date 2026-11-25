from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest

from mscc_simulation.mscc_engine import (
    EngineResult,
    OBSERVATION_UNITS,
    SOC_CAPACITY_AH,
    mscc_charge_schedule,
    mscc_cycle_lithium_identity_residual_mol,
    protocol_current_a,
    soc_fraction_from_discharge_capacity,
    validate_mscc_action,
)


def test_cycle_lithium_identity_sums_opposite_segment_residuals():
    traces = [
        {"phase": "cc_10_20"},
        {"dryout_observables": {"lithium_balance_diagnostics_mol": {
            "inventory_vs_side_reactions_plus_lam_residual": -1.99e-9,
        }}},
        {"dryout_observables": {"lithium_balance_diagnostics_mol": {
            "inventory_vs_side_reactions_plus_lam_residual": 2.006e-9,
        }}},
    ]

    assert mscc_cycle_lithium_identity_residual_mol(traces) == pytest.approx(1.6e-11)


def test_cycle_lithium_identity_rejects_nonfinite_residual():
    traces = [
        {"dryout_observables": {"lithium_balance_diagnostics_mol": {
            "inventory_vs_side_reactions_plus_lam_residual": float("nan"),
        }}},
    ]

    with pytest.raises(ValueError, match="nonfinite"):
        mscc_cycle_lithium_identity_residual_mol(traces)


def test_action_uses_four_rated_capacity_c_rates():
    action = validate_mscc_action([0.5, 0.5, 1.5, 1.0])

    assert action == (0.5, 0.5, 1.5, 1.0)
    assert mscc_charge_schedule(action) == [
        ("cc_10_20", 0.1, 0.2, 0.5, 1.75),
        ("cc_20_40", 0.2, 0.4, 0.5, 1.75),
        ("cc_40_60", 0.4, 0.6, 1.5, 5.25),
        ("cc_60_80", 0.6, 0.8, 1.0, 3.5),
    ]
    assert SOC_CAPACITY_AH == 3.5


@pytest.mark.parametrize(
    "action",
    [
        [0.49, 0.5, 1.0, 1.0],
        [0.5, 0.5, 1.5001, 1.0],
        [0.5, 0.5, 1.0],
        [0.5, 0.5, float("nan"), 1.0],
        [0.5, 0.5, True, 1.0],
    ],
)
def test_action_rejects_non_contract_rates(action):
    with pytest.raises(ValueError):
        validate_mscc_action(action)


def test_soc_is_signed_coulomb_count_from_low_voltage_anchor():
    # Charge reduces PyBaMM's signed discharge-capacity state; discharge raises it.
    assert soc_fraction_from_discharge_capacity(2.0, 1.65) == pytest.approx(0.1)
    assert soc_fraction_from_discharge_capacity(2.0, 1.3) == pytest.approx(0.2)
    assert soc_fraction_from_discharge_capacity(2.0, 2.35) == pytest.approx(-0.1)


def test_protocol_current_sign_is_charge_positive():
    assert protocol_current_a(-1.75) == 1.75
    assert protocol_current_a(3.5) == -3.5


def test_engine_result_has_fixed_observation_and_explicit_units():
    values = {
        "soc_fraction": 0.1,
        "terminal_voltage_v": 3.5,
        "current_a": 1.75,
        "model_time_s": 120.0,
        "temperature_k": 298.15,
    }
    result = EngineResult(
        status="completed",
        phase="prepare",
        terminal_reason="prepare_complete",
        observation=values,
        trajectory=(),
    )

    assert set(result.observation) == set(OBSERVATION_UNITS)
    assert result.observation_units == OBSERVATION_UNITS
    assert result.observation["temperature_k"] == 298.15
    assert result.charge_time_s == 0.0
    json.dumps(result.as_record(), allow_nan=False)


def test_candidate_factory_preserves_input_lineage_and_forks_without_advancing_parent():
    from mscc_simulation.mscc_engine import JouleMj1MSCCEngine
    from mscc_simulation.dryout_bridge import DryoutBoundary
    from mscc_simulation.wetted_domain import SolidLithiumInventory
    from mscc_simulation.wetted_domain_boundary import AccessibleDomainBoundary

    candidate = SimpleNamespace(
        parameter_values={
            "Ambient temperature [K]": 298.15,
            "Nominal cell capacity [A.h]": 3.5,
        },
        seven_d_log10_values=(-18.0, -4.2, -7.0, -10.0, -17.5, -8.5, -24.0),
        seven_d_role="posterior_validation_draw",
        draw_index=0,
        rpt100_conditioning_state={"cell_id": 1, "rpt_cycle": 100},
        model_keys_verified=True,
        missing_model_keys=(),
    )
    boundary = AccessibleDomainBoundary(
        accessible_fraction=1.0,
        dry_pore_volume_m3=0.0,
        local=DryoutBoundary(
            pore_volume_m3=1e-6,
            jelly_roll_liquid_volume_m3=1e-6,
            reservoir_volume_m3=0.0,
            jelly_roll_lithium_mol=1e-3,
            jelly_roll_ec_mol=1e-3,
            reservoir_lithium_mol=0.0,
            reservoir_ec_mol=0.0,
            effective_wetted_fraction=1.0,
        ),
        dry_solid_increment=SolidLithiumInventory(0, 0, 0, 0, 0, 0),
    )
    engine = JouleMj1MSCCEngine.from_candidate(
        candidate,
        boundary=boundary,
        mechanical_lam_increment_mol=0.0,
        solver_factory=lambda: object(),
        var_pts={"x_n": 5},
        amount_tolerance_mol=1e-9,
        volume_tolerance_m3=1e-11,
        ec_partial_molar_volume_m3_mol=6.667e-5,
    )
    engine._prepared = True
    engine._state = object()
    engine._observation = {
        "soc_fraction": 0.1,
        "terminal_voltage_v": 3.5,
        "current_a": 0.5,
        "model_time_s": 10.0,
        "temperature_k": 298.15,
    }
    engine._degradation = {"mscc_charge": {"planar_sei_lithium_loss_mol": 1e-6}}

    branch = engine.fork()
    branch._model_time_s += 1.0
    branch._trajectory.append({"phase": "branch_only"})
    branch._degradation["mscc_charge"]["planar_sei_lithium_loss_mol"] += 1e-6

    assert branch is not engine
    assert branch._state is engine._state
    assert engine._model_time_s == 0.0
    assert engine._trajectory == []
    assert engine._degradation["mscc_charge"]["planar_sei_lithium_loss_mol"] == 1e-6


def test_mscc_step_builder_keeps_soc_and_voltage_events_named():
    import pybamm

    from mscc_simulation.mscc_engine import _MSCCWettedDomainForward

    runner = object.__new__(_MSCCWettedDomainForward)
    runner.pybamm = pybamm
    runner.max_step_duration = "48 hours"
    soc_event = pybamm.step.CustomTermination(
        "MSCC stage SOC target",
        lambda variables: variables["Discharge capacity [A.h]"] + 0.7,
    )
    step = runner._make_steps(
        [
            {
                "phase": "cc_10_20",
                "control": "CC",
                "direction": "charge",
                "c_rate": 1.0,
                "terminations": [soc_event],
                "upper_voltage_v": 4.2,
            }
        ]
    )[0]

    assert step.input_value == -3.5
    assert step.description == "cc_10_20"
    assert len(step.termination) == 2
    assert {type(event).__name__ for event in step.termination} == {
        "CustomTermination",
        "VoltageTermination",
    }

    discharge = runner._make_steps(
        [
            {
                "phase": "preparation_discharge_cc",
                "control": "CC",
                "direction": "discharge",
                "c_rate": 0.1,
                "terminations": [],
                "lower_voltage_v": 2.5,
            }
        ]
    )[0]
    assert discharge.input_value == pytest.approx(0.35)
    assert "Voltage < 2.5 [V]" in discharge.termination[0].get_event_name(discharge)


@pytest.mark.parametrize("termination", ["soc", "final_time"])
def test_multi_event_evidence_accepts_only_the_named_event(termination):
    import pybamm

    from mscc_simulation.mscc_engine import _MSCCWettedDomainForward

    runner = object.__new__(_MSCCWettedDomainForward)
    runner.pybamm = pybamm
    runner.max_step_duration = "48 hours"
    soc_event = pybamm.step.CustomTermination(
        "MSCC stage SOC target",
        lambda variables: variables["Discharge capacity [A.h]"] + 0.7,
    )
    spec = {
        "phase": "cc_10_20",
        "control": "CC",
        "direction": "charge",
        "c_rate": 1.0,
        "terminations": [soc_event],
        "upper_voltage_v": 4.2,
    }
    step = runner._make_steps([spec])[0]
    selected = step.termination[0]
    actual = (
        f"event: {selected.get_event_name(step)}"
        if termination == "soc"
        else "final time"
    )

    class StepSolution:
        t = np.asarray([0.0, 1.0])

        def __init__(self, stop):
            self.termination = stop

        def __getitem__(self, name):
            values = {
                "Terminal voltage [V]": [3.5, 3.6],
                "Current [A]": [-3.5, -3.5],
                "Discharge capacity [A.h]": [1.0, 0.999],
                "Throughput capacity [A.h]": [1.0, 1.001],
            }
            return SimpleNamespace(entries=np.asarray(values[name]))

    evidence = runner._step_evidence(spec, step, StepSolution(actual))
    assert evidence["event_completed"] is (termination == "soc")
    assert evidence["termination_kind"] == "CustomTermination"


def test_boundary_update_builds_asymmetric_native_state_handoff():
    from mscc_simulation.mscc_engine import JouleMj1MSCCEngine
    from mscc_simulation.dryout_bridge import DryoutBoundary
    from mscc_simulation.wetted_domain import SolidLithiumInventory
    from mscc_simulation.wetted_domain_boundary import AccessibleDomainBoundary

    zero_solid = SolidLithiumInventory(0, 0, 0, 0, 0, 0)
    old_boundary = SimpleNamespace(accessible_fraction=1.0)
    new_boundary = AccessibleDomainBoundary(
        accessible_fraction=0.8,
        dry_pore_volume_m3=0.2e-6,
        local=DryoutBoundary(
            pore_volume_m3=0.8e-6,
            jelly_roll_liquid_volume_m3=0.8e-6,
            reservoir_volume_m3=0.0,
            jelly_roll_lithium_mol=0.8e-3,
            jelly_roll_ec_mol=0.8e-3,
            reservoir_lithium_mol=0.0,
            reservoir_ec_mol=0.0,
            effective_wetted_fraction=1.0,
        ),
        dry_solid_increment=zero_solid,
    )
    update = SimpleNamespace(
        accepted=True,
        state=new_boundary,
        solid_transfer=SimpleNamespace(wetted=zero_solid),
        source_dfn_end_liquid_lithium_mol=1.0e-3,
        target_mixed_liquid_lithium_mol=0.8e-3,
    )

    handoff = JouleMj1MSCCEngine._handoff_after_boundary_update(old_boundary, update)

    assert handoff.source_fraction == 1.0
    assert handoff.target_fraction == 0.8
    assert handoff.source_liquid_lithium_mol == 1.0e-3
    assert handoff.target_liquid_lithium_mol == 0.8e-3
    assert handoff.target_pore_volume_m3 == 0.8e-6


def _unprepared_engine():
    from mscc_simulation.mscc_engine import JouleMj1MSCCEngine

    engine = object.__new__(JouleMj1MSCCEngine)
    engine._prepare_attempted = False
    engine._prepared = False
    engine._terminal = False
    engine._zero_anchor_discharge_capacity_ah = None
    engine._observation = None
    engine._model_time_s = 0.0
    engine._preparation_time_s = 0.0
    engine._mscc_charge_time_s = 0.0
    engine._return_discharge_time_s = 0.0
    engine._trajectory = []
    engine._call_trajectory = []
    engine._call_degradation = {}
    engine._degradation = {}
    engine.mechanical_lam_increment_mol = 0.0
    engine._call_lam_start = 0.0
    engine.amount_tolerance_mol = 2e-9
    engine.input_source = {}
    return engine


def _preparation_step(phase, termination_kind, *, discharge_capacity_ah=3.4):
    return {
        "termination_kind": termination_kind,
        "termination_event_name": f"{phase}_event",
        "discharge_capacity_ah": np.array([discharge_capacity_ah]),
        "end_time_s": 100.0,
        "start_time_s": 0.0,
        "current_a": np.array([-0.175]),
        "terminal_voltage_v": np.array([2.5]),
    }


_PREPARATION_TERMINATIONS = {
    "preparation_discharge_cc_to_2p5v": "VoltageTermination",
    "preparation_discharge_cv_to_0p175a": "CurrentTermination",
    "preparation_recharge_cc_to_10pct_soc": "CustomTermination",
}


def test_prepare_runs_0p1c_cc_cv_discharge_then_0p5c_recharge_to_10pct(monkeypatch):
    engine = _unprepared_engine()
    calls = []

    def fake_run_segment(*, spec, group, **kwargs):
        calls.append((dict(spec), group))
        step = _preparation_step(
            spec["phase"], _PREPARATION_TERMINATIONS[spec["phase"]]
        )
        engine._trajectory.append({"phase": spec["phase"], "step_result": step})
        return "completed", "named_termination_event_reached", step, None, None

    monkeypatch.setattr(engine, "_run_segment", fake_run_segment)

    result = engine.prepare()

    assert result.status == "completed"
    assert result.terminal_reason == "prepared_at_10pct_soc"
    assert result.charge_time_s == pytest.approx(100.0)
    assert engine._prepared is True
    assert engine._prepare_attempted is True
    assert engine._zero_anchor_discharge_capacity_ah == pytest.approx(3.4)
    assert [group for _, group in calls] == ["preparation"] * 3
    cc_discharge, cv_discharge, recharge = [spec for spec, _ in calls]
    assert (cc_discharge["control"], cc_discharge["direction"]) == ("CC", "discharge")
    assert cc_discharge["c_rate"] == 0.1
    assert cc_discharge["lower_voltage_v"] == 2.5
    assert cc_discharge["terminations"] == []
    assert (cv_discharge["control"], cv_discharge["direction"]) == ("CV", "discharge")
    assert cv_discharge["voltage_v"] == 2.5
    assert cv_discharge["current_cutoff_a"] == 0.175
    assert (recharge["control"], recharge["direction"]) == ("CC", "charge")
    assert recharge["c_rate"] == 0.5
    assert recharge["upper_voltage_v"] == 4.2
    assert [type(event).__name__ for event in recharge["terminations"]] == [
        "CustomTermination"
    ]
    assert "preparation_recharge_cc" in recharge["terminations"][0].name


@pytest.mark.parametrize(
    "phase, bad_kind, status, reason",
    [
        (
            "preparation_discharge_cc_to_2p5v",
            "CustomTermination",
            "solver_failure",
            "discharge_cc_voltage_event_not_reached",
        ),
        (
            "preparation_discharge_cv_to_0p175a",
            "VoltageTermination",
            "solver_failure",
            "discharge_cv_current_event_not_reached",
        ),
        (
            "preparation_recharge_cc_to_10pct_soc",
            "VoltageTermination",
            "protocol_infeasible",
            "4.2v_reached_before_preparation_10pct_soc",
        ),
    ],
)
def test_prepare_requires_the_named_preparation_events(
    monkeypatch, phase, bad_kind, status, reason
):
    engine = _unprepared_engine()
    kinds = dict(_PREPARATION_TERMINATIONS)
    kinds[phase] = bad_kind

    def fake_run_segment(*, spec, group, **kwargs):
        step = _preparation_step(spec["phase"], kinds[spec["phase"]])
        engine._trajectory.append({"phase": spec["phase"], "step_result": step})
        return "completed", "named_termination_event_reached", step, None, None

    monkeypatch.setattr(engine, "_run_segment", fake_run_segment)

    result = engine.prepare()

    assert result.status == status
    assert result.terminal_reason == reason
    assert engine._prepared is False
    assert engine._terminal is True


def _prepared_engine():
    from mscc_simulation.mscc_engine import JouleMj1MSCCEngine

    engine = object.__new__(JouleMj1MSCCEngine)
    engine._prepared = True
    engine._terminal = False
    engine._prepare_attempted = True
    engine._mscc_charge_time_s = 0.0
    engine._return_discharge_time_s = 0.0
    engine._preparation_time_s = 0.0
    engine._cycles_completed = 0
    engine.mechanical_lam_increment_mol = 0.0
    engine._zero_anchor_discharge_capacity_ah = 3.5
    engine._observation = None
    engine._call_trajectory = []
    engine._call_degradation = {}
    engine._degradation = {}
    engine._trajectory = []
    engine._model_time_s = 0.0
    engine._state = None
    engine._state_provenance = None
    engine._pending_handoff = None
    engine.boundary = None
    engine.input_source = {}
    engine.amount_tolerance_mol = 2e-9
    return engine


def test_voltage_before_80pct_soc_enters_cv_and_skips_later_cc():
    engine = _prepared_engine()
    calls = []

    def run_segment(spec=None, specs=None, group=None, **kwargs):
        assert kwargs["reaction_lithium_identity_policy"] == "record"
        calls.append(spec if specs is None else list(specs))
        if specs is not None:
            return "completed", "cv", [
                {"termination_kind": "VoltageTermination"},
                {"termination_kind": "CurrentTermination"},
            ], None, None
        if spec["phase"] == "cc_40_60":
            return "completed", "voltage", {"termination_kind": "VoltageTermination"}, None, None
        return "completed", "soc", {"termination_kind": "CustomTermination"}, None, None

    engine._run_segment = run_segment
    result = engine.run_cycle((2.0, 2.0, 1.5, 1.0))

    phases = []
    for call in calls:
        if isinstance(call, list):
            phases.extend(item["phase"] for item in call)
        else:
            phases.append(call["phase"])
    assert result.status == "completed"
    assert result.terminal_reason != "4.2v_reached_before_60pct_soc"
    assert "cc_60_80" not in phases
    assert "tail_cc_to_4p2v" not in phases
    cv_call = next(call for call in calls if isinstance(call, list))
    assert [item["phase"] for item in cv_call] == [
        "cc_40_60",
        "cv_4p2v_until_0p05c",
    ]
    assert cv_call[0]["terminations"] == []
    assert cv_call[0]["upper_voltage_v"] == 4.2
    assert cv_call[1]["control"] == "CV"
    assert cv_call[1]["voltage_v"] == 4.2
    assert cv_call[1]["current_cutoff_a"] == 0.175
    assert cv_call[1]["terminations"] == []
    assert phases[-1] == "return_discharge_1c_to_10pct_soc"


def test_four_cc_stages_then_cv_until_0p05c_without_soc_cap():
    engine = _prepared_engine()
    seen = []

    def run_segment(spec=None, specs=None, group=None, **kwargs):
        assert kwargs["reaction_lithium_identity_policy"] == "record"
        if specs is not None:
            raise AssertionError("80% SOC does not add another constant-current tail")
        seen.append(spec)
        if spec["control"] == "CV":
            return "completed", "current", {"termination_kind": "CurrentTermination"}, None, None
        return "completed", "soc", {"termination_kind": "CustomTermination"}, None, None

    engine._run_segment = run_segment
    result = engine.run_cycle((1.5, 1.0, 0.75, 0.5))
    phases = [spec["phase"] for spec in seen]

    assert result.status == "completed"
    assert phases == [
        "cc_10_20",
        "cc_20_40",
        "cc_40_60",
        "cc_60_80",
        "cv_4p2v_until_0p05c",
        "return_discharge_1c_to_10pct_soc",
    ]
    assert [seen[i]["c_rate"] for i in range(4)] == [1.5, 1.0, 0.75, 0.5]
    assert [seen[i]["target_soc_fraction"] for i in range(4)] == [0.2, 0.4, 0.6, 0.8]
    cv = seen[4]
    assert cv["terminations"] == []
    assert cv["voltage_v"] == 4.2
    assert cv["current_cutoff_a"] == 0.175


def _run_cycle_with_identity_residuals(
    monkeypatch, *, charge_residual_mol, return_residual_mol
):
    engine = _prepared_engine()

    def fake_run_segment(*, spec, group, **kwargs):
        if spec["phase"] == "return_discharge_1c_to_10pct_soc":
            residual = return_residual_mol
            termination = "CustomTermination"
        elif spec["control"] == "CV":
            residual = charge_residual_mol
            termination = "CurrentTermination"
        else:
            residual = charge_residual_mol
            termination = "CustomTermination"
        engine._call_trajectory.append(
            {
                "phase": spec["phase"],
                "dryout_observables": {
                    "lithium_balance_diagnostics_mol": {
                        "inventory_vs_side_reactions_plus_lam_residual": residual,
                    }
                },
            }
        )
        step = {"termination_kind": termination}
        return "completed", "named_termination_event_reached", step, None, None

    monkeypatch.setattr(engine, "_run_segment", fake_run_segment)
    return engine, engine.run_cycle((1.0, 1.0, 1.0, 1.0))


def test_run_cycle_accepts_opposite_segment_residuals_inside_cycle_tolerance(monkeypatch):
    # Five charge batches at +5e-10 and one return batch at -1e-9 sum to 1.5e-9.
    engine, result = _run_cycle_with_identity_residuals(
        monkeypatch, charge_residual_mol=5e-10, return_residual_mol=-1e-9
    )

    assert result.status == "completed"
    assert result.terminal_reason == "mscc_charge_and_return_discharge_complete"
    assert engine._cycles_completed == 1
    assert engine._terminal is False


def test_run_cycle_rejects_cycle_signed_residual_above_engine_tolerance(monkeypatch):
    # Five charge batches at +1e-9 and one return batch at -1e-9 sum to 4e-9.
    engine, result = _run_cycle_with_identity_residuals(
        monkeypatch, charge_residual_mol=1e-9, return_residual_mol=-1e-9
    )

    assert result.status == "boundary_rejected"
    assert result.terminal_reason == "cycle_lithium_identity_residual_exceeds_tolerance"
    assert "mol exceeds" in result.failure_message
    assert engine._cycles_completed == 0
    assert engine._terminal is True
    with pytest.raises(RuntimeError, match="terminal"):
        engine.run_cycle((1.0, 1.0, 1.0, 1.0))


def test_protocol_contract_records_the_fixed_mscc_endpoints():
    from mscc_simulation.mscc_engine import MSCC_PROTOCOL

    assert MSCC_PROTOCOL["nominal_capacity_ah"] == 3.5
    assert MSCC_PROTOCOL["temperature_k"] == 298.15
    assert MSCC_PROTOCOL["charge"]["stage_targets_soc_fraction"] == (0.2, 0.4, 0.6, 0.8)
    assert MSCC_PROTOCOL["charge"]["cv_cutoff_current_a"] == 0.175
    assert "maximum_soc_fraction" not in MSCC_PROTOCOL["charge"]
    assert MSCC_PROTOCOL["return_discharge"] == {
        "c_rate": 1.0,
        "target_soc_fraction": 0.1,
    }



def _endpoint_engine(*, include_candidate_draw=True, include_source_member=True):
    from mscc_simulation.dryout_bridge import DryoutBoundary
    from mscc_simulation.wetted_domain import SolidLithiumInventory
    from mscc_simulation.wetted_domain_boundary import AccessibleDomainBoundary
    from mscc_simulation.mscc_engine import JouleMj1MSCCEngine

    candidate_fields = {
        "parameter_values": {
            "Ambient temperature [K]": 298.15,
            "Nominal cell capacity [A.h]": 3.5,
        },
        "seven_d_log10_values": (-18.0, -4.2, -7.0, -10.0, -17.5, -8.5, -24.0),
        "seven_d_role": "interval_posterior_mean",
        "model_keys_verified": True,
        "missing_model_keys": (),
    }
    if include_candidate_draw:
        candidate_fields["draw_index"] = -1
    candidate = SimpleNamespace(**candidate_fields)
    boundary = AccessibleDomainBoundary(
        accessible_fraction=1.0,
        dry_pore_volume_m3=0.0,
        local=DryoutBoundary(
            pore_volume_m3=1e-6,
            jelly_roll_liquid_volume_m3=1e-6,
            reservoir_volume_m3=0.0,
            jelly_roll_lithium_mol=1e-3,
            jelly_roll_ec_mol=1e-3,
            reservoir_lithium_mol=0.0,
            reservoir_ec_mol=0.0,
            effective_wetted_fraction=1.0,
        ),
        dry_solid_increment=SolidLithiumInventory(0, 0, 0, 0, 0, 0),
    )
    state = object()
    handoff = object()
    provenance = {
        "cell_id": 1,
        "rpt_cycle": 200,
        "completed_event": "rpt200_two_mode_protocol_complete",
        "state_kind": "pybamm_solution",
        "source": "test",
    }
    if include_source_member:
        provenance["source_member"] = "DM/DM_1.csv"
    engine = JouleMj1MSCCEngine.from_rpt_endpoint(
        candidate=candidate,
        native_state=state,
        boundary=boundary,
        mechanical_lam_increment_mol=2.5e-7,
        pending_handoff=handoff,
        zero_anchor_discharge_capacity_ah=2.0,
        model_time_s=1234.5,
        state_provenance=provenance,
        solver_factory=lambda: object(),
        var_pts={"x_n": 5},
        amount_tolerance_mol=1e-9,
        volume_tolerance_m3=1e-11,
        ec_partial_molar_volume_m3_mol=6.667e-5,
    )
    return engine, state, handoff


def test_engine_from_rpt_endpoint_sets_native_state_anchor_and_provenance():
    engine, state, handoff = _endpoint_engine()

    assert engine._state is state
    assert engine._pending_handoff is handoff
    assert engine._zero_anchor_discharge_capacity_ah == 2.0
    assert engine._model_time_s == 1234.5
    assert engine.mechanical_lam_increment_mol == 2.5e-7
    assert engine._prepared is False
    assert engine._prepare_attempted is False
    assert engine._state_provenance["completed_event"] == "rpt200_two_mode_protocol_complete"


def test_engine_from_rpt_endpoint_preserves_source_status_and_candidate_identity():
    engine, _, _ = _endpoint_engine()

    assert engine.input_source["source_status"] == "pybamm_solution"
    assert engine.input_source["source_state_kind"] == "pybamm_solution"
    assert engine.input_source["eleven_d_draw_index"] == -1
    assert engine.input_source["source_member"] == "DM/DM_1.csv"
    assert engine.input_source["cell_id"] == 1
    assert engine.input_source["rpt_cycle"] == 200
    assert engine.input_source["source_event"] == "rpt200_two_mode_protocol_complete"
    assert engine.input_source["seven_d_role"] == "interval_posterior_mean"
    assert engine.input_source["parameter_truth_available"] is False


def test_endpoint_engine_result_records_the_same_input_provenance():
    engine, _, _ = _endpoint_engine()

    record = engine._result(
        status="completed",
        phase="preparation",
        terminal_reason="prepared_at_10pct_soc",
    ).as_record()

    assert record["source"]["source_status"] == "pybamm_solution"
    assert record["source"]["eleven_d_draw_index"] == -1
    assert record["source"]["source_member"] == "DM/DM_1.csv"


def test_endpoint_engine_does_not_fabricate_absent_candidate_or_source_identity():
    engine, _, _ = _endpoint_engine(
        include_candidate_draw=False, include_source_member=False
    )

    assert engine.input_source["source_status"] == "pybamm_solution"
    assert "eleven_d_draw_index" not in engine.input_source
    assert "source_member" not in engine.input_source


def test_prepare_from_rpt_endpoint_runs_only_0p5c_charge_to_10pct(monkeypatch):
    engine, _, _ = _endpoint_engine()
    calls = []

    def fake_run_segment(*, spec, group, **kwargs):
        calls.append((dict(spec), group))
        step = {
            "termination_kind": "CustomTermination",
            "termination_event_name": "preparation_10pct_soc",
            "discharge_capacity_ah": np.array([1.65]),
            "end_time_s": 100.0,
            "start_time_s": 0.0,
            "current_a": np.array([-1.75]),
            "terminal_voltage_v": np.array([3.6]),
        }
        return "completed", "named_termination_event_reached", step, None, None

    monkeypatch.setattr(engine, "_run_segment", fake_run_segment)
    engine._observation = {
        "soc_fraction": 0.0,
        "terminal_voltage_v": 2.5,
        "current_a": 0.0,
        "model_time_s": 1234.5,
        "temperature_k": 298.15,
    }

    result = engine.prepare_from_rpt_endpoint()

    assert result.status == "completed"
    assert len(calls) == 1
    spec, group = calls[0]
    assert group == "preparation"
    assert spec["control"] == "CC"
    assert spec["direction"] == "charge"
    assert spec["c_rate"] == 0.5
    assert len(spec["terminations"]) == 1
    assert engine._prepared is True
    assert engine._prepare_attempted is True


def test_from_candidate_accepts_non_one_cell_id_and_rejects_invalid_cell_id():
    import copy
    import dataclasses
    from mscc_simulation.mscc_engine import JouleMj1MSCCEngine

    ep, _, _ = _endpoint_engine()
    candidate = ep.candidate
    if dataclasses.is_dataclass(candidate):
        valid_candidate = dataclasses.replace(
            candidate,
            rpt100_conditioning_state={"cell_id": 8, "rpt_cycle": 200},
        )
    else:
        valid_candidate = copy.copy(candidate)
        valid_candidate.rpt100_conditioning_state = {"cell_id": 8, "rpt_cycle": 200}

    engine = JouleMj1MSCCEngine.from_candidate(
        candidate=valid_candidate,
        boundary=ep.boundary,
        mechanical_lam_increment_mol=ep.mechanical_lam_increment_mol,
        solver_factory=ep.solver_factory,
        var_pts=ep.var_pts,
        amount_tolerance_mol=ep.amount_tolerance_mol,
        volume_tolerance_m3=ep.volume_tolerance_m3,
        ec_partial_molar_volume_m3_mol=ep.ec_partial_molar_volume_m3_mol,
    )
    assert engine.input_source["cell_id"] == 8
    assert engine.input_source["rpt_cycle"] == 200

    for bad_cell_id in (0, -2, True, None, "8"):
        if dataclasses.is_dataclass(candidate):
            bad_candidate = dataclasses.replace(
                candidate,
                rpt100_conditioning_state={"cell_id": bad_cell_id, "rpt_cycle": 100},
            )
        else:
            bad_candidate = copy.copy(candidate)
            bad_candidate.rpt100_conditioning_state = {"cell_id": bad_cell_id, "rpt_cycle": 100}
        with pytest.raises(ValueError, match="cell_id|positive|RPT100|RPT200"):
            JouleMj1MSCCEngine.from_candidate(
                candidate=bad_candidate,
                boundary=ep.boundary,
                mechanical_lam_increment_mol=ep.mechanical_lam_increment_mol,
                solver_factory=ep.solver_factory,
                var_pts=ep.var_pts,
                amount_tolerance_mol=ep.amount_tolerance_mol,
                volume_tolerance_m3=ep.volume_tolerance_m3,
                ec_partial_molar_volume_m3_mol=ep.ec_partial_molar_volume_m3_mol,
            )


def test_from_rpt_endpoint_accepts_non_one_cell_id_and_prepare_delegates(monkeypatch):
    from mscc_simulation.mscc_engine import JouleMj1MSCCEngine

    ep, state, handoff = _endpoint_engine()
    bad_prov = dict(ep._state_provenance)
    bad_prov["cell_id"] = 0
    with pytest.raises(ValueError, match="cell_id"):
        JouleMj1MSCCEngine.from_rpt_endpoint(
            native_state=state,
            boundary=ep.boundary,
            mechanical_lam_increment_mol=ep.mechanical_lam_increment_mol,
            pending_handoff=handoff,
            zero_anchor_discharge_capacity_ah=ep._zero_anchor_discharge_capacity_ah,
            model_time_s=ep._model_time_s,
            state_provenance=bad_prov,
            candidate=ep.candidate,
            solver_factory=ep.solver_factory,
            var_pts=ep.var_pts,
            amount_tolerance_mol=ep.amount_tolerance_mol,
            volume_tolerance_m3=ep.volume_tolerance_m3,
            ec_partial_molar_volume_m3_mol=ep.ec_partial_molar_volume_m3_mol,
        )

    prov_cell8 = dict(ep._state_provenance)
    prov_cell8["cell_id"] = 8
    prov_cell8["rpt_cycle"] = 200
    prov_cell8["completed_event"] = "rpt200_two_mode_protocol_complete"
    engine = JouleMj1MSCCEngine.from_rpt_endpoint(
        native_state=state,
        boundary=ep.boundary,
        mechanical_lam_increment_mol=ep.mechanical_lam_increment_mol,
        pending_handoff=handoff,
        zero_anchor_discharge_capacity_ah=ep._zero_anchor_discharge_capacity_ah,
        model_time_s=ep._model_time_s,
        state_provenance=prov_cell8,
        candidate=ep.candidate,
        solver_factory=ep.solver_factory,
        var_pts=ep.var_pts,
        amount_tolerance_mol=ep.amount_tolerance_mol,
        volume_tolerance_m3=ep.volume_tolerance_m3,
        ec_partial_molar_volume_m3_mol=ep.ec_partial_molar_volume_m3_mol,
    )
    assert engine.input_source["cell_id"] == 8
    assert engine.input_source["rpt_cycle"] == 200
    assert getattr(engine, "_preparation_mode", None) == "endpoint_0p5c"

    called = {"count": 0}
    sentinel = object()

    def _spy_endpoint_prep(self):
        called["count"] += 1
        return sentinel

    monkeypatch.setattr(JouleMj1MSCCEngine, "prepare_from_rpt_endpoint", _spy_endpoint_prep)
    assert engine.prepare() is sentinel
    assert called["count"] == 1


def test_run_segment_merged_batch_deduplicates_ledger_and_propagates_cell_id(monkeypatch):
    import copy
    import dataclasses
    import mscc_simulation.mscc_engine as mscc_mod
    from mscc_simulation.mscc_engine import JouleMj1MSCCEngine

    ep, state, handoff = _endpoint_engine()
    prov_cell8 = dict(ep._state_provenance)
    prov_cell8["cell_id"] = 8
    prov_cell8["rpt_cycle"] = 200
    prov_cell8["completed_event"] = "rpt200_two_mode_protocol_complete"
    engine = JouleMj1MSCCEngine.from_rpt_endpoint(
        native_state=state,
        boundary=ep.boundary,
        mechanical_lam_increment_mol=ep.mechanical_lam_increment_mol,
        pending_handoff=handoff,
        zero_anchor_discharge_capacity_ah=ep._zero_anchor_discharge_capacity_ah,
        model_time_s=ep._model_time_s,
        state_provenance=prov_cell8,
        candidate=ep.candidate,
        solver_factory=ep.solver_factory,
        var_pts=ep.var_pts,
        amount_tolerance_mol=ep.amount_tolerance_mol,
        volume_tolerance_m3=ep.volume_tolerance_m3,
        ec_partial_molar_volume_m3_mol=ep.ec_partial_molar_volume_m3_mol,
    )
    engine.amount_tolerance_mol = 1e-4

    captured_provenances = []

    class _DummyForward:
        def __init__(self, *args, **kwargs):
            self.args = args
            self.kwargs = kwargs

        def _wire_explicit_dead_lithium_state(self):
            return None

        def _run(self, **kwargs):
            captured_provenances.append(
                {
                    "source_provenance": copy.deepcopy(kwargs.get("starting_state_provenance")),
                    "completion_provenance": copy.deepcopy(kwargs.get("completion_provenance")),
                }
            )
            return {
                "status": "completed",
                "failure_message": None,
                "solver_error_event": None,
                "continuation_solution": state,
                "continuation_state_provenance": dict(kwargs["completion_provenance"]),
                "step_results": [
                    {
                        "phase": "cc_stage_1_to_4p2v",
                        "termination_kind": "event",
                        "termination_event_name": "upper_voltage_cutoff_v",
                        "start_time_s": 0.0,
                        "end_time_s": 100.0,
                        "discharge_capacity_ah": [-0.35, -0.70],
                        "terminal_voltage_v": [3.8, 4.2],
                        "current_a": [1.75, 1.75],
                    },
                    {
                        "phase": "cv_4p2v",
                        "termination_kind": "event",
                        "termination_event_name": "cv_cutoff_current_a",
                        "start_time_s": 100.0,
                        "end_time_s": 300.0,
                        "discharge_capacity_ah": [-0.70, -2.45],
                        "terminal_voltage_v": [4.2, 4.2],
                        "current_a": [1.75, 0.175],
                    },
                ][: len(kwargs["specs"])],
            }

    import mscc_simulation.wetted_domain_forward as wetted_mod

    @dataclasses.dataclass
    class _DummySolidTransfer:
        wetted: object = dataclasses.field(
            default_factory=lambda: wetted_mod.SolidLithiumInventory(
                negative_particles_mol=0.1,
                positive_particles_mol=0.1,
                planar_sei_mol=0.0,
                crack_sei_mol=0.0,
                plated_mol=0.0,
                dead_mol=0.0,
            )
        )

    @dataclasses.dataclass
    class _DummyBoundaryUpdate:
        accepted: bool = True
        state: object = ep.boundary
        solid_transfer: object = dataclasses.field(default_factory=_DummySolidTransfer)
        source_dfn_end_liquid_lithium_mol: float = float(ep.boundary.local.jelly_roll_lithium_mol)
        target_mixed_liquid_lithium_mol: float = float(ep.boundary.local.jelly_roll_lithium_mol)
        dryout_triggered: bool = False
        accessible_fraction: float = 1.0
        rejection_reasons: tuple = ()

    def _fake_coupled_cycle(*args, **kwargs):
        forward = kwargs["forward_call"]()
        return {
            "status": "completed",
            "dryout_observables": {
                "accessible_fraction": 1.0,
                "accessible_pore_volume_m3": float(ep.boundary.local.pore_volume_m3),
                "electrolyte_lithium_mol": float(ep.boundary.local.jelly_roll_lithium_mol),
                "end_accessible_electrolyte_lithium_mol": float(ep.boundary.local.jelly_roll_lithium_mol),
                "end_accessible_pore_volume_m3": float(ep.boundary.local.pore_volume_m3),
                "loss_increments_mol": {},
                "lithium_balance_diagnostics_mol": {
                    "inventory_vs_side_reactions_plus_lam_residual": 8e-5,
                },
                "end_solid_lithium_mol": {
                    "negative_particles_mol": 0.1,
                    "positive_particles_mol": 0.1,
                    "planar_sei_mol": 0.0,
                    "crack_sei_mol": 0.0,
                    "plated_mol": 0.0,
                    "dead_mol": 0.0,
                },
            },
            "boundary_update": _DummyBoundaryUpdate(),
            "final_boundary": ep.boundary,
            "final_handoff": handoff,
            "mechanical_lam_increment_mol": 0.0,
            "whole_cell_lithium_balance_residual_mol": 8e-5,
            "forward": forward,
        }

    monkeypatch.setattr(mscc_mod, "_MSCCWettedDomainForward", _DummyForward)
    monkeypatch.setattr(wetted_mod, "_run_coupled_boundary_cycle", _fake_coupled_cycle)

    voltage_spec = {
        "phase": "cc_stage_1_to_4p2v",
        "step_text": "Charge at 0.5C until 4.2 V",
        "termination_event": "upper_voltage_cutoff_v",
    }
    cv_spec = {
        "phase": "cv_4p2v",
        "step_text": "Hold at 4.2 V until 0.175 A",
        "termination_event": "cv_cutoff_current_a",
    }
    segment_result = engine._run_segment(
        specs=[voltage_spec, cv_spec],
        group="mscc_charge",
        reaction_lithium_identity_policy="record",
    )

    assert len(captured_provenances) == 1
    assert captured_provenances[0]["source_provenance"]["cell_id"] == 8
    assert captured_provenances[0]["completion_provenance"]["cell_id"] == 8
    assert segment_result[0] == "completed", segment_result

    traces = engine._call_trajectory
    assert len(traces) == 2
    for key in (
        "dryout_observables",
        "boundary_update",
        "mechanical_lam_increment_mol",
        "whole_cell_lithium_balance_residual_mol",
    ):
        assert key not in traces[0]
        assert key in traces[1]

    residual = mscc_mod.mscc_cycle_lithium_identity_residual_mol(traces)
    assert abs(residual - 8e-5) < 1e-12

    def _failed_coupled_cycle(*args, **kwargs):
        res = _fake_coupled_cycle(*args, **kwargs)
        res["status"] = "cycle_solver_failed"
        res["forward"]["status"] = "solver_failed"
        res["forward"]["failure_message"] = "synthetic_failure"
        return res

    monkeypatch.setattr(wetted_mod, "_run_coupled_boundary_cycle", _failed_coupled_cycle)
    engine._call_trajectory = []
    fail_result = engine._run_segment(
        specs=[voltage_spec, cv_spec],
        group="mscc_charge",
        reaction_lithium_identity_policy="record",
    )
    assert fail_result[0] == "solver_failure"
    assert len(engine._call_trajectory) == 2
    for key in (
        "dryout_observables",
        "boundary_update",
        "mechanical_lam_increment_mol",
        "whole_cell_lithium_balance_residual_mol",
    ):
        assert key not in engine._call_trajectory[0]
        assert key in engine._call_trajectory[1]
    assert abs(mscc_mod.mscc_cycle_lithium_identity_residual_mol(engine._call_trajectory) - 8e-5) < 1e-12

    if dataclasses.is_dataclass(ep.candidate):
        cand8 = dataclasses.replace(
            ep.candidate,
            rpt100_conditioning_state={"cell_id": 8, "rpt_cycle": 200},
        )
    else:
        cand8 = copy.copy(ep.candidate)
        cand8.rpt100_conditioning_state = {"cell_id": 8, "rpt_cycle": 200}
    cand_engine = JouleMj1MSCCEngine.from_candidate(
        candidate=cand8,
        boundary=ep.boundary,
        mechanical_lam_increment_mol=ep.mechanical_lam_increment_mol,
        solver_factory=ep.solver_factory,
        var_pts=ep.var_pts,
        amount_tolerance_mol=ep.amount_tolerance_mol,
        volume_tolerance_m3=ep.volume_tolerance_m3,
        ec_partial_molar_volume_m3_mol=ep.ec_partial_molar_volume_m3_mol,
    )
    assert getattr(cand_engine, "_state_provenance", None) is None
    cand_engine._zero_anchor_discharge_capacity_ah = 3.5
    monkeypatch.setattr(cand_engine, "_handoff", lambda: handoff)
    monkeypatch.setattr(wetted_mod, "_run_coupled_boundary_cycle", _fake_coupled_cycle)
    before_cand_calls = len(captured_provenances)
    cand_res = cand_engine._run_segment(
        specs=[cv_spec],
        group="mscc_charge",
        reaction_lithium_identity_policy="record",
    )
    assert len(captured_provenances) == before_cand_calls + 1, cand_res
    assert cand_res[0] == "completed", cand_res
    assert captured_provenances[-1]["source_provenance"]["cell_id"] == 8
    assert captured_provenances[-1]["source_provenance"]["rpt_cycle"] == 200
    assert captured_provenances[-1]["completion_provenance"]["cell_id"] == 8


def test_run_0p1c_capacity_qv_diagnostic_measures_post_mscc_capacity_without_bumping_cycles(monkeypatch):
    import copy
    import dataclasses
    import math
    import mscc_simulation.wetted_domain_forward as wetted_mod
    from mscc_simulation.mscc_engine import JouleMj1MSCCEngine, SOC_CAPACITY_AH

    ep, state, handoff = _endpoint_engine()
    prov_cell8 = dict(ep._state_provenance)
    prov_cell8["cell_id"] = 8
    prov_cell8["rpt_cycle"] = 200
    prov_cell8["completed_event"] = "rpt200_two_mode_protocol_complete"
    engine = JouleMj1MSCCEngine.from_rpt_endpoint(
        native_state=state,
        boundary=ep.boundary,
        mechanical_lam_increment_mol=ep.mechanical_lam_increment_mol,
        pending_handoff=handoff,
        zero_anchor_discharge_capacity_ah=3.30,
        model_time_s=1000.0,
        state_provenance=prov_cell8,
        candidate=ep.candidate,
        solver_factory=ep.solver_factory,
        var_pts=ep.var_pts,
        amount_tolerance_mol=ep.amount_tolerance_mol,
        volume_tolerance_m3=ep.volume_tolerance_m3,
        ec_partial_molar_volume_m3_mol=ep.ec_partial_molar_volume_m3_mol,
    )
    engine._prepared = True
    engine._cycles_completed = 5
    recorded_calls = []

    class _DiagForward:
        def __init__(self, *args, **kwargs):
            self.kwargs = kwargs

        def _run(self, **kwargs):
            recorded_calls.append(
                {
                    "key": kwargs["key"],
                    "specs": copy.deepcopy(kwargs["specs"]),
                    "completion_phase": kwargs["completion_provenance"]["phase"],
                }
            )
            if kwargs["specs"][0]["direction"] == "charge":
                return {
                    "status": "completed",
                    "failure_message": None,
                    "solver_error_event": None,
                    "continuation_solution": state,
                    "continuation_state_provenance": dict(kwargs["completion_provenance"]),
                    "step_results": [
                        {
                            "phase": kwargs["specs"][0]["phase"],
                            "termination_kind": "VoltageTermination",
                            "termination_event_name": "4.2 V",
                            "start_time_s": 0.0,
                            "end_time_s": 5000.0,
                            "discharge_capacity_ah": [-0.30, -3.10],
                            "terminal_voltage_v": [3.0, 4.2],
                            "current_a": [-0.35, -0.35],
                        },
                        {
                            "phase": kwargs["specs"][1]["phase"],
                            "termination_kind": "CurrentTermination",
                            "termination_event_name": "0.175 A",
                            "start_time_s": 5000.0,
                            "end_time_s": 5400.0,
                            "discharge_capacity_ah": [-3.10, -3.15],
                            "terminal_voltage_v": [4.2, 4.2],
                            "current_a": [-0.35, -0.175],
                        },
                    ],
                }
            return {
                "status": "completed",
                "failure_message": None,
                "solver_error_event": None,
                "continuation_solution": state,
                "continuation_state_provenance": dict(kwargs["completion_provenance"]),
                "step_results": [
                    {
                        "phase": kwargs["specs"][0]["phase"],
                        "termination_kind": "VoltageTermination",
                        "termination_event_name": "2.5 V",
                        "start_time_s": 5400.0,
                        "end_time_s": 36000.0,
                        "discharge_capacity_ah": [0.0, 1.50, 3.00],
                        "terminal_voltage_v": [4.2, 3.65, 2.5],
                        "current_a": [0.35, 0.35, 0.35],
                    },
                    {
                        "phase": kwargs["specs"][1]["phase"],
                        "termination_kind": "CurrentTermination",
                        "termination_event_name": "0.175 A",
                        "start_time_s": 36000.0,
                        "end_time_s": 36600.0,
                        "discharge_capacity_ah": [3.00, 3.10, 3.15],
                        "terminal_voltage_v": [2.5, 2.5, 2.5],
                        "current_a": [0.35, 0.20, 0.175],
                    },
                ],
            }

    @dataclasses.dataclass
    class _Solid:
        wetted: object = dataclasses.field(
            default_factory=lambda: wetted_mod.SolidLithiumInventory(0.1, 0.1, 0.0, 0.0, 0.0, 0.0)
        )

    @dataclasses.dataclass
    class _BoundaryUpdate:
        accepted: bool = True
        state: object = ep.boundary
        solid_transfer: object = dataclasses.field(default_factory=_Solid)
        source_dfn_end_liquid_lithium_mol: float = float(ep.boundary.local.jelly_roll_lithium_mol)
        target_mixed_liquid_lithium_mol: float = float(ep.boundary.local.jelly_roll_lithium_mol)
        dryout_triggered: bool = False
        accessible_fraction: float = 1.0
        rejection_reasons: tuple = ()

    def _coupled(*args, **kwargs):
        assert kwargs["reaction_lithium_identity_policy"] == "record"
        fwd = kwargs["forward_call"]()
        return {
            "status": "completed",
            "dryout_observables": {
                "accessible_fraction": 1.0,
                "accessible_pore_volume_m3": float(ep.boundary.local.pore_volume_m3),
                "loss_increments_mol": {"sei_mol": 1e-6},
            },
            "boundary_update": _BoundaryUpdate(),
            "mechanical_lam_increment_mol": 0.0,
            "whole_cell_lithium_balance_residual_mol": 0.0,
            "forward": fwd,
        }

    import mscc_simulation.mscc_engine as mscc_mod

    monkeypatch.setattr(mscc_mod, "_MSCCWettedDomainForward", _DiagForward)
    monkeypatch.setattr(wetted_mod, "_run_coupled_boundary_cycle", _coupled)
    monkeypatch.setattr(engine, "_handoff", lambda: handoff)

    obs = np.zeros((100, 2), dtype=np.float32)
    diag = engine.run_0p1c_capacity_qv_diagnostic(observation_qv=obs)

    assert diag["status"] == "completed", diag
    assert engine._cycles_completed == 5
    assert [c["completion_phase"] for c in recorded_calls] == [
        "endpoint_0p1c_charge",
        "endpoint_0p1c_discharge",
    ]
    assert [s["c_rate"] for s in recorded_calls[0]["specs"] if "c_rate" in s] == [0.1]
    assert [s["c_rate"] for s in recorded_calls[1]["specs"] if "c_rate" in s] == [0.1]
    assert diag["status"] == "completed"
    assert diag["cycles_completed_at_measurement"] == 5
    assert diag["discharge_capacity_ah"] == pytest.approx(3.15)
    assert diag["nominal_soh"] == pytest.approx(3.15 / SOC_CAPACITY_AH)
    assert diag["soh_vs_anchor"] == pytest.approx(3.15 / 3.30)
    assert np.asarray(diag["qv_summary"]["model_encoded_qv"]).shape == (100, 2)
    assert math.isfinite(diag["qv_summary"]["encoded_qv_rmse"])
    assert diag["source_matched"] is False
    assert diag["parameter_truth_available"] is False
    assert diag["verdict_emitted"] is False


def test_run_0p1c_capacity_qv_diagnostic_reports_charge_termination_failure(monkeypatch):
    import mscc_simulation.mscc_engine as mscc_mod
    from mscc_simulation.mscc_engine import JouleMj1MSCCEngine

    ep, state, handoff = _endpoint_engine()
    engine = JouleMj1MSCCEngine.from_rpt_endpoint(
        native_state=state,
        boundary=ep.boundary,
        mechanical_lam_increment_mol=ep.mechanical_lam_increment_mol,
        pending_handoff=handoff,
        zero_anchor_discharge_capacity_ah=3.30,
        model_time_s=1000.0,
        state_provenance={
            "cell_id": 8,
            "rpt_cycle": 200,
            "completed_event": "rpt200_two_mode_protocol_complete",
            "state_kind": "pybamm_solution",
        },
        candidate=ep.candidate,
        solver_factory=ep.solver_factory,
        var_pts=ep.var_pts,
        amount_tolerance_mol=ep.amount_tolerance_mol,
        volume_tolerance_m3=ep.volume_tolerance_m3,
        ec_partial_molar_volume_m3_mol=ep.ec_partial_molar_volume_m3_mol,
    )
    engine._prepared = True
    engine._cycles_completed = 3

    monkeypatch.setattr(
        engine,
        "_run_segment",
        lambda **kwargs: (
            "completed",
            "named_termination_event_reached",
            [
                {"termination_kind": "VoltageTermination", "start_time_s": 0.0, "end_time_s": 10.0},
                {"termination_kind": "VoltageTermination", "start_time_s": 10.0, "end_time_s": 20.0},
            ],
            None,
            None,
        ),
    )

    diag = engine.run_0p1c_capacity_qv_diagnostic()
    assert diag["status"] == "charge_failed"
    assert diag["terminal_reason"] == "endpoint_0p1c_charge_cv_cutoff_not_reached"
    assert engine._cycles_completed == 3


def test_run_nominal_rpt_and_export_checkpoint_stages_and_persists_only_on_full_completion(
    monkeypatch, tmp_path
):
    import numpy as np
    from mscc_simulation.mscc_engine import JouleMj1MSCCEngine
    from mscc_simulation.endpoint_state import (
        NativeEndpointContext,
        load_endpoint_checkpoint,
    )
    import mscc_simulation.endpoint_initial_state as init_mod

    ep, state, handoff = _endpoint_engine()
    engine = JouleMj1MSCCEngine.from_rpt_endpoint(
        native_state=state,
        boundary=ep.boundary,
        mechanical_lam_increment_mol=ep.mechanical_lam_increment_mol,
        pending_handoff=handoff,
        zero_anchor_discharge_capacity_ah=3.30,
        model_time_s=1000.0,
        state_provenance={
            "cell_id": 8,
            "rpt_cycle": 200,
            "completed_event": "rpt200_two_mode_protocol_complete",
            "state_kind": "pybamm_solution",
        },
        candidate=ep.candidate,
        solver_factory=ep.solver_factory,
        var_pts=ep.var_pts,
        amount_tolerance_mol=ep.amount_tolerance_mol,
        volume_tolerance_m3=ep.volume_tolerance_m3,
        ec_partial_molar_volume_m3_mol=ep.ec_partial_molar_volume_m3_mol,
    )
    engine._prepared = True
    engine._cycles_completed = 100
    engine._state_provenance = {
        "cell_id": 8,
        "completed_cycle": 100,
        "completed_event": "mscc_return_discharge_1c_to_10pct_soc_complete",
        "protocol_code": "MSCC",
        "state_kind": "pybamm_solution",
        "source": "joule_mj1_mscc.JouleMj1MSCCEngine",
    }

    monkeypatch.setattr(
        init_mod,
        "compute_0p1c_qv_summary",
        lambda steps, obs: {
            "status": "completed",
            "model_capacity_ah": 3.08,
            "encoded_qv_rmse": 0.015,
            "model_encoded_qv": [[0.0, 1.0]] * 100,
            "observed_encoded_qv": None,
            "passes_curve_criteria": False,
            "note": "diagnostic_not_acceptance",
        },
    )

    rpt_calls = []

    def fake_run_nominal_rpt(**kwargs):
        rpt_calls.append(kwargs)
        cb = kwargs["on_full_charge_state"]
        cb({
            "rpt_cycle": 300,
            "cell_id": 8,
            "batch": {"rpt_cycle": 300, "cell_id": 8, "batch_index": 17, "kind": "full_charge", "mode_c_rate": 0.1},
            "solution": {"mock_solution": "rpt300_full_charge"},
            "boundary": ep.boundary,
            "handoff": handoff,
            "mechanical_lam_increment_mol": ep.mechanical_lam_increment_mol + 1e-8,
            "provenance": {
                "cell_id": 8,
                "rpt_cycle": 300,
                "completed_event": "rpt300_full_charge_after_soc_pulses",
                "state_kind": "pybamm_solution",
                "upstream_protocol_mode": "mscc_interval",
                "incoming_protocol_code": "MSCC",
                "source": "joule_mj1_7d_forward.run_rpt_batch",
            },
            "model_time_s": 5000.0,
            "seven_d_log10_values": tuple(float(v) for v in ep.log10_7d_parameters),
            "sei_reference_thickness_m": float(
                ep.parameter_values.get("Initial SEI thickness [m]", 5e-9)
            ),
        })
        assert not (tmp_path / "rpt300_ckpt" / "endpoint_checkpoint.json").exists()
        return {
            "status": "completed",
            "full_rpt_protocol_complete": True,
            "completed_model_time_s": 12000.0,
            "continuation_solution": state,
            "final_boundary": ep.boundary,
            "final_handoff": handoff,
            "mechanical_lam_increment_mol": ep.mechanical_lam_increment_mol + 2e-8,
            "continuation_state_provenance": {
                "cell_id": 8,
                "rpt_cycle": 300,
                "completed_event": "rpt300_two_mode_protocol_complete",
                "state_kind": "pybamm_solution",
                "upstream_protocol_mode": "mscc_interval",
                "incoming_protocol_code": "MSCC",
            },
            "capacity_observation_record": {"forward": {"step_results": [{"dummy": True}]}},
            "pulse_diagnostics": [{"soc_index": 1, "mode_c_rate": 0.1}],
        }

    import mscc_simulation.rpt_protocol as rpt_mod
    monkeypatch.setattr(rpt_mod, "run_nominal_rpt", fake_run_nominal_rpt)

    out = engine.run_nominal_rpt_and_export_checkpoint(
        rpt_cycle=300,
        reference={"cell_id": 8, "protocol_code": "DMMHD", "reference_id": "cell_8_fresh_first_logged_voltage"},
        method_contract={"reference_rule": "fresh_first_logged_row_per_charge_mode"},
        checkpoint_dir=tmp_path / "rpt300_ckpt",
        observation_qv=np.zeros((100, 2), dtype=np.float32),
    )

    assert len(rpt_calls) == 1
    assert rpt_calls[0]["incoming_protocol_mode"] == "mscc_interval"
    assert rpt_calls[0]["anchor_at_0p1c_discharge"] is False
    assert out["status"] == "completed"
    assert out["full_rpt_protocol_complete"] is True
    assert out["checkpoint_exported"] is True
    assert out["model_time_s"] == pytest.approx(13000.0)
    assert out["discharge_capacity_ah"] == pytest.approx(3.08)
    assert out["soh_vs_anchor"] == pytest.approx(3.08 / 3.30)
    assert out["source_matched"] is False
    assert out["parameter_truth_available"] is False
    assert out["verdict_emitted"] is False
    assert engine._terminal is True

    ckpt = load_endpoint_checkpoint(tmp_path / "rpt300_ckpt" / "endpoint_checkpoint.json")
    ctx = NativeEndpointContext.from_rpt_checkpoint(ckpt)
    assert ctx.cell_id == 8
    assert ctx.rpt_cycle == 300
    assert ctx.source_phase == "rpt300_full_charge_after_soc_pulses"
    assert ctx.model_time_s == pytest.approx(6000.0)
    assert ctx.source_state_provenance["upstream_protocol_mode"] == "mscc_interval"


def test_run_0p1c_nominal_rpt_capacity_measurement_is_partial_and_has_no_checkpoint(
    monkeypatch,
):
    import numpy as np
    from mscc_simulation.mscc_engine import JouleMj1MSCCEngine
    import mscc_simulation.endpoint_initial_state as init_mod
    import mscc_simulation.rpt_protocol as rpt_mod

    ep, state, handoff = _endpoint_engine()
    engine = JouleMj1MSCCEngine.from_rpt_endpoint(
        native_state=state,
        boundary=ep.boundary,
        mechanical_lam_increment_mol=ep.mechanical_lam_increment_mol,
        pending_handoff=handoff,
        zero_anchor_discharge_capacity_ah=3.30,
        model_time_s=1000.0,
        state_provenance={
            "cell_id": 8,
            "rpt_cycle": 200,
            "completed_event": "rpt200_two_mode_protocol_complete",
            "state_kind": "pybamm_solution",
        },
        candidate=ep.candidate,
        solver_factory=ep.solver_factory,
        var_pts=ep.var_pts,
        amount_tolerance_mol=ep.amount_tolerance_mol,
        volume_tolerance_m3=ep.volume_tolerance_m3,
        ec_partial_molar_volume_m3_mol=ep.ec_partial_molar_volume_m3_mol,
    )
    engine._prepared = True
    engine._state_provenance = {
        "cell_id": 8,
        "completed_cycle": 0,
        "completed_event": "mscc_prepared_at_10pct_soc",
        "protocol_code": "MSCC",
        "state_kind": "pybamm_solution",
    }

    monkeypatch.setattr(
        init_mod,
        "compute_0p1c_qv_summary",
        lambda steps, obs: {"status": "completed", "model_capacity_ah": 3.12},
    )

    calls = []

    def fake_run_nominal_rpt(**kwargs):
        calls.append(kwargs)
        assert kwargs["mode_c_rates"] == (0.1,)
        assert kwargs["on_full_charge_state"] is None
        return {
            "status": "completed",
            "full_rpt_protocol_complete": False,
            "completed_model_time_s": 120.0,
            "continuation_solution": state,
            "final_boundary": ep.boundary,
            "final_handoff": handoff,
            "mechanical_lam_increment_mol": ep.mechanical_lam_increment_mol,
            "continuation_state_provenance": {
                "cell_id": 8,
                "rpt_cycle": 300,
                "completed_event": "rpt300_partial_mode_protocol_complete",
                "state_kind": "pybamm_solution",
            },
            "capacity_observation_record": {
                "forward": {"step_results": [{"dummy": True}]}
            },
            "pulse_diagnostics": [],
        }

    monkeypatch.setattr(rpt_mod, "run_nominal_rpt", fake_run_nominal_rpt)
    out = engine.run_0p1c_nominal_rpt_capacity_measurement(
        rpt_cycle=300,
        reference={"cell_id": 8, "protocol_code": "MSCC", "reference_id": "r"},
        observation_qv=np.zeros((100, 2), dtype=np.float32),
    )

    assert len(calls) == 1
    assert out["status"] == "completed"
    assert out["full_nominal_rpt_complete"] is False
    assert out["checkpoint_exported"] is False
    assert out["discharge_capacity_ah"] == pytest.approx(3.12)
    assert engine._terminal is True


def test_run_nominal_rpt_and_export_checkpoint_does_not_persist_partial_rpt_failure(
    monkeypatch, tmp_path
):
    from mscc_simulation.mscc_engine import JouleMj1MSCCEngine
    import mscc_simulation.rpt_protocol as rpt_mod

    ep, state, handoff = _endpoint_engine()
    engine = JouleMj1MSCCEngine.from_rpt_endpoint(
        native_state=state,
        boundary=ep.boundary,
        mechanical_lam_increment_mol=ep.mechanical_lam_increment_mol,
        pending_handoff=handoff,
        zero_anchor_discharge_capacity_ah=3.30,
        model_time_s=1000.0,
        state_provenance={
            "cell_id": 8,
            "rpt_cycle": 200,
            "completed_event": "rpt200_two_mode_protocol_complete",
            "state_kind": "pybamm_solution",
        },
        candidate=ep.candidate,
        solver_factory=ep.solver_factory,
        var_pts=ep.var_pts,
        amount_tolerance_mol=ep.amount_tolerance_mol,
        volume_tolerance_m3=ep.volume_tolerance_m3,
        ec_partial_molar_volume_m3_mol=ep.ec_partial_molar_volume_m3_mol,
    )
    engine._prepared = True
    engine._cycles_completed = 100
    engine._state_provenance = {
        "cell_id": 8,
        "completed_cycle": 100,
        "completed_event": "mscc_return_discharge_1c_to_10pct_soc_complete",
        "protocol_code": "MSCC",
        "state_kind": "pybamm_solution",
        "source": "joule_mj1_mscc.JouleMj1MSCCEngine",
    }

    def fail_mid_rpt(**kwargs):
        kwargs["on_full_charge_state"]({
            "rpt_cycle": 300,
            "cell_id": 8,
            "batch": {"rpt_cycle": 300, "cell_id": 8, "batch_index": 17, "kind": "full_charge", "mode_c_rate": 0.1},
            "solution": state,
            "boundary": ep.boundary,
            "handoff": handoff,
            "mechanical_lam_increment_mol": 0.0,
            "provenance": {"completed_event": "rpt300_full_charge_after_soc_pulses", "state_kind": "pybamm_solution"},
            "model_time_s": 5000.0,
            "seven_d_log10_values": tuple(float(v) for v in ep.log10_7d_parameters),
            "sei_reference_thickness_m": float(
                ep.parameter_values.get("Initial SEI thickness [m]", 5e-9)
            ),
        })
        return {
            "status": "cycle_solver_failed",
            "full_rpt_protocol_complete": False,
            "failure_message": "batch 22 failed",
            "completed_model_time_s": 6000.0,
        }

    monkeypatch.setattr(rpt_mod, "run_nominal_rpt", fail_mid_rpt)
    out = engine.run_nominal_rpt_and_export_checkpoint(
        rpt_cycle=300,
        reference={"cell_id": 8, "protocol_code": "DMMHD", "reference_id": "cell_8_fresh_first_logged_voltage"},
        method_contract={"reference_rule": "fresh_first_logged_row_per_charge_mode"},
        checkpoint_dir=tmp_path / "rpt300_ckpt_failed",
    )
    assert out["status"] == "cycle_solver_failed"
    assert out["full_rpt_protocol_complete"] is False
    assert out["checkpoint_exported"] is False
    assert out["checkpoint_path"] is None
    assert not (tmp_path / "rpt300_ckpt_failed" / "endpoint_checkpoint.json").exists()
