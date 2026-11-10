from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest

from degradation.joule_mj1_mscc import (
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
    from degradation.joule_mj1_mscc import JouleMj1MSCCEngine
    from degradation.joule_mj1_dryout_bridge import DryoutBoundary
    from degradation.joule_mj1_wetted_domain import SolidLithiumInventory
    from degradation.joule_mj1_wetted_domain_boundary import AccessibleDomainBoundary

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

    from degradation.joule_mj1_mscc import _MSCCWettedDomainForward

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

    from degradation.joule_mj1_mscc import _MSCCWettedDomainForward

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
    from degradation.joule_mj1_mscc import JouleMj1MSCCEngine
    from degradation.joule_mj1_dryout_bridge import DryoutBoundary
    from degradation.joule_mj1_wetted_domain import SolidLithiumInventory
    from degradation.joule_mj1_wetted_domain_boundary import AccessibleDomainBoundary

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
    from degradation.joule_mj1_mscc import JouleMj1MSCCEngine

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
    from degradation.joule_mj1_mscc import JouleMj1MSCCEngine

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
    from degradation.joule_mj1_mscc import MSCC_PROTOCOL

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
    from degradation.joule_mj1_dryout_bridge import DryoutBoundary
    from degradation.joule_mj1_wetted_domain import SolidLithiumInventory
    from degradation.joule_mj1_wetted_domain_boundary import AccessibleDomainBoundary
    from degradation.joule_mj1_mscc import JouleMj1MSCCEngine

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
