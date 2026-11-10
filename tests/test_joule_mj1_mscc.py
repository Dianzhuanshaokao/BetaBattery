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
    protocol_current_a,
    soc_fraction_from_discharge_capacity,
    validate_mscc_action,
)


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


def test_protocol_contract_records_the_fixed_mscc_endpoints():
    from degradation.joule_mj1_mscc import MSCC_PROTOCOL

    assert MSCC_PROTOCOL["nominal_capacity_ah"] == 3.5
    assert MSCC_PROTOCOL["temperature_k"] == 298.15
    assert MSCC_PROTOCOL["charge"]["stage_targets_soc_fraction"] == (0.2, 0.4, 0.6, 0.8)
    assert MSCC_PROTOCOL["charge"]["maximum_soc_fraction"] == 0.9
    assert MSCC_PROTOCOL["return_discharge"] == {
        "c_rate": 1.0,
        "target_soc_fraction": 0.1,
    }

