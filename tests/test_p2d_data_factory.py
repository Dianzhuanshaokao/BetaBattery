import numpy as np
import pytest

from lifecycle.contracts import LifecycleAction, LifecycleState
from degradation.data_factory import (
    build_mscc_protocol_steps,
    simulate_single_charge_transition,
    TransitionDatasetFactory,
)


def test_build_mscc_protocol_steps():
    action = LifecycleAction(c_rate_1=1.5, c_rate_2=1.0, c_rate_3=0.5)
    steps = build_mscc_protocol_steps(
        action=action,
        soc_intervals=[0.4, 0.3, 0.3],
        v_upper=4.2,
        capacity_ah=0.74,
    )
    assert len(steps) == 4
    assert "Charge at 1.5C" in steps[0]
    assert "until 4.2V" in steps[0]
    assert "Charge at 1C" in steps[1]
    assert "Charge at 0.5C" in steps[2]
    assert "Hold at 4.2V until" in steps[3]


def test_simulate_single_charge_transition_mock():
    state = LifecycleState(soh=98.0, resistance_ohm=0.032, temperature_k=298.15, throughput_ah=50.0)
    action = LifecycleAction(c_rate_1=1.8, c_rate_2=1.2, c_rate_3=0.6)

    sample = simulate_single_charge_transition(
        state=state,
        action=action,
        use_mock=True,
        nominal_capacity_ah=0.74,
    )

    assert sample.state.soh == 98.0
    assert sample.next_state.soh < 98.0
    assert sample.action.c_rate_1 == 1.8
    assert sample.risks.life_damage > 0.0
    assert sample.diagnostics["charging_time_hours"] > 0.0
    assert sample.diagnostics["t_max_k"] >= 298.15


def test_transition_dataset_factory_batch_sampling():
    factory = TransitionDatasetFactory(nominal_capacity_ah=0.74, use_mock=True)
    states = [
        LifecycleState(soh=100.0, resistance_ohm=0.03, temperature_k=298.15, throughput_ah=0.0),
        LifecycleState(soh=90.0, resistance_ohm=0.04, temperature_k=301.15, throughput_ah=200.0),
    ]
    actions = [
        LifecycleAction(1.5, 1.0, 0.5),
        LifecycleAction(1.2, 0.8, 0.4),
    ]

    dataset = factory.generate_grid(states=states, actions=actions)
    assert len(dataset) == 4

    arrays = factory.dataset_to_arrays(dataset)
    assert arrays["states"].shape == (4, 10)
    assert arrays["actions"].shape == (4, 3)
    assert arrays["next_states"].shape == (4, 10)
    assert arrays["risks"].shape == (4, 3)
