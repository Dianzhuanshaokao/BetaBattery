import numpy as np
import pytest

from lifecycle.contracts import LifecycleAction, LifecycleState
from degradation.data_factory import (
    build_mscc_protocol_steps,
    extract_required_solution_signal,
    simulate_single_charge_transition,
    TransitionDatasetFactory,
)


class _FakeSignal:
    def __init__(self, entries):
        self.entries = np.asarray(entries, dtype=float)


class _FakeSolution:
    def __init__(self, signals):
        self.signals = signals

    def __getitem__(self, name):
        if name not in self.signals:
            raise KeyError(name)
        return _FakeSignal(self.signals[name])


def test_extract_required_solution_signal_uses_negative_plating_overpotential():
    solution = _FakeSolution({"Negative electrode lithium plating reaction overpotential [V]": [0.01, -0.02, 0.005]})
    values = extract_required_solution_signal(
        solution,
        ("Negative electrode lithium plating reaction overpotential [V]",),
        label="plating overpotential",
    )
    assert np.array_equal(values, np.array([0.01, -0.02, 0.005]))


def test_extract_required_solution_signal_fails_without_physics_variable():
    solution = _FakeSolution({"Terminal voltage [V]": [4.0, 4.2]})
    with pytest.raises(RuntimeError, match="plating overpotential"):
        extract_required_solution_signal(
            solution,
            ("Negative electrode lithium plating reaction overpotential [V]",),
            label="plating overpotential",
        )


def test_build_mscc_protocol_steps():
    action = LifecycleAction(c_rate_1=1.5, c_rate_2=1.0, c_rate_3=0.8, c_rate_4=0.5)
    steps = build_mscc_protocol_steps(
        action=action,
        soc_intervals=[0.2, 0.2, 0.2, 0.2],
        v_upper=4.2,
        capacity_ah=0.74,
    )
    assert len(steps) == 6
    assert "Charge at 1.5C" in steps[0]
    assert "until 4.2V" in steps[0]
    assert "Charge at 1C" in steps[1]
    assert "Charge at 0.8C" in steps[2]
    assert "Charge at 0.5C" in steps[3]
    assert "Charge at 0.5C until 4.2V" in steps[4]
    assert "Hold at 4.2V until 0.15A" in steps[5]


def test_simulate_single_charge_transition_mock_raises_error():
    state = LifecycleState(soh=98.0, resistance_ohm=0.032, temperature_k=298.15, throughput_ah=50.0)
    action = LifecycleAction(c_rate_1=1.8, c_rate_2=1.2, c_rate_3=0.6, c_rate_4=0.5)

    with pytest.raises(RuntimeError, match="Empirical mock solver has been removed"):
        simulate_single_charge_transition(
            state=state,
            action=action,
            use_mock=True,
            nominal_capacity_ah=0.74,
        )


def test_simulate_single_charge_transition_forwards_ambient_temperature(monkeypatch):
    import degradation.data_factory as data_factory

    captured = {}

    def fake_simulator(**kwargs):
        captured.update(kwargs)
        return "sentinel"

    monkeypatch.setattr(data_factory, "_simulate_with_pybamm", fake_simulator)
    state = LifecycleState(soh=90.0, resistance_ohm=0.04, temperature_k=283.15, throughput_ah=185.0)
    action = LifecycleAction(1.5, 1.0, 0.8, 0.5)

    result = simulate_single_charge_transition(
        state=state,
        action=action,
        use_mock=False,
        ambient_temperature_k=283.15,
    )

    assert result == "sentinel"
    assert captured["ambient_temperature_k"] == 283.15


def test_transition_dataset_factory_batch_sampling():
    factory = TransitionDatasetFactory(nominal_capacity_ah=0.74, use_mock=False)
    states = [
        LifecycleState(soh=98.0, resistance_ohm=0.03, temperature_k=298.15, throughput_ah=0.0),
    ]
    actions = [
        LifecycleAction(1.5, 1.0, 0.8, 0.5),
    ]

    dataset = factory.generate_grid(states=states, actions=actions)
    assert len(dataset) == 1

    arrays = factory.dataset_to_arrays(dataset)
    assert arrays["states"].shape == (1, 10)
    assert arrays["actions"].shape == (1, 4)
    assert arrays["next_states"].shape == (1, 10)
    assert arrays["risks"].shape == (1, 3)


def test_simulate_single_charge_transition_pybamm_physics():
    state = LifecycleState(
        soh=95.0,
        resistance_ohm=0.035,
        temperature_k=298.15,
        throughput_ah=100.0,
        lli_pct=5.0,
        lam_ne_pct=3.0,
        lam_pe_pct=2.0,
    )
    action = LifecycleAction(c_rate_1=1.5, c_rate_2=1.0, c_rate_3=0.5, c_rate_4=0.4)

    sample = simulate_single_charge_transition(
        state=state,
        action=action,
        use_mock=False,
        nominal_capacity_ah=0.74,
    )

    assert sample.state.soh == 95.0
    assert sample.next_state.soh < 95.0
    assert sample.next_state.soh > 94.0
    assert sample.action.c_rate_1 == 1.5
    assert sample.diagnostics["charging_time_hours"] > 0.0
    assert sample.diagnostics["t_max_k"] >= 298.15
    assert sample.priv_obs is not None
    assert "eta_plating" in sample.priv_obs
    assert "delta_l_sei" in sample.priv_obs
    assert sample.priv_obs["delta_l_sei"] > 0.0
