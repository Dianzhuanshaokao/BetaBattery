from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from rl.joule_mj1_mscc_env import JouleMj1MSCCEnv


OBSERVATION_UNITS = {
    "soc_fraction": "1",
    "terminal_voltage_v": "V",
    "current_a": "A",
    "model_time_s": "s",
    "temperature_k": "K",
}


def make_observation(*, soc=0.1, voltage=3.5, current=1.75, time=100.0, temperature=298.15,
                     mask=None, omit=()):
    values = {
        "soc_fraction": soc,
        "terminal_voltage_v": voltage,
        "current_a": current,
        "model_time_s": time,
        "temperature_k": temperature,
    }
    units = {key: value for key, value in OBSERVATION_UNITS.items() if key not in omit}
    values = {key: value for key, value in values.items() if key not in omit}
    return SimpleNamespace(
        value=values,
        mask={key: True for key in values} if mask is None else mask,
        units=units,
    )


def make_result(
    *,
    status="completed",
    observation=None,
    terminal_reason=None,
    charge_time_s=3600.0,
    degradation=None,
    violations=None,
    traceback=None,
    trajectory=None,
):
    return SimpleNamespace(
        status=status,
        terminal_reason=terminal_reason,
        observation=make_observation() if observation is None else observation,
        trajectory=[{"time_s": 100.0}] if trajectory is None else trajectory,
        charge_time_s=charge_time_s,
        degradation={"lli_mol": 1e-6} if degradation is None else degradation,
        violations={"over_voltage": False} if violations is None else violations,
        traceback=traceback,
    )


class FakeEngine:
    """Interface fixture only; it does not model battery physics."""

    def __init__(self, *, prepare_result=None, cycle_results=None, state=0):
        self.prepare_result = make_result() if prepare_result is None else prepare_result
        self.cycle_results = [] if cycle_results is None else list(cycle_results)
        self.state = state
        self.prepare_calls = 0
        self.fork_calls = 0
        self.actions = []
        self.run_exception = None

    def prepare(self):
        self.prepare_calls += 1
        return self.prepare_result

    def fork(self):
        self.fork_calls += 1
        branch = FakeEngine(
            prepare_result=self.prepare_result,
            cycle_results=self.cycle_results,
            state=self.state,
        )
        branch.actions = list(self.actions)
        branch.run_exception = self.run_exception
        return branch

    def run_cycle(self, action):
        if self.run_exception is not None:
            raise self.run_exception
        self.actions.append(np.asarray(action, dtype=np.float32).copy())
        if self.cycle_results:
            result = self.cycle_results.pop(0)
        else:
            result = make_result(
                observation=make_observation(
                    soc=0.1,
                    voltage=3.2,
                    current=-3.5,
                    time=1000.0 + self.state,
                ),
                trajectory=[{"time_s": 1000.0 + self.state}],
            )
        self.state += 1
        return result


def test_reset_exposes_only_five_physical_scalars_and_valid_gym_observation():
    engine = FakeEngine()
    env = JouleMj1MSCCEnv(engine=engine)

    observation, info = env.reset(seed=13)

    assert set(observation) == set(OBSERVATION_UNITS)
    assert all(np.asarray(value).shape == () for value in observation.values())
    assert all(np.asarray(value).dtype == np.float32 for value in observation.values())
    assert env.observation_space.contains(observation)
    assert info["reward_enabled"] is False
    assert info["observation_units"] == OBSERVATION_UNITS
    assert info["preparation_result"] is info["engine_result"]
    assert engine.prepare_calls == 1
    assert observation["soc_fraction"] == np.float32(0.1)
    assert observation["temperature_k"] == np.float32(298.15)
    observation["soc_fraction"][...] = np.float32(0.9)
    assert env.last_observation["soc_fraction"] == np.float32(0.1)


def test_reset_seed_reinitializes_gymnasium_rng():
    env = JouleMj1MSCCEnv(engine=FakeEngine())

    env.reset(seed=81)
    first = int(env.np_random.integers(0, 100000))
    env.reset(seed=81)
    second = int(env.np_random.integers(0, 100000))

    assert first == second


def test_action_contract_and_cycle_outputs_keep_raw_engine_evidence():
    result = make_result(
        charge_time_s=4123.5,
        degradation={"lli_mol": 2e-6, "soh_fraction": 0.997},
        violations={"over_voltage": False, "negative_electrode_potential": False},
        trajectory=[{"time_s": 101.0}, {"time_s": 4124.5}],
    )
    engine = FakeEngine(cycle_results=[result])
    env = JouleMj1MSCCEnv(engine=engine)
    env.reset(seed=2)

    action = np.asarray([1.0, 1.5, 1.0, 0.75], dtype=np.float32)
    assert env.action_space.shape == (4,)
    assert env.action_space.dtype == np.float32
    np.testing.assert_array_equal(env.action_space.low, [0.5, 0.5, 0.5, 0.5])
    np.testing.assert_array_equal(env.action_space.high, [2.0, 2.0, 1.5, 1.0])

    observation, reward, terminated, truncated, info = env.step(action)

    assert env.observation_space.contains(observation)
    assert reward == 0.0
    assert terminated is False
    assert truncated is False
    assert info["reward_enabled"] is False
    assert info["charge_time_s"] == 4123.5
    assert info["degradation"] == {"lli_mol": 2e-6, "soh_fraction": 0.997}
    assert info["violations"] == {
        "over_voltage": False,
        "negative_electrode_potential": False,
    }
    assert info["trajectory"] == [{"time_s": 101.0}, {"time_s": 4124.5}]
    np.testing.assert_array_equal(engine.actions, [])


def test_reset_forks_same_prepared_master_and_replays_independent_actions():
    engine = FakeEngine()
    env = JouleMj1MSCCEnv(engine=engine)

    env.reset(seed=3)
    first_observation, _, _, _, _ = env.step(
        np.asarray([0.5, 0.5, 0.5, 0.5], dtype=np.float32)
    )
    env.reset(seed=4)
    second_observation, _, terminated, truncated, info = env.step(
        np.asarray([2.0, 2.0, 1.5, 1.0], dtype=np.float32)
    )

    assert engine.prepare_calls == 1
    assert engine.fork_calls >= 2
    assert terminated is False
    assert truncated is False
    assert info["cycle_index"] == 1
    assert first_observation["model_time_s"] == second_observation["model_time_s"]


def test_engine_factory_is_called_once_across_episode_resets():
    engine = FakeEngine()
    factory_calls = []

    def factory():
        factory_calls.append(True)
        return engine

    env = JouleMj1MSCCEnv(engine_factory=factory)
    env.reset(seed=5)
    env.reset(seed=6)

    assert factory_calls == [True]
    assert engine.prepare_calls == 1


def test_protocol_infeasible_is_terminated_and_reports_real_event():
    terminal = make_observation(soc=0.75, voltage=4.2, current=2.0, time=2000.0)
    result = make_result(
        status="protocol_infeasible",
        terminal_reason="voltage_limit_before_80_percent",
        observation=terminal,
        violations={"early_voltage_limit": True},
    )
    env = JouleMj1MSCCEnv(engine=FakeEngine(cycle_results=[result]))
    env.reset(seed=7)

    observation, reward, terminated, truncated, info = env.step(
        np.asarray([2.0, 2.0, 1.5, 1.0], dtype=np.float32)
    )

    assert reward == 0.0
    assert terminated is True
    assert truncated is False
    assert observation["soc_fraction"] == np.float32(0.75)
    assert observation["terminal_voltage_v"] == np.float32(4.2)
    assert info["failure_category"] == "protocol_infeasible"
    assert info["terminal_reason"] == "voltage_limit_before_80_percent"
    assert info["eol_evidence"] is False


def test_solver_failure_is_truncated_and_keeps_last_valid_observation_and_traceback():
    engine = FakeEngine(
        cycle_results=[
            make_result(
                status="solver_failure",
                observation=make_observation(omit=("terminal_voltage_v",)),
                traceback="PyBaMM SolverError: event failed",
            )
        ]
    )
    env = JouleMj1MSCCEnv(engine=engine)
    initial, _ = env.reset(seed=8)

    observation, reward, terminated, truncated, info = env.step(
        np.asarray([1.0, 1.0, 1.0, 1.0], dtype=np.float32)
    )

    assert reward == 0.0
    assert terminated is False
    assert truncated is True
    assert info["failure_category"] == "solver_failure"
    assert info["traceback"] == "PyBaMM SolverError: event failed"
    assert info["observation_error"]
    assert observation == initial
    assert info["eol_evidence"] is False

    reset_observation, reset_info = env.reset(seed=15)
    assert reset_observation == initial
    assert reset_info["status"] == "completed"
    assert engine.prepare_calls == 1


def test_completed_cycle_with_missing_required_observation_truncates_at_last_valid():
    result = make_result(
        observation=make_observation(omit=("current_a",)),
        trajectory=[{"time_s": 1500.0}],
    )
    env = JouleMj1MSCCEnv(engine=FakeEngine(cycle_results=[result]))
    initial, _ = env.reset(seed=18)

    observation, reward, terminated, truncated, info = env.step(
        np.asarray([1.0, 1.0, 1.0, 1.0], dtype=np.float32)
    )

    assert observation == initial
    assert reward == 0.0
    assert terminated is False
    assert truncated is True
    assert info["failure_category"] == "observation_error"
    assert "current_a" in info["observation_error"]
    assert info["engine_result"] is result


def test_manual_episode_limit_truncates_without_claiming_eol():
    env = JouleMj1MSCCEnv(engine=FakeEngine(), max_episode_steps=1)
    env.reset(seed=9)

    _, _, terminated, truncated, info = env.step(
        np.asarray([0.5, 0.5, 0.5, 0.5], dtype=np.float32)
    )

    assert terminated is False
    assert truncated is True
    assert info["failure_category"] is None
    assert info["truncation_reason"] == "manual_episode_limit"
    assert info["eol_evidence"] is False


def test_invalid_action_is_rejected_without_advancing_engine():
    engine = FakeEngine()
    env = JouleMj1MSCCEnv(engine=engine)
    env.reset(seed=10)
    forks_after_reset = engine.fork_calls

    with pytest.raises(ValueError, match="action"):
        env.step(np.asarray([0.1, 0.5, 0.5, 0.5], dtype=np.float32))

    assert engine.fork_calls == forks_after_reset


def test_failed_preparation_raises_with_failure_context_and_no_fake_state():
    result = make_result(
        status="solver_failure",
        observation=make_observation(omit=("terminal_voltage_v",)),
        traceback="prepare failed at initial event",
    )
    env = JouleMj1MSCCEnv(engine=FakeEngine(prepare_result=result))

    with pytest.raises(RuntimeError, match="solver_failure") as exc_info:
        env.reset(seed=11)

    assert "prepare failed at initial event" in str(exc_info.value)
    assert env.last_observation is None
    assert env.episode_results == ()


def test_prepared_engine_can_be_injected_without_repeating_preparation():
    result = make_result()
    engine = FakeEngine()
    env = JouleMj1MSCCEnv(
        prepared_engine=engine,
        preparation_result=result,
    )

    first_observation, _ = env.reset(seed=1)
    second_observation, _ = env.reset(seed=2)

    assert first_observation == second_observation
    assert engine.prepare_calls == 0


def test_step_after_done_requires_reset():
    result = make_result(status="protocol_infeasible", terminal_reason="early_voltage")
    env = JouleMj1MSCCEnv(engine=FakeEngine(cycle_results=[result]))
    env.reset(seed=12)
    env.step(np.asarray([1.0, 1.0, 1.0, 1.0], dtype=np.float32))

    with pytest.raises(RuntimeError, match="reset"):
        env.step(np.asarray([1.0, 1.0, 1.0, 1.0], dtype=np.float32))


def test_step_exception_is_a_truncated_transition_with_traceback():
    engine = FakeEngine()

    engine.run_exception = RuntimeError("native solver exception")
    env = JouleMj1MSCCEnv(engine=engine)
    env.reset(seed=14)

    observation, reward, terminated, truncated, info = env.step(
        np.asarray([1.0, 1.0, 1.0, 1.0], dtype=np.float32)
    )

    assert reward == 0.0
    assert terminated is False
    assert truncated is True
    assert info["failure_category"] == "engine_exception"
    assert "native solver exception" in info["traceback"]
    assert observation == env.last_observation
