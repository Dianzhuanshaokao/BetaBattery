"""Minimal Gymnasium wrapper for the native Joule-MJ1 MSCC engine.

The environment accepts a real, unprepared engine or an ``engine_factory``
that returns one. The factory must close over the explicitly selected 11D/7D
candidate and physical engine inputs; the environment does not invent those
values. ``prepared_engine`` plus ``preparation_result`` supports reusing a
real preparation across independent action branches.

Each action is one complete four-stage MSCC charge followed by the 1C return
to 10% SOC. The observation contains only five scalar quantities reported by
the engine: SOC, terminal voltage, signed current, model time, and the
isothermal model temperature. This is not a belief state and does not expose
unavailable resistance or privileged channels.
"""

from __future__ import annotations

import traceback as traceback_module
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces


OBSERVATION_UNITS = {
    "soc_fraction": "1",
    "terminal_voltage_v": "V",
    "current_a": "A",
    "model_time_s": "s",
    "temperature_k": "K",
}

_OBSERVATION_FIELDS = tuple(OBSERVATION_UNITS)
_OBSERVATION_TEMPERATURE_K = 298.15
_C_RATE_LOW = np.asarray([0.5, 0.5, 0.5, 0.5], dtype=np.float32)
_C_RATE_HIGH = np.asarray([2.0, 2.0, 1.5, 1.0], dtype=np.float32)
_COMPLETED = "completed"
_PROTOCOL_INFEASIBLE = "protocol_infeasible"
_TRUNCATED_STATUSES = frozenset(
    {"solver_failure", "physical_state_rejected", "boundary_rejected"}
)


class JouleMj1MSCCEnv(gym.Env):
    """Gymnasium adapter around a real, explicitly configured MSCC engine.

    Exactly one engine source is required:

    * ``engine``: a fresh, unprepared engine instance; its preparation runs
      once on the first reset and becomes the immutable episode baseline.
    * ``engine_factory``: a zero-argument callable returning such an engine.
    * ``prepared_engine`` with ``preparation_result``: an already prepared
      baseline and the corresponding result returned by ``prepare()``.

    Reset forks the prepared baseline. A completed step commits its branch as
    the next state; failure branches are discarded. Resetting the environment
    therefore reuses the same physical preparation without rerunning it.
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        *,
        engine: Any | None = None,
        engine_factory: Callable[[], Any] | None = None,
        prepared_engine: Any | None = None,
        preparation_result: Any | None = None,
        max_episode_steps: int | None = None,
    ) -> None:
        super().__init__()
        sources = sum(value is not None for value in (engine, engine_factory, prepared_engine))
        if sources != 1:
            raise ValueError(
                "provide exactly one of engine, engine_factory, or prepared_engine"
            )
        if (prepared_engine is None) != (preparation_result is None):
            raise ValueError(
                "prepared_engine and preparation_result must be provided together"
            )
        if engine_factory is not None and not callable(engine_factory):
            raise TypeError("engine_factory must be callable")
        if max_episode_steps is not None:
            if isinstance(max_episode_steps, bool) or not isinstance(max_episode_steps, int):
                raise TypeError("max_episode_steps must be a positive integer or None")
            if max_episode_steps <= 0:
                raise ValueError("max_episode_steps must be positive")

        self.action_space = spaces.Box(
            low=_C_RATE_LOW,
            high=_C_RATE_HIGH,
            dtype=np.float32,
        )
        self.observation_space = spaces.Dict(
            {
                "soc_fraction": spaces.Box(0.0, 1.0, shape=(), dtype=np.float32),
                "terminal_voltage_v": spaces.Box(
                    -np.inf, np.inf, shape=(), dtype=np.float32
                ),
                "current_a": spaces.Box(-np.inf, np.inf, shape=(), dtype=np.float32),
                "model_time_s": spaces.Box(0.0, np.inf, shape=(), dtype=np.float32),
                "temperature_k": spaces.Box(
                    _OBSERVATION_TEMPERATURE_K - 1e-3,
                    _OBSERVATION_TEMPERATURE_K + 1e-3,
                    shape=(),
                    dtype=np.float32,
                ),
            }
        )

        self.max_episode_steps = max_episode_steps
        self._configured_engine = engine
        self._engine_factory = engine_factory
        self._master_engine = prepared_engine
        self._prepared_result = preparation_result
        self._active_engine: Any | None = None
        self._last_observation: dict[str, np.ndarray] | None = None
        self._episode_results: list[Any] = []
        self._cycle_index = 0
        self._done = True

    @property
    def last_observation(self) -> dict[str, np.ndarray] | None:
        """Return a copy of the most recent valid engine observation, if any."""
        if self._last_observation is None:
            return None
        return self._copy_observation(self._last_observation)

    @property
    def episode_results(self) -> tuple[Any, ...]:
        """Raw preparation and cycle results collected in the current episode."""
        return tuple(self._episode_results)

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        if options not in (None, {}):
            raise ValueError("reset options are not supported")
        # The first reset prepares once and caches that engine. Later resets fork
        # the cache. The Gym seed does not replace the physical hidden state.

        if self._master_engine is None:
            try:
                if self._engine_factory is not None:
                    candidate_engine = self._engine_factory()
                else:
                    candidate_engine = self._configured_engine
                if candidate_engine is None:
                    raise RuntimeError("engine factory returned None")
                if getattr(candidate_engine, "_preparation_mode", None) == "endpoint_0p5c" or (
                    not hasattr(candidate_engine, "prepare")
                    and hasattr(candidate_engine, "prepare_from_rpt_endpoint")
                ):
                    preparation = candidate_engine.prepare_from_rpt_endpoint()
                else:
                    preparation = candidate_engine.prepare()
                self._require_completed_preparation(preparation)
                prepared_observation = self._observation_from_result(preparation)
            except Exception as exc:
                self._done = True
                raise RuntimeError(
                    f"engine preparation failed: {type(exc).__name__}: {exc}"
                ) from exc
            self._master_engine = candidate_engine
            self._prepared_result = preparation
            self._prepared_observation = prepared_observation
        else:
            # An injected prepared engine must carry the matching preparation
            # result. Validate it once before allowing resets to reuse it.
            try:
                self._require_completed_preparation(self._prepared_result)
                self._prepared_observation = self._observation_from_result(
                    self._prepared_result
                )
            except Exception as exc:
                self._done = True
                raise RuntimeError(
                    f"prepared engine result is invalid: {type(exc).__name__}: {exc}"
                ) from exc

        try:
            self._active_engine = self._master_engine.fork()
        except Exception as exc:
            self._done = True
            raise RuntimeError(
                f"could not fork prepared engine: {type(exc).__name__}: {exc}"
            ) from exc

        self._last_observation = self._copy_observation(self._prepared_observation)
        self._cycle_index = 0
        self._episode_results = [self._prepared_result]
        self._done = False
        info = self._result_info(self._prepared_result)
        info.update(
            {
                "environment_phase": "preparation",
                "reward_enabled": False,
                "observation_units": dict(OBSERVATION_UNITS),
                "current_sign_convention": "charge_positive_discharge_negative",
                "eol_evidence": False,
                "preparation_result": self._prepared_result,
                "episode_results": tuple(self._episode_results),
            }
        )
        return self._copy_observation(self._last_observation), info

    def step(self, action: Sequence[float]):
        if self._active_engine is None or self._last_observation is None:
            raise RuntimeError("reset must be called before step")
        if self._done:
            raise RuntimeError("episode is done; call reset before step")

        c_rates = self._validate_action(action)
        try:
            branch = self._active_engine.fork()
            result = branch.run_cycle(tuple(float(value) for value in c_rates))
        except Exception as exc:
            self._done = True
            trace = traceback_module.format_exc()
            info = {
                "phase": None,
                "environment_phase": "mscc_cycle",
                "cycle_index": self._cycle_index + 1,
                "action_c_rates": c_rates.copy(),
                "reward_enabled": False,
                "failure_category": "engine_exception",
                "error": f"{type(exc).__name__}: {exc}",
                "failure_message": f"{type(exc).__name__}: {exc}",
                "failure_traceback": trace,
                "observation_error": None,
                "eol_evidence": False,
                "observation_units": dict(OBSERVATION_UNITS),
                "episode_results": tuple(self._episode_results),
            }
            return self._copy_observation(self._last_observation), 0.0, False, True, info

        status = self._status(result)
        observation_error = None
        try:
            observation = self._observation_from_result(result)
        except (KeyError, TypeError, ValueError) as exc:
            observation = self._copy_observation(self._last_observation)
            observation_error = str(exc)

        info = self._result_info(result)
        info.update(
            {
                "environment_phase": "mscc_cycle",
                "cycle_index": self._cycle_index + 1,
                "action_c_rates": c_rates.copy(),
                "reward_enabled": False,
                "observation_units": dict(OBSERVATION_UNITS),
                "current_sign_convention": "charge_positive_discharge_negative",
                "eol_evidence": False,
                "observation_error": observation_error,
            }
        )

        if status == _COMPLETED and observation_error is None:
            self._active_engine = branch
            self._last_observation = observation
            self._cycle_index += 1
            self._episode_results.append(result)
            terminated = False
            truncated = False
            if (
                self.max_episode_steps is not None
                and self._cycle_index >= self.max_episode_steps
            ):
                truncated = True
                info["truncation_reason"] = "manual_episode_limit"
            if truncated:
                self._done = True
            info["failure_category"] = None
        elif status == _PROTOCOL_INFEASIBLE:
            self._done = True
            self._episode_results.append(result)
            if observation_error is None:
                self._last_observation = observation
            terminated = True
            truncated = False
            info["failure_category"] = _PROTOCOL_INFEASIBLE
        else:
            self._done = True
            self._episode_results.append(result)
            if observation_error is None:
                self._last_observation = observation
            terminated = False
            truncated = True
            if status == _COMPLETED and observation_error is not None:
                info["failure_category"] = "observation_error"
            else:
                info["failure_category"] = (
                    status if status in _TRUNCATED_STATUSES else "unknown_engine_status"
                )
        info["episode_results"] = tuple(self._episode_results)
        return self._copy_observation(self._last_observation), 0.0, terminated, truncated, info

    def _validate_action(self, action: Sequence[float]) -> np.ndarray:
        try:
            values = np.asarray(action, dtype=np.float32)
        except (TypeError, ValueError) as exc:
            raise ValueError("action must be four finite C-rates") from exc
        if values.shape != (4,):
            raise ValueError("action must have shape (4,)")
        if not np.isfinite(values).all():
            raise ValueError("action must contain only finite C-rates")
        if np.any(values < _C_RATE_LOW) or np.any(values > _C_RATE_HIGH):
            raise ValueError(
                "action C-rates must be within [0.5, 0.5, 0.5, 0.5] and "
                "[2.0, 2.0, 1.5, 1.0]"
            )
        return values

    @staticmethod
    def _copy_observation(
        observation: Mapping[str, np.ndarray | np.float32],
    ) -> dict[str, np.ndarray]:
        return {
            key: np.asarray(value, dtype=np.float32).copy()
            for key, value in observation.items()
        }

    @staticmethod
    def _field(value: Any, name: str, default: Any = None) -> Any:
        if isinstance(value, Mapping):
            return value.get(name, default)
        return getattr(value, name, default)

    @classmethod
    def _status(cls, result: Any) -> str:
        raw = cls._field(result, "status")
        if raw is None:
            return "unknown"
        return str(getattr(raw, "value", raw))

    @classmethod
    def _require_completed_preparation(cls, result: Any) -> None:
        status = cls._status(result)
        if status != _COMPLETED:
            reason = cls._field(result, "terminal_reason")
            failure_message = cls._field(result, "failure_message")
            failure_trace = cls._field(result, "failure_traceback")
            details = f"; reason={reason}" if reason is not None else ""
            details += f"; message={failure_message}" if failure_message else ""
            details += f"; traceback={failure_trace}" if failure_trace else ""
            raise RuntimeError(
                f"engine preparation failed with status {status}{details}"
            )

    @classmethod
    def _observation_from_result(cls, result: Any) -> dict[str, np.ndarray]:
        values = cls._field(result, "observation")
        units = cls._field(result, "observation_units")
        if not isinstance(values, Mapping):
            raise TypeError("engine result observation must be a field mapping")
        if not isinstance(units, Mapping):
            raise TypeError("engine result observation_units must be a field mapping")
        if set(values) != set(_OBSERVATION_FIELDS):
            missing = sorted(set(_OBSERVATION_FIELDS) - set(values))
            extra = sorted(set(values) - set(_OBSERVATION_FIELDS))
            raise ValueError(
                f"engine observation fields differ from the five-field contract; "
                f"missing={missing}, extra={extra}"
            )
        if dict(units) != OBSERVATION_UNITS:
            raise ValueError("engine observation units differ from the five-field contract")

        output: dict[str, np.ndarray] = {}
        for key in _OBSERVATION_FIELDS:
            if units.get(key) != OBSERVATION_UNITS[key]:
                raise ValueError(
                    f"observation field {key!r} must use unit "
                    f"{OBSERVATION_UNITS[key]!r}"
                )
            try:
                scalar = np.asarray(values[key], dtype=np.float64)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"observation field {key!r} must be numeric") from exc
            if scalar.shape != () or not np.isfinite(scalar).item():
                raise ValueError(
                    f"observation field {key!r} must be a finite scalar"
                )
            number = float(scalar)
            if key == "soc_fraction" and not 0.0 <= number <= 1.0:
                raise ValueError("observation field 'soc_fraction' must be in [0, 1]")
            if key == "model_time_s" and number < 0.0:
                raise ValueError("observation field 'model_time_s' must be nonnegative")
            if key == "temperature_k" and not np.isclose(
                number, _OBSERVATION_TEMPERATURE_K, rtol=0.0, atol=1e-3
            ):
                raise ValueError(
                    "observation field 'temperature_k' must be the 25 C isothermal "
                    "model temperature (298.15 K)"
                )
            output[key] = np.asarray(number, dtype=np.float32)
        return output

    @classmethod
    def _result_info(cls, result: Any) -> dict[str, Any]:
        """Expose engine diagnostics without filling or renaming their values."""
        return {
            "status": cls._status(result),
            "phase": cls._field(result, "phase"),
            "terminal_reason": cls._field(result, "terminal_reason"),
            "charge_time_s": cls._field(result, "charge_time_s"),
            "preparation_time_s": cls._field(result, "preparation_time_s"),
            "mscc_charge_time_s": cls._field(result, "mscc_charge_time_s"),
            "return_discharge_time_s": cls._field(result, "return_discharge_time_s"),
            "degradation": cls._field(result, "degradation"),
            "degradation_units": cls._field(result, "degradation_units"),
            "violations": cls._field(result, "violations"),
            "trajectory": cls._field(result, "trajectory"),
            "failure_message": cls._field(result, "failure_message"),
            "failure_traceback": cls._field(result, "failure_traceback"),
            "source": cls._field(result, "source"),
            "engine_result": result,
        }
