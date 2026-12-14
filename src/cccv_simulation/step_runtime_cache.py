"""Trajectory-local caches for invariant PyBaMM experiment runtime objects.

The cache deliberately holds mutable PyBaMM models, solvers, and mapper
functions. A caller must own one cache for exactly one serial trajectory (or
one ``run_nominal_rpt`` invocation); forks must start with an empty cache.
"""

from __future__ import annotations

from dataclasses import fields, is_dataclass
import hashlib
import inspect
import json
import math
from collections.abc import Mapping
from typing import Any, Sequence

import numpy as np


_ELECTROLYTE_STATE_NAME = "Porosity times concentration [mol.m-3]"
_STEP_SPEC_FIELDS = (
    "control",
    "direction",
    "c_rate",
    "voltage_v",
    "until_voltage_v",
    "until_current_c_rate",
    "termination_kind",
    "duration_s",
)
_CALLABLE_KEYS: dict[int, tuple[Any, dict[str, Any]]] = {}


def _closure_value_key(value: Any) -> Any:
    if value is None or isinstance(value, (str, bool, int, float, np.generic, np.ndarray)):
        return _stable_value(value)
    if is_dataclass(value) and not isinstance(value, type):
        return _stable_value(value)
    if isinstance(value, Mapping):
        return _stable_value(value)
    state = getattr(value, "__dict__", None)
    if isinstance(state, dict) and state:
        return {
            "object_type": f"{type(value).__module__}.{type(value).__qualname__}",
            "state": _stable_value(state),
        }
    slot_names = set()
    for cls in type(value).__mro__:
        slots = getattr(cls, "__slots__", ())
        if isinstance(slots, str):
            slot_names.add(slots)
        else:
            slot_names.update(name for name in slots if not name.startswith("__"))
    slot_state = {
        name: _closure_value_key(getattr(value, name))
        for name in sorted(slot_names)
        if name in ("_x", "_c", "x", "c", "axis", "extrapolate") and hasattr(value, name)
    }
    if slot_state:
        return {
            "object_type": f"{type(value).__module__}.{type(value).__qualname__}",
            "slot_state": slot_state,
        }
    return {
        "object_type": f"{type(value).__module__}.{type(value).__qualname__}",
        "identity": id(value),
    }


def _callable_key(value: Any) -> dict[str, Any]:
    # ParameterValues.copy() can create equivalent wrapper functions and
    # interpolator objects on each batch. Their semantic identity is the
    # module/name, implementation, defaults, and captured numeric state.
    function = getattr(value, "__func__", value)
    cached = _CALLABLE_KEYS.get(id(function))
    if cached is not None and cached[0] is function:
        result = dict(cached[1])
        if inspect.ismethod(value):
            result["bound_instance_identity"] = id(value.__self__)
        return result
    code = getattr(function, "__code__", None)
    closure = getattr(function, "__closure__", None)
    closure_values = []
    if closure:
        for cell in closure:
            try:
                cell_value = cell.cell_contents
            except ValueError:
                cell_value = "<empty>"
            if cell_value is value or cell_value is function:
                closure_values.append({"self": True})
            else:
                closure_values.append(_closure_value_key(cell_value))
    try:
        source = inspect.getsource(function)
    except (OSError, TypeError, IOError):
        source = None
    module = getattr(function, "__module__", type(function).__module__)
    qualname = getattr(function, "__qualname__", type(function).__qualname__)
    source_sha256 = hashlib.sha256(source.encode("utf-8")).hexdigest() if source else None
    identity_payload = {
        "module": module,
        "qualname": qualname,
        "source_sha256": source_sha256,
        "bytecode": code.co_code.hex() if code is not None else None,
        "constants": _stable_value(code.co_consts) if code is not None else None,
        "defaults": _stable_value(getattr(function, "__defaults__", None)),
        "closure": closure_values,
        "callable_object_state": (
            _stable_value(getattr(function, "__dict__", None)) if code is None else None
        ),
    }
    result = {
        "module": module,
        "qualname": qualname,
        "identity_sha256": hashlib.sha256(
            json.dumps(identity_payload, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
        ).hexdigest(),
        "source_sha256": source_sha256,
        "bytecode": code.co_code.hex() if code is not None else None,
        "constants": _stable_value(code.co_consts) if code is not None else None,
        "defaults": _stable_value(getattr(function, "__defaults__", None)),
        "closure": closure_values,
        "bound_instance_identity": id(value.__self__) if inspect.ismethod(value) else None,
    }
    _CALLABLE_KEYS[id(function)] = (function, result)
    return result


def _stable_value(value: Any) -> Any:
    """Return a deterministic, identity-sensitive JSON representation."""
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, (float, np.floating)):
        number = float(value)
        return {"float64_hex": number.hex()} if math.isfinite(number) else {"float": repr(number)}
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.ndarray):
        array = np.ascontiguousarray(value)
        return {
            "array_dtype": array.dtype.str,
            "array_shape": list(array.shape),
            "array_sha256": hashlib.sha256(array.view(np.uint8)).hexdigest(),
        }
    if callable(value):
        return {"callable": _callable_key(value)}
    if is_dataclass(value) and not isinstance(value, type):
        return {
            "dataclass": f"{type(value).__module__}.{type(value).__qualname__}",
            "values": {
                item.name: _stable_value(getattr(value, item.name))
                for item in fields(value)
            },
        }
    if isinstance(value, Mapping):
        return {
            str(key): _stable_value(value[key])
            for key in sorted(value, key=lambda item: str(item))
        }
    if isinstance(value, (tuple, list)):
        return [_stable_value(item) for item in value]
    if isinstance(value, (set, frozenset)):
        packed = [_stable_value(item) for item in value]
        return sorted(packed, key=lambda item: json.dumps(item, sort_keys=True, default=str))

    # PyBaMM ParameterValues implements keys and item lookup without being a
    # Mapping subclass. Keep the full values, including function overrides.
    keys = getattr(value, "keys", None)
    if callable(keys):
        try:
            return {
                "parameter_values_type": f"{type(value).__module__}.{type(value).__qualname__}",
                "values": {
                    str(key): _stable_value(value[key])
                    for key in sorted(keys(), key=lambda item: str(item))
                },
            }
        except (KeyError, TypeError, ValueError):
            pass

    state = getattr(value, "__dict__", None)
    if isinstance(state, dict) and state:
        return {
            "object_type": f"{type(value).__module__}.{type(value).__qualname__}",
            "identity": id(value),
            "state": _stable_value(state),
        }
    return {
        "object_type": f"{type(value).__module__}.{type(value).__qualname__}",
        "identity": id(value),
        "repr": repr(value),
    }


def _digest(value: Any) -> str:
    packed = json.dumps(_stable_value(value), sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(packed.encode("utf-8")).hexdigest()


def _solver_key(solver: Any) -> dict[str, Any]:
    options = getattr(solver, "options", None)
    if not isinstance(options, Mapping):
        options = getattr(solver, "_options", None)
    root = getattr(solver, "root_method", None)
    return {
        "solver_class": f"{type(solver).__module__}.{type(solver).__qualname__}",
        "rtol": _stable_value(getattr(solver, "rtol", None)),
        "atol": _stable_value(getattr(solver, "atol", None)),
        "options": _stable_value(dict(options) if isinstance(options, Mapping) else options),
        "root_solver_class": (
            f"{type(root).__module__}.{type(root).__qualname__}" if root is not None else None
        ),
        "root_solver_state": _stable_value(getattr(root, "__dict__", None)),
        "root_solver_tol": _stable_value(getattr(root, "tol", None)),
        "root_solver_step_tol": _stable_value(getattr(root, "step_tol", None)),
    }


class StepRuntimeCache:
    """Mutable cache owned by one serial CCCV/RPT trajectory."""

    def __init__(self) -> None:
        self._step_entries: dict[str, dict[str, Any]] = {}
        self._mapper_entries: dict[tuple[str, str, tuple[Any, ...]], tuple[Any, Any]] = {}
        self._audit_entries: dict[str, dict[str, Any]] = {}
        self._templates: dict[str, Any] = {}
        self._component_atol_entries: dict[int, dict[str, Any]] = {}

    @staticmethod
    def context_key(
        *,
        parameter_values: Any,
        log10_7d_parameters: Any,
        solver: Any,
        var_pts: Mapping[str, Any] | None,
        physics_options: Mapping[str, Any],
    ) -> str:
        return _digest({
            "parameter_values": parameter_values,
            "log10_7d_parameters": log10_7d_parameters,
            "var_pts": dict(var_pts or {}),
            "solver": _solver_key(solver),
            "physics_options": dict(physics_options),
        })

    @staticmethod
    def physical_step_key(
        context_key: str,
        spec: Mapping[str, Any],
        max_step_duration: str | float,
    ) -> str:
        physical_spec = {name: spec.get(name) for name in _STEP_SPEC_FIELDS}
        physical_spec["max_step_duration"] = max_step_duration
        return _digest({"context": context_key, "step": physical_spec})

    @staticmethod
    def padding_rest_key(context_key: str) -> str:
        return _digest({"context": context_key, "step": {"padding_rest": True}})

    def has_step(self, key: str) -> bool:
        return key in self._step_entries

    def lookup_step(self, key: str) -> dict[str, Any] | None:
        return self._step_entries.get(key)

    def store_step(self, key: str, *, built_model: Any, solver: Any) -> dict[str, Any]:
        entry = self._step_entries.get(key)
        if entry is not None:
            if entry["built_model"] is not built_model or entry["solver"] is not solver:
                raise RuntimeError("step runtime cache key collision")
            return entry
        entry = {"built_model": built_model, "solver": solver}
        self._step_entries[key] = entry
        return entry

    def lookup_mapper(
        self, key: tuple[str, str, tuple[Any, ...]]
    ) -> tuple[Any, Any] | None:
        return self._mapper_entries.get(key)

    def store_mapper(
        self,
        key: tuple[str, str, tuple[Any, ...]],
        *,
        mapper: Any,
        compiled_mapper: Any,
    ) -> tuple[Any, Any]:
        entry = (mapper, compiled_mapper)
        existing = self._mapper_entries.get(key)
        if existing is not None:
            # CasADi mapper equality may be undefined; identity is the useful
            # invariant because the pair belongs to the same cached models.
            if existing[0] is not mapper or existing[1] is not compiled_mapper:
                raise RuntimeError("inter-step mapper cache key collision")
        else:
            self._mapper_entries[key] = entry
        return self._mapper_entries[key]

    def lookup_audit(self, key: str) -> dict[str, Any] | None:
        return self._audit_entries.get(key)

    def store_audit(self, key: str, *, simulation: Any, model: Any) -> dict[str, Any]:
        entry = self._audit_entries.get(key)
        if entry is not None:
            if entry["simulation"] is not simulation or entry["model"] is not model:
                raise RuntimeError("initial-state audit cache key collision")
            return entry
        entry = {"simulation": simulation, "model": model}
        self._audit_entries[key] = entry
        return entry

    def lookup_template(self, key: str) -> Any | None:
        return self._templates.get(key)

    def store_template(self, key: str, model: Any) -> Any:
        existing = self._templates.get(key)
        if existing is not None and existing is not model:
            raise RuntimeError("DFN template cache key collision")
        self._templates[key] = model
        return model

    def lookup_component_atol(self, model: Any) -> dict[str, Any] | None:
        entry = self._component_atol_entries.get(id(model))
        if entry is not None and entry.get("model") is not model:
            raise RuntimeError("component atol cache model identity collision")
        return entry

    def store_component_atol(self, model: Any, state: dict[str, Any]) -> None:
        if state.get("model") is not model:
            raise ValueError("component atol state belongs to another model")
        current = self.lookup_component_atol(model)
        if current is not None and current is not state:
            if current.get("candidate") != state.get("candidate"):
                raise RuntimeError("component atol cache candidate changed")
        self._component_atol_entries[id(model)] = state


def _slice_bounds(state_slice: slice, *, size: int, label: str) -> tuple[int, int]:
    start = 0 if state_slice.start is None else state_slice.start
    stop = size if state_slice.stop is None else state_slice.stop
    if (
        isinstance(start, bool)
        or isinstance(stop, bool)
        or not isinstance(start, (int, np.integer))
        or not isinstance(stop, (int, np.integer))
        or state_slice.step not in (None, 1)
        or start < 0
        or stop < start
        or stop > size
    ):
        raise ValueError(f"invalid state slice for {label!r}")
    return int(start), int(stop)


def _state_variable_entries(model: Any, *, state_size: int) -> dict[str, list[tuple[Any, list[slice], int]]]:
    y_slices = getattr(model, "y_slices", None)
    if not isinstance(y_slices, Mapping):
        raise ValueError("native discretised model must expose y_slices")
    result: dict[str, list[tuple[Any, list[slice], int]]] = {}
    for variable, slices in y_slices.items():
        name = getattr(variable, "name", None)
        if not isinstance(name, str) or not name:
            continue
        if not isinstance(slices, (list, tuple)) or not slices:
            raise ValueError(f"native field {name!r} has no y_slices")
        normalised = []
        length = 0
        for state_slice in slices:
            if not isinstance(state_slice, slice):
                raise ValueError(f"native field {name!r} has a non-slice y_slices entry")
            start, stop = _slice_bounds(state_slice, size=state_size, label=name)
            normalised.append(slice(start, stop))
            length += stop - start
        result.setdefault(name, []).append((variable, normalised, length))
    return result


def _evaluate_scale(value: Any, *, inputs: Mapping[str, Any], size: int, label: str) -> np.ndarray:
    try:
        evaluated = value.evaluate(inputs=dict(inputs))
    except (AttributeError, TypeError, ValueError):
        evaluated = value
    array = np.asarray(evaluated, dtype=np.float64).reshape(-1)
    if array.size == 1:
        array = np.full(size, float(array[0]), dtype=np.float64)
    if array.size != size or not np.isfinite(array).all():
        raise ValueError(f"native {label} must evaluate to {size} finite values")
    return array


def remap_solution_to_discretised_y0(
    source_solution: Any,
    target_model: Any,
    *,
    electrolyte_multiplier: float,
    inputs: Mapping[str, Any] | None = None,
) -> np.ndarray:
    """Map a source Solution's final native fields into a target model's y order.

    Every field is decoded with the source variable's scale/reference and
    re-encoded with the target variable's scale/reference. The accessible
    electrolyte field receives the registered uniform multiplier in physical
    units. Newly introduced algebraic-only states retain the target model's
    initial guess and are then recalculated by the usual consistent-IC solve.
    """
    import pybamm

    if not isinstance(source_solution, pybamm.Solution) or not source_solution.all_models:
        raise TypeError("source_solution must retain its native PyBaMM models")
    if not math.isfinite(float(electrolyte_multiplier)) or float(electrolyte_multiplier) <= 0:
        raise ValueError("electrolyte_multiplier must be finite and positive")
    target_inputs = dict(inputs or {})
    source = source_solution.last_state
    source_model = source_solution.all_models[-1]
    source_state = np.asarray(source.y, dtype=np.float64)
    source_state = source_state[:, -1] if source_state.ndim > 1 else source_state.reshape(-1)
    target_initial = getattr(target_model, "concatenated_initial_conditions", None)
    if target_initial is None:
        raise ValueError("target model has no concatenated initial conditions")
    target_y0 = np.asarray(target_initial.evaluate(inputs=target_inputs), dtype=np.float64).reshape(-1)
    if not np.isfinite(target_y0).all():
        raise ValueError("target model initial conditions contain nonfinite values")
    source_entries = _state_variable_entries(source_model, state_size=source_state.size)
    target_entries = _state_variable_entries(target_model, state_size=target_y0.size)
    source_inputs = {}
    try:
        source_inputs = dict(source_solution.all_inputs[-1])
    except (AttributeError, IndexError, TypeError):
        pass

    rhs_count = getattr(target_model, "len_rhs", None)
    if isinstance(rhs_count, bool) or not isinstance(rhs_count, (int, np.integer)):
        raise ValueError("target model must expose its differential state count")
    for name, target_records in target_entries.items():
        source_records = source_entries.get(name, [])
        for target_variable, target_slices, target_length in target_records:
            matching = [record for record in source_records if record[2] == target_length]
            if len(matching) > 1:
                target_domain = tuple(getattr(target_variable, "domain", ()) or ())
                matching = [record for record in matching if tuple(getattr(record[0], "domain", ()) or ()) == target_domain]
            if len(matching) != 1:
                if source_records:
                    raise ValueError(
                        f"native source field {name!r} does not map uniquely to target state length {target_length}"
                    )
                target_indices = [
                    index for state_slice in target_slices
                    for index in range(state_slice.start, state_slice.stop)
                ]
                if any(index < int(rhs_count) for index in target_indices):
                    raise ValueError(f"source solution is missing differential state field {name!r}")
                # The remaining unmatched states are algebraic-only variables;
                # the consistent initialization routine will solve them.
                continue

            source_variable, source_slices, source_length = matching[0]
            source_native = np.concatenate([
                source_state[state_slice] for state_slice in source_slices
            ])
            if source_native.size != source_length or source_native.size != target_length:
                raise ValueError(f"native source field {name!r} has inconsistent slice length")
            source_scale = _evaluate_scale(
                source_variable.scale, inputs=source_inputs, size=source_length, label=f"{name} source scale"
            )
            source_reference = _evaluate_scale(
                source_variable.reference, inputs=source_inputs, size=source_length, label=f"{name} source reference"
            )
            target_scale = _evaluate_scale(
                target_variable.scale, inputs=target_inputs, size=target_length, label=f"{name} target scale"
            )
            target_reference = _evaluate_scale(
                target_variable.reference, inputs=target_inputs, size=target_length, label=f"{name} target reference"
            )
            physical = source_reference + source_scale * source_native
            if name == _ELECTROLYTE_STATE_NAME:
                physical = physical * float(electrolyte_multiplier)
            target_native = (physical - target_reference) / target_scale
            offset = 0
            for state_slice in target_slices:
                width = state_slice.stop - state_slice.start
                target_y0[state_slice] = target_native[offset : offset + width]
                offset += width
            if offset != target_length:
                raise ValueError(f"target field {name!r} did not fill its complete state range")

    if not np.isfinite(target_y0).all():
        raise ValueError("mapped fresh y0 contains nonfinite state values")
    return target_y0


def install_step_runtime_cache(
    simulation: Any,
    *,
    cache: StepRuntimeCache,
    context_key: str,
    specs: Sequence[Mapping[str, Any]],
    steps: Sequence[Any],
    max_step_duration: str | float,
) -> None:
    """Install per-experiment model, solver, and mapper reuse on a legacy Simulation."""
    if len(specs) != len(steps):
        raise ValueError("experiment step specs and built PyBaMM steps differ in length")
    if getattr(simulation, "_experiment_model_mode", "legacy") != "legacy":
        raise ValueError("step runtime reuse requires the legacy PyBaMM experiment mode")
    if getattr(simulation, "_experiment_uses_unified_model", False):
        raise ValueError("step runtime reuse does not support unified experiment models")

    experiment_steps = list(simulation.experiment.steps)
    if len(experiment_steps) != len(specs):
        raise ValueError("PyBaMM experiment copy changed the registered step count")
    repr_to_keys: dict[str, list[str]] = {}
    repr_to_physical_base: dict[str, dict[str, Any]] = {}
    ordered_step_keys: list[str] = []
    for spec, step in zip(specs, experiment_steps, strict=True):
        step_repr = step.basic_repr()
        key = cache.physical_step_key(context_key, spec, max_step_duration)
        physical_base = {name: spec.get(name) for name in _STEP_SPEC_FIELDS if name != "duration_s"}
        previous_base = repr_to_physical_base.get(step_repr)
        if previous_base is not None and previous_base != physical_base:
            raise ValueError("PyBaMM merged two experiment steps with different physical controls")
        repr_to_physical_base[step_repr] = physical_base
        aliases = repr_to_keys.setdefault(step_repr, [])
        if key not in aliases:
            aliases.append(key)
        ordered_step_keys.append(key)

    padding_key = getattr(simulation, "_PADDING_REST_KEY", None)
    if isinstance(padding_key, str):
        repr_to_keys.setdefault(padding_key, [cache.padding_rest_key(context_key)])

    def set_up_and_parameterise_experiment(solve_kwargs=None) -> None:
        import pybamm

        parameter_values = simulation._parameter_values.copy()
        simulation._check_experiment_input_parameters(parameter_values)

        if (
            solve_kwargs is not None
            and "calculate_sensitivities" in solve_kwargs
            and solve_kwargs["calculate_sensitivities"]
        ):
            for step in simulation.experiment.steps:
                if any(
                    isinstance(
                        term,
                        pybamm.experiment.step.step_termination.BaseTermination,
                    )
                    for term in step.termination
                ):
                    pybamm.logger.warning(
                        f"Step '{step}' has a termination condition based on an event. "
                        "Sensitivity calculation will be inaccurate if the time of each "
                        "step event changes rapidly with respect to the parameters. "
                    )
                    break

        init_temp = simulation.experiment.steps[0].temperature
        if init_temp is not None:
            parameter_values[simulation._INITIAL_TEMPERATURE_INPUT] = init_temp

        if simulation._experiment_model_mode == "unified":
            raise ValueError("step runtime reuse does not support unified experiment models")

        simulation._experiment_uses_unified_model = False
        simulation._built_experiment_model = None
        simulation._built_experiment_solver = None
        simulation._experiment_step_indices = []
        simulation._experiment_padding_rest_index = None
        simulation._experiment_includes_padding_rest = False

        simulation.experiment_unique_steps_to_model = {}
        for step in simulation.experiment.unique_steps:
            step_repr = step.basic_repr()
            physical_keys = repr_to_keys.get(step_repr)
            if physical_keys and any(cache.has_step(pk) for pk in physical_keys):
                # Skip discarded ParameterValues.process_model on cached step hits;
                # discretise_experiment_models will still perform cache lookup and validation.
                simulation.experiment_unique_steps_to_model[step_repr] = None
            else:
                simulation.experiment_unique_steps_to_model[step_repr] = step.process_model(
                    simulation._model,
                    parameter_values,
                    delayed_variable_processing=True,
                )

        if simulation.experiment.initial_start_time:
            padding_keys = repr_to_keys.get(simulation._PADDING_REST_KEY)
            if padding_keys and any(cache.has_step(pk) for pk in padding_keys):
                simulation.experiment_unique_steps_to_model[simulation._PADDING_REST_KEY] = None
            else:
                rest_step = pybamm.step.Rest(duration=1)
                parameter_values[simulation._AMBIENT_TEMPERATURE_INPUT] = "[input]"
                simulation.experiment_unique_steps_to_model[simulation._PADDING_REST_KEY] = (
                    rest_step.process_model(
                        simulation._model,
                        parameter_values,
                        delayed_variable_processing=True,
                    )
                )

    def discretise_experiment_models() -> None:
        simulation._built_experiment_model = None
        simulation._built_experiment_solver = None
        simulation.steps_to_built_models = {}
        simulation.steps_to_built_solvers = {}
        if getattr(simulation, "_experiment_uses_unified_model", False):
            raise ValueError("step runtime reuse does not support a unified experiment model")
        for step_repr, processed_model in simulation.experiment_unique_steps_to_model.items():
            physical_keys = repr_to_keys.get(step_repr)
            if not physical_keys:
                raise ValueError(f"experiment contains an unregistered physical step {step_repr!r}")
            cached_entries = [cache.lookup_step(physical_key) for physical_key in physical_keys]
            existing_entries = [entry for entry in cached_entries if entry is not None]
            if existing_entries and any(
                entry["built_model"] is not existing_entries[0]["built_model"]
                or entry["solver"] is not existing_entries[0]["solver"]
                for entry in existing_entries[1:]
            ):
                raise RuntimeError("duration aliases point to different cached step models")
            if existing_entries:
                entry = existing_entries[0]
            else:
                if processed_model is None:
                    raise RuntimeError(
                        f"missing parameterised model on step cache miss for {step_repr!r}"
                    )
                built_model = simulation._disc.process_model(
                    processed_model,
                    inplace=True,
                    delayed_variable_processing=True,
                )
                step_solver = simulation._solver.copy()
                entry = {"built_model": built_model, "solver": step_solver}
            for physical_key, cached_entry in zip(physical_keys, cached_entries, strict=True):
                if cached_entry is None:
                    cached_entry = cache.store_step(
                        physical_key,
                        built_model=entry["built_model"],
                        solver=entry["solver"],
                    )
                elif (
                    cached_entry["built_model"] is not entry["built_model"]
                    or cached_entry["solver"] is not entry["solver"]
                ):
                    raise RuntimeError("duration aliases point to different cached step models")
            simulation.steps_to_built_models[step_repr] = entry["built_model"]
            simulation.steps_to_built_solvers[step_repr] = entry["solver"]

    def build_state_mappers(inputs: Mapping[str, Any]) -> None:
        from pybamm.solvers.base_solver import BaseSolver, process

        simulation.model_state_mappers = {}
        simulation._compiled_model_state_mappers = {}
        if not simulation.experiment or not simulation.steps_to_built_models:
            return

        def model_for(step_repr: str):
            return simulation.steps_to_built_models[step_repr]

        local_mappers: dict[tuple[Any, Any, tuple[Any, ...]], tuple[Any, Any]] = {}

        def add_mapper(
            previous_model: Any,
            next_model: Any,
            previous_key: str,
            next_key: str,
        ) -> None:
            if previous_model is next_model:
                return
            ordered_names = sorted(ip.name for ip in previous_model.input_parameters)
            ordered_inputs = {
                name: inputs.get(name, 0) if inputs.get(name, 0) is not None else 0
                for name in ordered_names
            }
            input_layout = tuple(
                (
                    name,
                    tuple(getattr(input_parameter, "shape", ()) or ()),
                )
                for name in ordered_names
                for input_parameter in previous_model.input_parameters
                if input_parameter.name == name
            )
            mapper_key = (previous_key, next_key, input_layout)
            cached = cache.lookup_mapper(mapper_key)
            if cached is None:
                local_key = (previous_model, next_model, input_layout)
                local_cached = local_mappers.get(local_key)
                if local_cached is not None:
                    mapper, compiled = local_cached
                else:
                    mapper = next_model.build_initial_state_mapper(previous_model)
                    vars_for_processing = BaseSolver._get_vars_for_processing(
                        previous_model, ordered_inputs
                    )
                    if not hasattr(previous_model, "calculate_sensitivities"):
                        previous_model.calculate_sensitivities = []
                    function, jacobian_y, jacobian_p, _jacobian_action = process(
                        mapper, "mapper", vars_for_processing
                    )
                    compiled = (function, jacobian_y, jacobian_p)
                    local_mappers[local_key] = (mapper, compiled)
                cache.store_mapper(
                    mapper_key, mapper=mapper, compiled_mapper=compiled
                )
            else:
                mapper, compiled = cached
            simulation.model_state_mappers[(previous_model, next_model)] = mapper
            simulation._compiled_model_state_mappers[(previous_model, next_model)] = compiled

        previous_model = None
        previous_key = None
        for step, physical_key in zip(experiment_steps, ordered_step_keys, strict=True):
            current_model = model_for(step.basic_repr())
            if previous_model is not None:
                add_mapper(previous_model, current_model, previous_key, physical_key)
            previous_model = current_model
            previous_key = physical_key

        rest_model = simulation.steps_to_built_models.get(padding_key)
        if rest_model is not None:
            padding_physical_key = repr_to_keys[padding_key][0]
            unique_models = set(simulation.steps_to_built_models.values())
            for model in unique_models:
                if model is not rest_model:
                    model_reprs = [
                        step_repr
                        for step_repr, candidate_model in simulation.steps_to_built_models.items()
                        if candidate_model is model
                    ]
                    model_keys_for_model = [
                        key
                        for step_repr in model_reprs
                        for key in repr_to_keys[step_repr]
                    ]
                    for model_key in sorted(set(model_keys_for_model)):
                        add_mapper(model, rest_model, model_key, padding_physical_key)
                        add_mapper(rest_model, model, padding_physical_key, model_key)

    simulation._set_up_and_parameterise_experiment = set_up_and_parameterise_experiment
    simulation._discretise_experiment_models = discretise_experiment_models
    simulation._build_experiment_state_mappers = build_state_mappers
