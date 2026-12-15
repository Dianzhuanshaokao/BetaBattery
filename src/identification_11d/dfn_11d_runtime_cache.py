"""Input-parameterized runtime reuse for the fixed 11D MJ1 DFN protocol.

The cached objects are mutable PyBaMM models and solvers. One cache therefore
owns one serial process-local runtime; each solve must provide the complete
11D input vector. A failed solve invalidates its runtime before the next call.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import math
import threading
import types
from collections.abc import Mapping
from contextlib import contextmanager
from time import perf_counter
from typing import Any, Callable

import numpy as np

from configs.cell_specs import lg_mj1_spec as mj1
from identification_11d.bol_initialization import mj1_runtime_parameters


INPUT_PARAMETER_NAMES = (
    "D_s_n [m2/s]",
    "D_s_p [m2/s]",
    "k_n [(A/m2)(mol/m3)^(-1.5)]",
    "k_p [(A/m2)(mol/m3)^(-1.5)]",
    "D_e",
    "sigma_e [S/m]",
    "R_f [ohm*m^2]",
    "eps_s_n",
    "eps_s_p",
    "theta_n_init",
    "theta_p_init",
)

_MODEL_OPTIONS = {"SEI": "constant", "SEI film resistance": "distributed"}


def input_values_from_physical_parameters(physical_parameters: Any) -> dict[str, float]:
    """Build the complete, fresh solver input map in registered 11D order."""
    values = np.asarray(physical_parameters, dtype=float)
    if values.shape != (len(INPUT_PARAMETER_NAMES),) or not np.isfinite(values).all():
        raise ValueError("runtime cache requires eleven finite decoded physical parameters")
    return {
        name: float(value)
        for name, value in zip(INPUT_PARAMETER_NAMES, values, strict=True)
    }


def validate_runtime_inputs(inputs: Mapping[str, Any]) -> dict[str, float]:
    """Reject missing, extra, nonfinite, or non-scalar dynamic values."""
    if not isinstance(inputs, Mapping) or set(inputs) != set(INPUT_PARAMETER_NAMES):
        raise ValueError("runtime solve must provide exactly the complete eleven 11D inputs")
    checked = {}
    for name in INPUT_PARAMETER_NAMES:
        value = np.asarray(inputs[name])
        if value.shape != () or not np.isfinite(value).item():
            raise ValueError(f"runtime input {name!r} must be one finite scalar")
        checked[name] = float(value)
    return checked


def make_input_parameter_values(config: Mapping[str, Any], pybamm: Any) -> dict[str, Any]:
    """Create fixed MJ1 parameters with each varying 11D coordinate symbolic."""
    inputs = [pybamm.InputParameter(name) for name in INPUT_PARAMETER_NAMES]
    values = mj1_runtime_parameters(mj1.get_base_params_mj1(inputs))
    protocol = config["protocol"]
    values.update({
        "Current function [A]": protocol["discharge_current_a"],
        "Ambient temperature [K]": protocol["temperature_k"],
        "Initial temperature [K]": protocol["temperature_k"],
    })
    return values


def _canonical(value: Any) -> Any:
    """Stable JSON-safe identity, normalizing symbolic input nodes by name."""
    try:
        import pybamm
    except ImportError:  # pragma: no cover - the project runtime always includes PyBaMM
        pybamm = None

    if pybamm is not None and isinstance(value, pybamm.InputParameter):
        return {
            "symbol_type": "InputParameter",
            "name": value.name,
            "domains": _canonical(value.domains),
        }
    if pybamm is not None and isinstance(value, pybamm.Symbol):
        return {
            "symbol_type": f"{type(value).__module__}.{type(value).__qualname__}",
            "name": value.name,
            "domains": _canonical(value.domains),
            "children": [_canonical(child) for child in value.children],
        }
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
    if isinstance(value, Mapping):
        return {str(key): _canonical(value[key]) for key in sorted(value, key=str)}
    if isinstance(value, (tuple, list)):
        return [_canonical(item) for item in value]
    if isinstance(value, (set, frozenset)):
        packed = [_canonical(item) for item in value]
        return sorted(packed, key=lambda item: json.dumps(item, sort_keys=True, default=str))
    if isinstance(value, types.CodeType):
        return {
            "code_name": value.co_name,
            "code_bytes": value.co_code.hex(),
            "constants": _canonical(value.co_consts),
            "names": list(value.co_names),
            "variables": list(value.co_varnames),
        }
    if callable(value):
        function = getattr(value, "__func__", value)
        code = getattr(function, "__code__", None)
        closure = getattr(function, "__closure__", None) or ()
        closure_values = []
        for cell in closure:
            try:
                closure_values.append(_canonical(cell.cell_contents))
            except ValueError:
                closure_values.append("<empty>")
        try:
            source = inspect.getsource(function)
        except (OSError, TypeError, IOError):
            source = None
        return {
            "callable_type": f"{type(function).__module__}.{type(function).__qualname__}",
            "module": getattr(function, "__module__", None),
            "qualname": getattr(function, "__qualname__", None),
            "source_sha256": hashlib.sha256(source.encode("utf-8")).hexdigest() if source else None,
            "code": _canonical(code) if code is not None else None,
            "defaults": _canonical(getattr(function, "__defaults__", None)),
            "closure": closure_values,
            "object_state": _canonical(getattr(function, "__dict__", {})),
        }
    state = getattr(value, "__dict__", None)
    if isinstance(state, dict) and state:
        return {
            "object_type": f"{type(value).__module__}.{type(value).__qualname__}",
            "state": _canonical(state),
        }
    return {"object_type": f"{type(value).__module__}.{type(value).__qualname__}"}


def runtime_context_key(
    *,
    parameters: Mapping[str, Any],
    config: Mapping[str, Any],
    pilot: Mapping[str, Any],
    pybamm: Any,
) -> str:
    """Hash every invariant that can change this discretized 11D runtime."""
    solver = pilot["solver"]
    if solver.get("class") != "CasadiSolver":
        raise ValueError("11D runtime cache requires the configured CasadiSolver class")
    required_solver_fields = {
        "class", "mode", "rtol", "atol", "return_solution_if_failed_early", "var_pts"
    }
    if not required_solver_fields.issubset(solver):
        raise ValueError("runtime cache solver contract is incomplete")
    if set(solver["var_pts"]) != {"x_n", "x_s", "x_p", "r_n", "r_p"}:
        raise ValueError("runtime cache var_pts grid is incomplete")

    protocol = config["protocol"]
    duration_s = 3 * int(
        3700 * protocol["nominal_capacity_ah"] / protocol["discharge_current_a"]
    )
    events = [
        f"Voltage < {protocol['lower_voltage_v']:g} [V] [experiment]",
        f"abs(Current [A]) < {protocol['cv_current_cutoff_a']:g} [A] [experiment]",
    ]
    geometry = {
        "electrode_height_m": mj1.AREA,
        "electrode_width_m": 1.0,
        "negative_thickness_m": mj1.L_N,
        "separator_thickness_m": mj1.L_S,
        "positive_thickness_m": mj1.L_P,
        "negative_particle_radius_m": mj1.RP_N,
        "positive_particle_radius_m": mj1.RP_P,
        "negative_electrolyte_porosity": mj1.EPSE_N,
        "separator_porosity": mj1.EPSE_S,
        "positive_electrolyte_porosity": mj1.EPSE_P,
    }
    payload = {
        "pybamm_version": getattr(pybamm, "__version__", None),
        "casadi_version": _package_version("casadi"),
        "model_class": "pybamm.lithium_ion.DFN",
        "model_options": _MODEL_OPTIONS,
        "geometry": geometry,
        "var_pts": solver["var_pts"],
        "fixed_and_input_parameter_functions": parameters,
        "protocol": {
            "config": protocol,
            "mode": protocol.get("mode"),
            "period_s": pilot["output_period_s"],
            "leg_duration_s": duration_s,
            "step_order": ["constant_current_discharge", "constant_voltage_discharge"],
            "termination_events": events,
            "temperature_k": protocol["temperature_k"],
        },
        "solver": {
            "class": "pybamm.CasadiSolver",
            "settings": solver,
            "return_solution_if_failed_early": solver["return_solution_if_failed_early"],
            "root_method": "pybamm.CasadiAlgebraicSolver",
            "solver_defaults": {
                "dt_max_s": 600,
                "max_step_decrease_count": 10,
                "perturb_algebraic_initial_conditions": False,
            },
        },
        "initial_state_and_chemistry_mode": config.get("initial_state"),
        "prior_definition": config.get("prior"),
        "dynamic_input_names": INPUT_PARAMETER_NAMES,
    }
    packed = json.dumps(_canonical(payload), sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(packed.encode("utf-8")).hexdigest()


def _package_version(name: str) -> str | None:
    try:
        from importlib.metadata import version

        return version(name)
    except Exception:
        return None


def install_runtime_timing(simulation: Any, state: dict[str, Any]) -> None:
    """Time discretization and solver setup/compilation without touching equations."""
    if not state.get("build_wrapper_installed"):
        original_build = simulation.build_for_experiment

        def timed_build(*args, **kwargs):
            started = perf_counter()
            try:
                return original_build(*args, **kwargs)
            finally:
                profile = state.get("active_profile")
                if profile is not None:
                    profile["model_build_and_discretization_s"] += perf_counter() - started
                _instrument_solvers(simulation, state)

        simulation.build_for_experiment = timed_build
        state["build_wrapper_installed"] = True
    _instrument_solvers(simulation, state)


def _instrument_solvers(simulation: Any, state: dict[str, Any]) -> None:
    solver_map = getattr(simulation, "steps_to_built_solvers", None)
    solvers = list(solver_map.values()) if isinstance(solver_map, Mapping) else []
    experiment_solver = getattr(simulation, "_built_experiment_solver", None)
    if experiment_solver is not None:
        solvers.append(experiment_solver)
    instrumented = state.setdefault("instrumented_solver_ids", set())
    for solver in solvers:
        if id(solver) in instrumented:
            continue
        instrumented.add(id(solver))
        for method_name in ("set_up", "create_integrator"):
            original = getattr(solver, method_name, None)
            if original is None:
                continue

            def timed_method(*args, _original=original, **kwargs):
                profile = state.get("active_profile")
                if profile is None:
                    return _original(*args, **kwargs)
                started = perf_counter()
                try:
                    return _original(*args, **kwargs)
                finally:
                    profile["solver_setup_s"] += perf_counter() - started

            setattr(solver, method_name, timed_method)


class DFNRuntimeCache:
    """Single-context, process-local cache for serial 11D DFN evaluations."""

    def __init__(self) -> None:
        self._entries: dict[str, dict[str, Any]] = {}
        self._lock = threading.RLock()
        self._execution_lock = threading.RLock()
        self._hits = 0
        self._misses = 0
        self._evictions = 0

    def acquire(
        self, context_key: str, factory: Callable[[], dict[str, Any]]
    ) -> tuple[dict[str, Any], bool]:
        with self._lock:
            entry = self._entries.get(context_key)
            if entry is not None:
                self._hits += 1
                return entry, True
            # Build before replacing a working different-context runtime. A failed
            # factory leaves the existing cache untouched and never installs partial state.
            entry = factory()
            if self._entries:
                self._entries.clear()
                self._evictions += 1
            entry["context_key"] = context_key
            self._entries[context_key] = entry
            self._misses += 1
            return entry, False

    def discard(self, context_key: str, entry: dict[str, Any]) -> bool:
        """Evict a failed runtime only if it is still the matching cached object."""
        with self._lock:
            if self._entries.get(context_key) is not entry:
                return False
            del self._entries[context_key]
            self._evictions += 1
            return True

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()

    def snapshot(self) -> dict[str, int]:
        with self._lock:
            return {
                "entries": len(self._entries),
                "hits": self._hits,
                "misses": self._misses,
                "evictions": self._evictions,
            }

    @contextmanager
    def exclusive_execution(self):
        """Serialize access to mutable PyBaMM Simulation/Solver objects."""
        with self._execution_lock:
            yield


DEFAULT_DFN_RUNTIME_CACHE = DFNRuntimeCache()
