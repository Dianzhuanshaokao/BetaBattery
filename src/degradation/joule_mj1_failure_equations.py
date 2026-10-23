"""Bounded equation evaluation on one captured PyBaMM native state row."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
import numbers
from typing import Any

import numpy as np

from degradation.joule_mj1_idaklu_diagnostic import _model


_VERSION = "26.4.3"
_SCHEMA = "joule_mj1_failure_equations_audit.v1"
_MAX_STATES, _MAX_VARIABLES = 512, 32


def _finite(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, numbers.Real) or not math.isfinite(float(value)):
        raise ValueError("expected a finite real number")
    return float(value)


def _metadata(info: Any, label: str, state_count: int) -> list[dict[str, Any]]:
    if (not isinstance(info, Mapping) or "state_count_error" in info or "y_slices_error" in info
            or info.get("available") is not True):
        raise ValueError(f"{label} model metadata is unavailable or incomplete")
    if info.get("y_slices_truncated") is not False:
        raise ValueError(f"{label} y_slices are truncated")
    entries = info.get("y_slices")
    if not isinstance(entries, list) or len(entries) > 64:
        raise ValueError(f"{label} y_slices are unavailable or over the bound")
    for entry in entries:
        if (not isinstance(entry, Mapping) or not isinstance(entry.get("name"), str)
                or any(k in entry for k in ("slices_error", "slices_truncated"))):
            raise ValueError(f"{label} y_slices contain errors or truncation")
        if any(not isinstance(entry.get(k), Mapping) or "error" in entry[k]
               for k in ("scale", "reference")):
            raise ValueError(f"{label} y_slices contain invalid scale/reference metadata")
        parts = entry.get("slices")
        if not isinstance(parts, list) or not parts:
            raise ValueError(f"{label} y_slices contain an empty slice list")
        for part in parts:
            if not isinstance(part, Mapping):
                raise ValueError(f"{label} y_slices contain an invalid slice")
            start, stop, step = part.get("start"), part.get("stop"), part.get("step")
            if (isinstance(start, bool) or not isinstance(start, numbers.Integral)
                    or isinstance(stop, bool) or not isinstance(stop, numbers.Integral)
                    or int(start) < 0 or int(stop) < int(start) or int(stop) > state_count
                    or step not in (None, 1)):
                raise ValueError(f"{label} y_slices contain an invalid range")
    return entries


def _array(value: Any, label: str, *, vector: bool = False) -> np.ndarray:
    array = np.asarray(value)
    if array.size > _MAX_STATES:
        raise ValueError(f"{label} exceeds the state bound")
    if array.dtype.kind not in {"f", "i", "u"} or array.dtype.itemsize > 8:
        raise ValueError(f"{label} is not a supported numeric array")
    if vector and (array.ndim > 2 or (array.ndim == 2 and 1 not in array.shape)):
        raise ValueError(f"{label} is not a vector")
    return np.asarray(array, dtype=np.float64).reshape(-1).copy()


def _stats(values: np.ndarray, include_values: bool = True) -> dict[str, Any]:
    finite = np.isfinite(values)
    selected = values[finite]
    out = {"size": int(values.size), "finite_count": int(selected.size),
           "nonfinite_count": int(values.size - selected.size)}
    out.update({"minimum": float(np.min(selected)), "maximum": float(np.max(selected)),
                "max_abs": float(np.max(np.abs(selected)))} if selected.size else
               {"minimum": None, "maximum": None, "max_abs": None})
    if include_values:
        out["values"] = [float(x) if ok else None for x, ok in zip(values, finite, strict=True)]
    return out


def _unavailable(reason: str, **details: Any) -> dict[str, Any]:
    return {"available": False, "reason": reason, **details}


def _jacobian_block(pybamm: Any, g: Any, n: int, n_rhs: int,
                    t: float, y: np.ndarray, inputs: dict[str, float]) -> dict[str, Any]:
    n_alg = n - n_rhs
    if n_alg == 0:
        return _unavailable("no_algebraic_equations")
    try:
        jac = pybamm.Jacobian().jac(g, pybamm.StateVector(slice(0, n)))
    except Exception as error:
        return _unavailable("jacobian_construction_failed", exception_type=type(error).__name__)
    try:
        evaluated = jac.evaluate(t=t, y=y, inputs=inputs)
        if not hasattr(evaluated, "shape"):
            evaluated = np.asarray(evaluated)
        block = evaluated[:, n_rhs:]
        if hasattr(block, "toarray"):
            block = block.toarray()
        block = np.asarray(block, dtype=np.float64)
        if block.shape != (n_alg, n_alg):
            return _unavailable("jacobian_block_shape_mismatch", shape=list(block.shape))
    except Exception as error:
        return _unavailable("jacobian_evaluation_failed", exception_type=type(error).__name__)
    finite = bool(np.isfinite(block).all())
    info = {"shape": [int(x) for x in block.shape], "finite": finite,
            "coordinates": "derivative_wrt_raw_scaled_state",
            "matrix_semantics": "d(algebraic)/dy_alg; not IDA full Newton matrix"}
    if not finite:
        return _unavailable("nonfinite_jacobian_block", **info)
    try:
        singular = np.linalg.svd(block, compute_uv=False)
    except Exception as error:
        return _unavailable("svd_failed", **info, exception_type=type(error).__name__)
    if not np.isfinite(singular).all():
        return _unavailable("nonfinite_singular_values", **info)
    smallest = float(singular[-1]) if singular.size else 0.0
    condition = float(singular[0] / smallest) if smallest > 0 else None
    if condition is not None and not math.isfinite(condition):
        condition = None
    return {"available": True, **info, "singular_values": [float(x) for x in singular],
            "condition_number": condition}


def _variables(model: Any, names: Sequence[str], t: float, y: np.ndarray,
               inputs: dict[str, float]) -> list[dict[str, Any]]:
    results, getter = [], getattr(model, "get_processed_variable_or_event", None)
    for name in names:
        if not callable(getter):
            results.append({"name": name, "status": "unavailable", "reason": "lookup_unavailable"})
            continue
        try:
            expr = getter(name)
        except Exception:
            results.append({"name": name, "status": "unavailable", "reason": "not_found"})
            continue
        try:
            value = expr.evaluate(t=t, y=y, inputs=inputs)
            shape = [int(x) for x in np.asarray(value).shape]
            values = _array(value, f"variable {name}")
        except ValueError as error:
            reason = "value_limit_exceeded" if "state bound" in str(error) else "evaluation_failed"
            results.append({"name": name, "status": "unavailable", "reason": reason})
            continue
        except Exception:
            results.append({"name": name, "status": "unavailable", "reason": "evaluation_failed"})
            continue
        results.append({"name": name, "status": "available", "shape": shape, **_stats(values)})
    return results

def audit_native_return_state(
    *, model: Any, failure_context: Mapping[str, Any], inputs: dict[str, numbers.Real],
    variable_names: Sequence[str] = (), pybamm_module: Any = None,
) -> dict[str, Any]:
    """Evaluate one saved row; RHS is an equation right-hand side, not an ODE residual."""
    if pybamm_module is None:
        import pybamm as pybamm_module
    if getattr(pybamm_module, "__version__", None) != _VERSION:
        raise RuntimeError(f"failure equation audits require PyBaMM {_VERSION}")
    if not isinstance(failure_context, Mapping):
        raise ValueError("failure_context must be a mapping")
    if failure_context.get("schema") != "joule_mj1_idaklu_failure_context.v1":
        raise ValueError("unsupported failure_context schema")
    if failure_context.get("status") != "captured":
        raise ValueError("failure_context status must be captured")
    if getattr(model, "is_discretised", None) is not True:
        raise ValueError("model must already be discretised")

    raw = failure_context.get("raw_solution")
    if not isinstance(raw, Mapping):
        raise ValueError("failure context has no raw solution")
    flag, time, state_field = raw.get("flag"), raw.get("t"), raw.get("y")
    if (not isinstance(flag, Mapping) or flag.get("available") is not True
            or isinstance(flag.get("value"), bool)
            or not isinstance(flag.get("value"), numbers.Integral) or int(flag["value"]) >= 0):
        raise ValueError("failure context must contain a negative native flag")
    if not isinstance(time, Mapping) or not isinstance(state_field, Mapping):
        raise ValueError("failure context is missing native time or state metadata")
    try:
        t = _finite(time.get("last_value"))
    except ValueError as error:
        raise ValueError("native returned time must be finite") from error
    last = state_field.get("last_state")
    if (not isinstance(last, Mapping) or last.get("layout") != "(t, n_states)"
            or last.get("sample_scope") != "one_returned_last_time_row"):
        raise ValueError("failure context has no supported last state row")
    values = last.get("raw_scaled_values")
    if not isinstance(values, list) or not 0 < len(values) <= _MAX_STATES:
        raise ValueError("failure context state is empty or exceeds the state bound")
    state = np.asarray([_finite(x) for x in values], dtype=np.float64)
    n = len(values)

    saved = failure_context.get("model")
    count = saved.get("state_count") if isinstance(saved, Mapping) else None
    if isinstance(count, bool) or not isinstance(count, numbers.Integral) or int(count) != n:
        raise ValueError("failure context state count does not match the last row")
    saved_slices = _metadata(saved, "captured", n)
    actual = _model(model, pybamm_module)
    if actual.get("state_count") != n:
        raise ValueError("discretised model state count does not match the capture")
    actual_slices = _metadata(actual, "discretised", n)
    if actual_slices != saved_slices:
        raise ValueError("discretised model y_slices metadata does not match the capture")

    if not isinstance(inputs, dict):
        raise ValueError("inputs must be an explicit finite numeric dict")
    numeric_inputs = {}
    for name, value in inputs.items():
        if not isinstance(name, str) or not name:
            raise ValueError("inputs must have non-empty string keys")
        try:
            numeric_inputs[name] = _finite(value)
        except ValueError as error:
            raise ValueError("inputs must contain only finite numeric values") from error
    if isinstance(variable_names, str) or not isinstance(variable_names, Sequence):
        raise ValueError("variable_names must be a sequence of unique strings")
    names = list(variable_names)
    if (len(names) > _MAX_VARIABLES or any(not isinstance(x, str) or not x for x in names)
            or len(set(names)) != len(names)):
        raise ValueError("variable_names must contain at most 32 unique non-empty strings")

    y = state.reshape((-1, 1)).copy()
    y.setflags(write=False)
    rhs_expr, g = getattr(model, "concatenated_rhs", None), getattr(model, "concatenated_algebraic", None)
    if not callable(getattr(rhs_expr, "evaluate", None)) or not callable(getattr(g, "evaluate", None)):
        raise ValueError("discretised model has no evaluable RHS/algebraic expressions")
    rhs = _array(rhs_expr.evaluate(t=t, y=y, inputs=numeric_inputs), "RHS", vector=True)
    algebraic = _array(g.evaluate(t=t, y=y, inputs=numeric_inputs), "algebraic equations", vector=True)
    if rhs.size + algebraic.size != n:
        raise ValueError("RHS and algebraic vector lengths do not match the saved state count")
    if not np.array_equal(y[:, 0], state) or y.flags.writeable:
        raise RuntimeError("equation evaluation modified the read-only saved state copy")

    jacobian = _jacobian_block(pybamm_module, g, n, rhs.size, t, y, numeric_inputs)
    variables = _variables(model, names, t, y, numeric_inputs)
    if not np.array_equal(y[:, 0], state) or y.flags.writeable:
        raise RuntimeError("diagnostic evaluation modified the read-only saved state copy")
    rhs_stats, alg_stats = _stats(rhs), _stats(algebraic)
    return {
        "schema": _SCHEMA, "status": "equations_evaluated", "pybamm_version": _VERSION,
        "native_returned_time_s": t, "state_count": n, "inputs": dict(numeric_inputs),
        "rhs_semantics": "processed_differential_equation_rhs_not_ode_residual", "rhs": rhs_stats,
        "algebraic": alg_stats, "g_max_abs": alg_stats["max_abs"],
        "ode_residual": _unavailable("native_yp_not_saved"),
        "full_dae_residual": _unavailable("native_yp_not_saved"),
        "algebraic_jacobian_block": jacobian, "variables": variables,
        "parameter_truth_available": False, "verdict_emitted": False,
        "state_modified": False,
    }
