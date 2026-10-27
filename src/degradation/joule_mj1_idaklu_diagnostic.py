"""Bounded snapshots of native IDAKLU data after a PyBaMM solver error."""

from __future__ import annotations

from collections.abc import Mapping
import hashlib
import math
import numbers
import os
from typing import Any

import numpy as np


_VERSION = "26.4.3"
_MAX_FRAMES, _MAX_STATES, _MAX_TIME_TAIL, _MAX_SLICES = 48, 512, 8, 64
_SCHEMA = "joule_mj1_idaklu_failure_context.v1"


def _error(error: Exception) -> dict[str, str]:
    try:
        message = str(error)[:200]
    except Exception:
        message = type(error).__name__
    return {"exception_type": type(error).__name__, "exception_message": message}


def _field(raw: Any, name: str) -> tuple[dict[str, Any], np.ndarray | None]:
    try:
        value = getattr(raw, name)
    except AttributeError:
        return {"available": False, "reason": "attribute_missing"}, None
    except Exception as error:
        return {"available": False, "reason": "attribute_access_failed", "error": _error(error)}, None
    if not isinstance(value, np.ndarray):
        return {"available": True, "supported": False, "reason": "not_numpy_ndarray"}, None
    numeric = value.dtype.kind in {"f", "i", "u"} and value.dtype.itemsize <= 8
    return {
        "available": True,
        "supported": True,
        "shape": [int(v) for v in value.shape],
        "dtype": str(value.dtype),
        "size": int(value.size),
        "numeric_dtype": numeric,
    }, value


def _simple_scalar(value: Any, pybamm: Any) -> dict[str, Any]:
    scalar_type = getattr(pybamm, "Scalar", None)
    if isinstance(scalar_type, type) and type(value) is scalar_type:
        value = value.value
    elif not isinstance(value, numbers.Real) or isinstance(value, bool):
        return {"available": False, "reason": "not_simple_scalar_or_numeric"}
    if not isinstance(value, numbers.Real) or isinstance(value, bool):
        return {"available": False, "reason": "not_real_numeric"}
    try:
        number = float(value)
    except Exception as error:
        return {"available": False, "reason": "scalar_conversion_failed", "error": _error(error)}
    return (
        {"available": True, "value": number}
        if math.isfinite(number)
        else {"available": False, "reason": "nonfinite"}
    )


def _model(model: Any, pybamm: Any) -> dict[str, Any]:
    try:
        state_count = model.len_rhs_and_alg
        if isinstance(state_count, bool) or not isinstance(state_count, numbers.Integral):
            raise TypeError("state count is not an integer")
        state_count = int(state_count)
        if state_count < 0:
            raise ValueError("state count is negative")
        state_error = None
    except Exception as error:
        state_count, state_error = None, _error(error)

    entries, truncated = [], False
    try:
        source = model.y_slices
        if not isinstance(source, Mapping):
            raise TypeError("model.y_slices is not a mapping")
        iterator = iter(source.items())
    except Exception as error:
        iterator, state_slices_error = iter(()), type(error).__name__
    else:
        state_slices_error = None

    for _ in range(_MAX_SLICES):
        try:
            variable, slices = next(iterator)
        except StopIteration:
            break
        except Exception as error:
            state_slices_error = type(error).__name__
            break
        name = getattr(variable, "name", None)
        if not isinstance(name, str):
            name = variable if isinstance(variable, str) else None
        entry = {
            "name": None if name is None else str(name)[:160],
            "slices": [],
            "scale": {"available": False, "reason": "not_simple_scalar_or_numeric"},
            "reference": {"available": False, "reason": "not_simple_scalar_or_numeric"},
        }
        for key in ("scale", "reference"):
            try:
                entry[key] = _simple_scalar(getattr(variable, key), pybamm)
            except Exception as error:
                entry[key] = {"available": False, "reason": "access_failed", "error": _error(error)}
        if isinstance(slices, (list, tuple)):
            entry["slices"] = [
                {
                    key: int(value) if isinstance(value, numbers.Integral) and not isinstance(value, bool) else None
                    for key in ("start", "stop", "step")
                    for value in (getattr(part, key, None),)
                }
                for part in slices[:4]
            ]
            if len(slices) > 4:
                entry["slices_truncated"] = True
        else:
            entry["slices_error"] = "unsupported_slice_container"
        entries.append(entry)
    else:
        try:
            next(iterator)
            truncated = True
        except StopIteration:
            pass
        except Exception as error:
            state_slices_error = type(error).__name__

    result = {
        "available": model is not None,
        "state_count": state_count,
        "state_count_limit": _MAX_STATES,
        "y_slices": entries,
        "y_slices_truncated": truncated,
    }
    if state_error is not None:
        result["state_count_error"] = state_error
    if state_slices_error is not None:
        result["y_slices_error"] = state_slices_error
    return result


def _time(field: dict[str, Any], values: np.ndarray | None) -> None:
    field["sample_scope"] = "last_up_to_8_native_returned_samples"
    if values is None or values.ndim != 1 or values.dtype.kind != "f" or not field.get("numeric_dtype"):
        field["sample_error"] = field.get("reason", "unsupported_time_array")
        return
    if values.size == 0:
        field.update(first_value=None, first_hex=None, last_value=None, last_hex=None,
                     tail_values=[], tail_hex=[], tail_nonfinite=[], finite_count=0,
                     nonfinite_count=0)
        return

    def encode(item):
        number = float(item)
        if not math.isfinite(number):
            return None, None, "nan" if math.isnan(number) else "infinity"
        return number, number.hex(), None

    first, first_hex, _ = encode(values[0])
    tail = [encode(value) for value in values[-_MAX_TIME_TAIL:]]
    field.update(first_value=first, first_hex=first_hex, last_value=tail[-1][0],
                 last_hex=tail[-1][1], tail_values=[x[0] for x in tail],
                 tail_hex=[x[1] for x in tail], tail_nonfinite=[x[2] for x in tail],
                 finite_count=sum(x[0] is not None for x in tail),
                 nonfinite_count=sum(x[0] is None for x in tail))


def _last_state(y: np.ndarray | None, t: np.ndarray | None, count: int | None):
    if y is None:
        return None, "array_unsupported"
    if y.dtype.kind not in {"f", "i", "u"}:
        return None, "non_numeric_dtype"
    if y.dtype.itemsize > 8:
        return None, "dtype_itemsize_exceeds_8"
    if t is None or t.ndim != 1:
        return None, "time_axis_unavailable"
    if t.size == 0:
        return None, "empty_time_axis"
    if count is None or count <= 0:
        return None, "state_count_unavailable"
    if count > _MAX_STATES:
        return None, "state_limit_exceeded"
    nt = int(t.size)
    if y.shape == (nt * count,):
        row = y[(nt - 1) * count : nt * count]
    elif y.shape == (nt, count):
        row = y[-1, :]
    else:
        return None, "layout_mismatch"
    finite = np.isfinite(row)
    values = [
        (int(value) if row.dtype.kind in {"i", "u"} else float(value)) if keep else None
        for value, keep in zip(row, finite, strict=True)
    ]
    selected = row[finite]
    minimum = maximum = None
    if selected.size:
        minimum = int(np.min(selected)) if row.dtype.kind in {"i", "u"} else float(np.min(selected))
        maximum = int(np.max(selected)) if row.dtype.kind in {"i", "u"} else float(np.max(selected))
    digest = hashlib.sha256(
        str(row.dtype).encode() + b"\0" + str(tuple(row.shape)).encode() + b"\0" + row.tobytes()
    ).hexdigest()
    return {
        "layout": "(t, n_states)",
        "sample_scope": "one_returned_last_time_row",
        "raw_scaled_values": values,
        "physical_units_applied": False,
        "acceptance_check_performed": False,
        "finite_count": int(selected.size),
        "nonfinite_count": int(row.size - selected.size),
        "minimum": minimum,
        "maximum": maximum,
        "sha256": digest,
    }, "captured"


def _snapshot(frame: Any, pybamm: Any, frames: int) -> dict[str, Any]:
    local_values = frame.f_locals
    raw, model = local_values.get("sol"), local_values.get("model")
    if raw is None:
        return {"schema": _SCHEMA, "status": "frame_solution_missing", "frames_examined": frames,
                "post_process_frame_found": True}
    fields, arrays = {}, {}
    for name in ("t", "y", "yp", "y_term"):
        fields[name], arrays[name] = _field(raw, name)
    try:
        flag_value = raw.flag
        flag = {"available": True, "value": int(flag_value)} if isinstance(flag_value, numbers.Integral) and not isinstance(flag_value, bool) else {"available": False, "reason": "not_an_integer"}
    except Exception as error:
        flag = {"available": False, "reason": "attribute_access_failed", "error": _error(error)}
    if fields["t"].get("supported"):
        _time(fields["t"], arrays["t"])
    model_info = _model(model, pybamm)
    state, reason = _last_state(arrays["y"], arrays["t"], model_info["state_count"])
    fields["y"].update(last_state=state, last_state_reason=reason)
    derivative, derivative_reason = _last_state(
        arrays["yp"], arrays["t"], model_info["state_count"]
    )
    fields["yp"].update(last_state=derivative, last_state_reason=derivative_reason)
    result = {
        "schema": _SCHEMA,
        "status": "captured",
        "frames_examined": frames,
        "post_process_frame_found": True,
        "interpretation": {
            "time_values": "native returned samples; not asserted to equal failure time",
            "state_values": "raw scaled values; no physical units or acceptance check",
            "derivative_values": (
                "raw scaled derivative values at native returned samples; not a failed "
                "Newton iterate; not asserted to equal failure time; no physical residual "
                "or acceptance check"
            ),
        },
        "raw_solution": {"flag": flag, **fields},
        "model": model_info,
    }
    # Only the isolated observer build exposes this field. Installed production
    # wheels and their historical failure summaries retain the existing shape.
    try:
        native = getattr(raw, "error_test_snapshot", None)
        if native is not None:
            from .joule_mj1_idas_error_test import summarize_idas_error_test

            result["native_error_test"] = summarize_idas_error_test(
                native, model_info, solution_flag=flag.get("value")
            )
    except Exception as error:
        result["native_error_test"] = {
            "status": "unavailable", "reason": "snapshot_access_failed", "error": _error(error)
        }
    trial_path = os.environ.get("BETABATTERY_IDAS_ERROR_TRIAL_PATH")
    if trial_path:
        # This function is reached only from the original SolverError frame.
        # The reader pairs the file with this same-call native error snapshot.
        try:
            from .joule_mj1_idas_error_test import read_idas_corrected_trial

            result["native_corrected_trial"] = read_idas_corrected_trial(trial_path, result)
        except Exception as error:
            result["native_corrected_trial"] = {
                "status": "unavailable", "reason": "trial_observer_read_failed",
                "error": _error(error), "physical_acceptance_checked": False,
                "failed_Newton_state_claimed": False,
            }
    return result


def summarize_idaklu_failure(error: Exception, pybamm_module: Any) -> dict[str, Any]:
    """Summarize only the exact PyBaMM 26.4.3 IDAKLU failure frame."""
    if getattr(pybamm_module, "__version__", None) != _VERSION:
        raise RuntimeError(f"IDAKLU failure snapshots require PyBaMM {_VERSION}")
    error_type = getattr(pybamm_module, "SolverError", None)
    if not isinstance(error_type, type) or not isinstance(error, error_type):
        raise TypeError("summarize_idaklu_failure requires a PyBaMM SolverError")
    solver_type = getattr(pybamm_module, "IDAKLUSolver", None)
    code = getattr(getattr(solver_type, "_post_process_solution", None), "__code__", None)
    if code is None:
        raise RuntimeError("PyBaMM IDAKLU post-processor code is unavailable")

    tb, frame, count = error.__traceback__, None, 0
    try:
        while tb is not None and count < _MAX_FRAMES:
            count += 1
            candidate = tb.tb_frame
            if candidate.f_code is code:
                frame = candidate
                break
            tb = tb.tb_next
        if frame is None:
            return {"schema": _SCHEMA, "status": "post_process_frame_not_found",
                    "frames_examined": count, "frame_search_limit": _MAX_FRAMES,
                    "frame_search_truncated": tb is not None, "post_process_frame_found": False}
        return _snapshot(frame, pybamm_module, count)
    finally:
        frame = None
        tb = None
