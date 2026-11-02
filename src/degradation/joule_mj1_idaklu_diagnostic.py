"""Bounded IDAKLU step stderr observations and post-error native snapshots."""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import contextmanager
from functools import wraps
import hashlib
import json
import math
import numbers
import os
import re
import stat
import threading
import time
from typing import Any

import numpy as np


_VERSION = "26.4.3"
_MAX_FRAMES, _MAX_STATES, _MAX_TIME_TAIL, _MAX_SLICES = 48, 512, 8, 64
_SCHEMA = "joule_mj1_idaklu_failure_context.v1"
_STEP_STDERR_SCHEMA = "joule_mj1_idaklu_step_stderr.v1"
_MAX_STEP_STDERR_BYTES = 1024 * 1024
_STEP_STDERR_CONTEXT_LOCK = threading.Lock()
_NATIVE_IC_PATTERN = re.compile(
    r"\bIDACalcIC(?:B)?\b|\bIDAICFailFlag\b|\bconsistent\s+initial\s+conditions?\b", re.IGNORECASE
)


def _json_snapshot(value: Any, field_name: str) -> Any:
    try:
        encoded = json.dumps(value, allow_nan=False, separators=(",", ":"))
        return json.loads(encoded)
    except (TypeError, ValueError) as error:
        raise TypeError(f"{field_name} must be JSON-compatible finite data") from error


def _step_stderr_terminal(
    *,
    context_identity: dict[str, Any],
    callback_step_identity: Any,
    pid: int,
    call_ordinal: int,
    started_monotonic_ns: int,
    step_status: str,
    stderr_fd: int,
    stderr_read_fd: int,
    start_stat: os.stat_result,
    start_offset: int,
    max_capture_bytes: int,
) -> dict[str, Any]:
    record = {
        "schema": _STEP_STDERR_SCHEMA,
        "event": "terminal",
        "step_status": step_status,
        "context_identity": context_identity,
        "callback_step_identity": callback_step_identity,
        "pid": pid,
        "call_ordinal": call_ordinal,
        "started_monotonic_ns": started_monotonic_ns,
        "ended_monotonic_ns": time.monotonic_ns(),
    }
    try:
        end_stat = os.fstat(stderr_fd)
        if (end_stat.st_dev, end_stat.st_ino) != (start_stat.st_dev, start_stat.st_ino):
            raise RuntimeError("stderr file identity changed during solver step")
        end_offset = int(end_stat.st_size)
        if end_offset < start_offset:
            raise RuntimeError("stderr file size decreased during solver step")
        new_bytes = end_offset - start_offset
        captured_bytes = min(new_bytes, max_capture_bytes)
        capture_window_start = end_offset - captured_bytes
        payload = os.pread(stderr_read_fd, captured_bytes, capture_window_start)
        if len(payload) != captured_bytes:
            raise RuntimeError("stderr capture window changed while it was being read")
        capture_truncated = new_bytes > captured_bytes
        text = payload.decode("utf-8", errors="replace")
        has_native_ic_pattern = bool(_NATIVE_IC_PATTERN.search(text))
        if has_native_ic_pattern:
            ic_pattern_status = "present"
        elif capture_truncated:
            ic_pattern_status = "unknown_truncated"
        else:
            ic_pattern_status = "not_observed"
        record["stderr"] = {
            "device": int(start_stat.st_dev),
            "inode": int(start_stat.st_ino),
            "start_offset": start_offset,
            "end_offset": end_offset,
            "capture_window_start": capture_window_start,
            "capture_window_end": end_offset,
            "new_bytes": new_bytes,
            "captured_bytes": captured_bytes,
            "capture_truncated": capture_truncated,
            "sha256": hashlib.sha256(payload).hexdigest(),
            "text": text,
            "native_ic_pattern_present": ic_pattern_status,
            "association_scope": "python_BaseSolver.step_call_window",
            "native_ic_call_count_observed": False,
        }
    except Exception as error:
        record["stderr"] = {
            "device": int(start_stat.st_dev),
            "inode": int(start_stat.st_ino),
            "start_offset": start_offset,
            "capture_status": "unavailable",
            "capture_error": type(error).__name__,
            "native_ic_pattern_present": "unknown",
            "association_scope": "python_BaseSolver.step_call_window",
            "native_ic_call_count_observed": False,
        }
    return record


@contextmanager
def observe_idaklu_step_stderr(
    pybamm_module: Any,
    *,
    get_step_identity,
    publish_record,
    context_identity: Mapping[str, Any],
    stderr_fd: int = 2,
    max_capture_bytes: int = 65536,
):
    """Record bounded stderr bytes emitted during Python IDAKLU ``step`` calls.

    The context changes only ``BaseSolver.step`` dispatch. It reads a regular
    stderr file through a separate ``/proc/self/fd`` descriptor and never
    redirects, seeks, truncates, or replays writes to the original descriptor.
    """
    if not _STEP_STDERR_CONTEXT_LOCK.acquire(blocking=False):
        raise RuntimeError("an IDAKLU step stderr observer context is already active")

    stderr_read_fd = None
    base_solver_type = None
    original_step_descriptor = None
    had_own_step = False
    patched = False
    try:
        if getattr(pybamm_module, "__version__", None) != _VERSION:
            raise RuntimeError(f"IDAKLU step stderr observation requires PyBaMM {_VERSION}")
        base_solver_type = getattr(pybamm_module, "BaseSolver", None)
        idaklu_solver_type = getattr(pybamm_module, "IDAKLUSolver", None)
        if not isinstance(base_solver_type, type) or not isinstance(idaklu_solver_type, type):
            raise TypeError("PyBaMM BaseSolver and IDAKLUSolver types are required")
        if not issubclass(idaklu_solver_type, base_solver_type):
            raise TypeError("PyBaMM IDAKLUSolver must inherit BaseSolver")
        if not callable(getattr(base_solver_type, "step", None)):
            raise TypeError("PyBaMM BaseSolver.step is unavailable")
        if not callable(get_step_identity) or not callable(publish_record):
            raise TypeError("get_step_identity and publish_record must be callable")
        if not isinstance(context_identity, Mapping):
            raise TypeError("context_identity must be a mapping")
        context_values = dict(context_identity)
        if not all(isinstance(key, str) for key in context_values):
            raise TypeError("context_identity keys must be strings")
        context_copy = _json_snapshot(context_values, "context_identity")
        if isinstance(stderr_fd, bool) or not isinstance(stderr_fd, int) or stderr_fd < 0:
            raise ValueError("stderr_fd must be a nonnegative integer file descriptor")
        if (isinstance(max_capture_bytes, bool) or not isinstance(max_capture_bytes, int)
                or not 1 <= max_capture_bytes <= _MAX_STEP_STDERR_BYTES):
            raise ValueError(
                f"max_capture_bytes must be an integer from 1 to {_MAX_STEP_STDERR_BYTES}"
            )

        try:
            start_stat = os.fstat(stderr_fd)
        except OSError as error:
            raise RuntimeError("stderr_fd is not readable for preflight") from error
        if not stat.S_ISREG(start_stat.st_mode):
            raise RuntimeError("stderr_fd must refer to a readable regular file")
        proc_fd_path = f"/proc/self/fd/{stderr_fd}"
        try:
            stderr_read_fd = os.open(
                proc_fd_path, os.O_RDONLY | getattr(os, "O_CLOEXEC", 0)
            )
            read_stat = os.fstat(stderr_read_fd)
        except OSError as error:
            raise RuntimeError("stderr_fd cannot be opened read-only for preflight") from error
        if (read_stat.st_dev, read_stat.st_ino) != (start_stat.st_dev, start_stat.st_ino):
            raise RuntimeError("read-only stderr descriptor does not match stderr_fd")

        start_offset = int(start_stat.st_size)
        original_step_descriptor = base_solver_type.__dict__.get("step")
        had_own_step = "step" in base_solver_type.__dict__
        original_step = getattr(base_solver_type, "step")
        call_ordinal = 0
        step_call_lock = threading.Lock()

        @wraps(original_step)
        def observed_step(solver, *args, **kwargs):
            nonlocal call_ordinal
            if not isinstance(solver, idaklu_solver_type):
                return original_step(solver, *args, **kwargs)
            if not step_call_lock.acquire(blocking=False):
                raise RuntimeError("concurrent IDAKLU step calls are not supported by observer")
            try:
                callback_identity = _json_snapshot(
                    get_step_identity(solver, args, kwargs), "callback step identity"
                )
                step_start_stat = os.fstat(stderr_fd)
                if (step_start_stat.st_dev, step_start_stat.st_ino) != (
                    start_stat.st_dev, start_stat.st_ino
                ):
                    raise RuntimeError("stderr file identity changed before solver step")
                step_start_offset = int(step_start_stat.st_size)
                call_ordinal += 1
                ordinal = call_ordinal
                pid = os.getpid()
                started_ns = time.monotonic_ns()
                started_record = {
                    "schema": _STEP_STDERR_SCHEMA,
                    "event": "started",
                    "context_identity": context_copy,
                    "callback_step_identity": callback_identity,
                    "pid": pid,
                    "call_ordinal": ordinal,
                    "started_monotonic_ns": started_ns,
                    "stderr": {
                        "device": int(start_stat.st_dev),
                        "inode": int(start_stat.st_ino),
                        "start_offset": step_start_offset,
                        "max_capture_bytes": max_capture_bytes,
                    },
                }
                # A failed start publish is a preflight failure: do not call step.
                publish_record(started_record)
                try:
                    result = original_step(solver, *args, **kwargs)
                except BaseException:
                    try:
                        terminal = _step_stderr_terminal(
                            context_identity=context_copy,
                            callback_step_identity=callback_identity,
                            pid=pid,
                            call_ordinal=ordinal,
                            started_monotonic_ns=started_ns,
                            step_status="raised",
                            stderr_fd=stderr_fd,
                            stderr_read_fd=stderr_read_fd,
                            start_stat=step_start_stat,
                            start_offset=step_start_offset,
                            max_capture_bytes=max_capture_bytes,
                        )
                        publish_record(terminal)
                    except BaseException:
                        pass
                    raise
                try:
                    terminal = _step_stderr_terminal(
                        context_identity=context_copy,
                        callback_step_identity=callback_identity,
                        pid=pid,
                        call_ordinal=ordinal,
                        started_monotonic_ns=started_ns,
                        step_status="returned",
                        stderr_fd=stderr_fd,
                        stderr_read_fd=stderr_read_fd,
                        start_stat=step_start_stat,
                        start_offset=step_start_offset,
                        max_capture_bytes=max_capture_bytes,
                    )
                    publish_record(terminal)
                except Exception:
                    pass
                return result
            finally:
                step_call_lock.release()

        setattr(base_solver_type, "step", observed_step)
        patched = True
        yield
    finally:
        try:
            if patched:
                if had_own_step:
                    setattr(base_solver_type, "step", original_step_descriptor)
                else:
                    delattr(base_solver_type, "step")
        finally:
            try:
                if stderr_read_fd is not None:
                    os.close(stderr_read_fd)
            finally:
                _STEP_STDERR_CONTEXT_LOCK.release()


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
