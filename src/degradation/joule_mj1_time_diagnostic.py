"""Observe PyBaMM 26.4.3 Solution time-validation failures without repairing them."""

from __future__ import annotations

from contextlib import contextmanager
import inspect
import logging
import math
import threading
from typing import Any, Callable, Iterator

import numpy as np


_PYBAMM_VERSION = "26.4.3"
_SCAN_CHUNK_SIZE = 1024
_CALL_FRAME_SCAN_LIMIT = 48
_CALL_CONTEXT_EDGE_POINTS = 2
_PATCH_LOCK = threading.Lock()
_LOGGER = logging.getLogger(__name__)


def _json_name(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, str):
        return value
    return str(value)


def _scalar(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        if value.size != 1:
            raise TypeError("time entry is not scalar")
        return value.item()
    full = getattr(value, "full", None)
    if callable(full):
        array = np.asarray(full())
        if array.size != 1:
            raise TypeError("time entry is not scalar")
        return array.item()
    return value


def _number_record(value: Any) -> dict[str, Any]:
    try:
        value = _scalar(value)
        if isinstance(value, bool):
            return {"value": value, "hex": None, "finite": True}
        if isinstance(value, int):
            return {"value": value, "hex": hex(value), "finite": True}
        if isinstance(value, float):
            finite = math.isfinite(value)
            return {
                "value": value if finite else None,
                "hex": value.hex() if finite else str(value).lower(),
                "finite": finite,
            }
        if isinstance(value, np.floating):
            finite = bool(np.isfinite(value))
            if value.dtype.itemsize <= 8:
                exact = float(value)
                return {
                    "value": exact if finite else None,
                    "hex": exact.hex() if finite else str(value).lower(),
                    "finite": finite,
                }
            return {
                "value": None,
                "hex": np.format_float_scientific(value, unique=True),
                "finite": finite,
            }
    except Exception:
        pass
    return {"value": None, "hex": None, "finite": None}


def _unavailable(reason: str) -> dict[str, Any]:
    return {"available": False, "reason": reason}


def _context_number_record(value: Any) -> dict[str, Any]:
    if not isinstance(value, (bool, int, float, np.bool_, np.integer, np.floating)):
        return _unavailable("unsupported_numeric_type")
    return {"available": True, **_number_record(value)}


def _array_summary(value: Any) -> dict[str, Any]:
    if (
        not isinstance(value, np.ndarray)
        or value.ndim != 1
        or value.dtype.kind not in "biuf"
    ):
        return _unavailable("unsupported_time_array")
    length = int(value.size)

    def points(indices):
        return [
            {"index": index, "time": _context_number_record(value[index])}
            for index in indices
        ]

    return {
        "available": True,
        "dtype": str(value.dtype),
        "length": length,
        "head": points(range(min(_CALL_CONTEXT_EDGE_POINTS, length))),
        "tail": points(range(max(0, length - _CALL_CONTEXT_EDGE_POINTS), length)),
    }


def _solution_summary(solution: Any) -> tuple[dict[str, Any], Any, Any]:
    solution_type = type(solution)
    if (
        solution_type.__module__ != "pybamm.solvers.solution"
        or solution_type.__name__ not in {"Solution", "EmptySolution"}
    ):
        return _unavailable("operand_not_registered_pybamm_solution"), None, None
    segments = solution.all_ts
    if not isinstance(segments, (list, tuple)):
        return _unavailable("all_ts_not_a_segment_sequence"), None, None
    if not segments:
        return _unavailable("all_ts_has_no_segments"), None, None

    first_segment, last_segment = segments[0], segments[-1]
    first_info = _array_summary(first_segment)
    last_info = first_info if len(segments) == 1 else _array_summary(last_segment)
    first = (
        first_segment[0]
        if isinstance(first_segment, np.ndarray) and first_segment.size
        else None
    )
    last = (
        last_segment[-1]
        if isinstance(last_segment, np.ndarray) and last_segment.size
        else None
    )
    return {
        "available": True,
        "segment_count": len(segments),
        "first_segment": first_info,
        "last_segment": last_info,
    }, first, last


def _solution_addition_context(frame: Any) -> dict[str, Any]:
    local_values = frame.f_locals
    self_summary, _self_first, self_last = _solution_summary(local_values.get("self"))
    other_summary, other_first, _ = _solution_summary(local_values.get("other"))
    if all(isinstance(value, (bool, int, float, np.bool_, np.integer, np.floating))
           for value in (other_first, self_last)):
        comparison = {
            "available": True,
            "other_first_eq_self_last": bool(other_first == self_last),
            "other_first_lt_self_last": bool(other_first < self_last),
            "other_first_le_self_last": bool(other_first <= self_last),
        }
    else:
        comparison = _unavailable("boundary_operand_unavailable")
    return {
        "available": True,
        "source": {"module": "pybamm.solvers.solution", "function": "__add__",
                   "line": int(frame.f_lineno)},
        "self": self_summary,
        "other": other_summary,
        "boundary_comparison": comparison,
    }


def _safe_window_context(frame: Any) -> dict[str, Any]:
    local_values = frame.f_locals
    values = {}
    for key in ("t", "dt", "dt_max", "count", "first_ts_solved"):
        values[key] = (
            _context_number_record(local_values[key])
            if key in local_values else _unavailable("local_not_found")
        )
    values["t_window"] = (
        _array_summary(local_values["t_window"])
        if "t_window" in local_values else _unavailable("local_not_found")
    )
    return {
        "available": True,
        "source": {"module": "pybamm.solvers.casadi_solver",
                   "function": "_integrate_single", "line": int(frame.f_lineno)},
        "locals": values,
    }


def _capture_call_context() -> dict[str, Any]:
    result = {key: _unavailable("registered_frame_not_found") for key in (
        "solution_addition", "casadi_safe_window",
    )}
    current_frame = None
    cursor = None
    next_cursor = None
    addition_frame = None
    safe_frame = None
    depth = 0
    try:
        current_frame = inspect.currentframe()
        if current_frame is None:
            return {
                "solution_addition": _unavailable("current_frame_unavailable"),
                "casadi_safe_window": _unavailable("current_frame_unavailable"),
            }
        cursor = current_frame.f_back
        while cursor is not None and depth < _CALL_FRAME_SCAN_LIMIT:
            depth += 1
            module_name = cursor.f_globals.get("__name__")
            function_name = cursor.f_code.co_name
            if (
                addition_frame is None
                and module_name == "pybamm.solvers.solution"
                and function_name == "__add__"
            ):
                addition_frame = cursor
                try:
                    result["solution_addition"] = _solution_addition_context(cursor)
                except Exception as error:
                    result["solution_addition"] = _unavailable(
                        f"operand_context_failed:{type(error).__name__}"
                    )
            elif (
                safe_frame is None
                and module_name == "pybamm.solvers.casadi_solver"
                and function_name == "_integrate_single"
            ):
                safe_frame = cursor
                try:
                    result["casadi_safe_window"] = _safe_window_context(cursor)
                except Exception as error:
                    result["casadi_safe_window"] = _unavailable(
                        f"safe_window_context_failed:{type(error).__name__}"
                    )
            if addition_frame is not None and safe_frame is not None:
                break
            next_cursor = cursor.f_back
            cursor = next_cursor
            next_cursor = None

        if cursor is not None and depth >= _CALL_FRAME_SCAN_LIMIT:
            if addition_frame is None:
                result["solution_addition"] = _unavailable("frame_scan_limit_reached")
            if safe_frame is None:
                result["casadi_safe_window"] = _unavailable("frame_scan_limit_reached")
        return result
    except Exception as error:
        failure_reason = f"frame_scan_failed:{type(error).__name__}"
        for key in result:
            if not result[key].get("available", False):
                result[key] = _unavailable(failure_reason)
        return result
    finally:
        del next_cursor, cursor, current_frame, addition_frame, safe_frame


def _numeric_chunk(segment: Any, start: int, stop: int) -> np.ndarray:
    chunk = segment[start:stop]
    full = getattr(chunk, "full", None)
    if callable(full):
        chunk = full()
    result = np.asarray(chunk)
    if result.ndim != 1:
        if result.size != stop - start:
            raise TypeError("time segment is not one-dimensional numeric data")
        result = result.reshape(-1)
    if result.size != stop - start:
        raise TypeError("time segment slice has an unexpected size")
    return result


def _segment_info(segment: Any, index: int) -> tuple[dict[str, Any], dict[str, Any] | None]:
    length = len(segment)
    finite: bool | None = True
    first_bad_pair = None
    try:
        for start in range(0, length, _SCAN_CHUNK_SIZE):
            stop = min(length, start + _SCAN_CHUNK_SIZE)
            chunk = _numeric_chunk(segment, start, stop)
            finite_chunk = np.isfinite(chunk)
            if not bool(np.all(finite_chunk)):
                finite = False
            if length > 1:
                pair_start = max(0, start - 1)
                pair_stop = min(length, stop + 1)
                pairs = _numeric_chunk(segment, pair_start, pair_stop)
                pair_ok = pairs[:-1] <= pairs[1:]
                bad = np.flatnonzero(~pair_ok)
                if bad.size and first_bad_pair is None:
                    left_index = pair_start + int(bad[0])
                    first_bad_pair = {
                        "left_index": left_index,
                        "right_index": left_index + 1,
                        "left": segment[left_index],
                        "right": segment[left_index + 1],
                    }
    except Exception:
        finite = None

    head_indices = list(range(min(2, length)))
    tail_indices = list(range(max(0, length - 2), length))
    summary = {
        "index": index,
        "length": length,
        "finite": finite,
        "head": [
            {"point_index": point_index, "time": _number_record(segment[point_index])}
            for point_index in head_indices
        ],
        "tail": [
            {"point_index": point_index, "time": _number_record(segment[point_index])}
            for point_index in tail_indices
        ],
    }
    return summary, first_bad_pair


def _diagnostic_event(ts: Any, name: Any, error: ValueError) -> dict[str, Any]:
    try:
        segments = ts if isinstance(ts, (list, tuple)) else list(ts)
        segment_count = len(segments)
    except Exception:
        segments = []
        segment_count = None

    summaries = []
    finite_segment_count = 0
    nonfinite_segment_count = 0
    unknown_segment_count = 0
    nonfinite_segment_indices_sample = []
    first_violation = None
    previous_nonempty = None
    violation_segment_indices = set()

    for index, segment in enumerate(segments):
        try:
            info, bad_pair = _segment_info(segment, index)
        except Exception:
            info, bad_pair = {
                "index": index,
                "length": None,
                "finite": None,
                "head": [],
                "tail": [],
            }, None
        if info["finite"] is True:
            finite_segment_count += 1
        elif info["finite"] is False:
            nonfinite_segment_count += 1
            if len(nonfinite_segment_indices_sample) < 8:
                nonfinite_segment_indices_sample.append(index)
        else:
            unknown_segment_count += 1

        if first_violation is None and bad_pair is not None:
            left_index = bad_pair["left_index"]
            right_index = bad_pair["right_index"]
            left = bad_pair["left"]
            right = bad_pair["right"]
            first_violation = {
                "kind": "within_segment_not_nondecreasing",
                "left": {
                    "segment_index": index,
                    "point_index": left_index,
                    "time": _number_record(left),
                },
                "right": {
                    "segment_index": index,
                    "point_index": right_index,
                    "time": _number_record(right),
                },
                "difference": _number_record(right - left),
            }
            violation_segment_indices.add(index)

        length = info["length"]
        if length:
            try:
                current_first = segment[0]
                current_last = segment[length - 1]
                if first_violation is None and previous_nonempty is not None:
                    previous_index, previous_last = previous_nonempty
                    if bool(current_first <= previous_last):
                        first_violation = {
                            "kind": "cross_segment_not_strictly_increasing",
                            "left": {
                                "segment_index": previous_index,
                                "point_index": len(segments[previous_index]) - 1,
                                "time": _number_record(previous_last),
                            },
                            "right": {
                                "segment_index": index,
                                "point_index": 0,
                                "time": _number_record(current_first),
                            },
                            "difference": _number_record(current_first - previous_last),
                        }
                        violation_segment_indices.update((previous_index, index))
                previous_nonempty = (index, current_last)
            except Exception:
                previous_nonempty = None

        if index in (0, segment_count - 1):
            summaries.append(info)

    if first_violation is not None:
        for index in sorted(violation_segment_indices):
            if all(summary["index"] != index for summary in summaries):
                summaries.append(_segment_info(segments[index], index)[0])
        summaries.sort(key=lambda summary: summary["index"])

    return {
        "event": "pybamm_solution_time_validation_failure",
        "exception_type": type(error).__name__,
        "exception_message": str(error),
        "name": _json_name(name),
        "segment_count": segment_count,
        "finite_summary": {
            "finite_segment_count": finite_segment_count,
            "nonfinite_segment_count": nonfinite_segment_count,
            "unknown_segment_count": unknown_segment_count,
            "nonfinite_segment_indices_sample": nonfinite_segment_indices_sample,
            "nonfinite_segment_indices_truncated": nonfinite_segment_count > 8,
        },
        "segment_summaries": summaries,
        "first_violation": first_violation,
    }


def _log_secondary_observer_error(error: Exception) -> None:
    try:
        _LOGGER.error(
            "Solution-time diagnostic observer failed; original ValueError remains primary",
            exc_info=(type(error), error, error.__traceback__),
        )
    except Exception:
        pass


@contextmanager
def capture_solution_time_failure(
    on_failure: Callable[[dict[str, Any]], None],
) -> Iterator[None]:
    """Temporarily observe PyBaMM 26.4.3 sorted-time validation failures.

    This process-wide class patch is deliberately limited to one non-nested,
    non-parallel context at a time. It records diagnostics only: the original
    validation method and its ValueError are left untouched.
    """
    if not callable(on_failure):
        raise TypeError("on_failure must be callable")
    if not _PATCH_LOCK.acquire(blocking=False):
        raise RuntimeError("solution-time capture does not support nested or parallel use")

    installed = False
    try:
        import pybamm

        if getattr(pybamm, "__version__", None) != _PYBAMM_VERSION:
            raise RuntimeError(
                f"solution-time capture requires PyBaMM {_PYBAMM_VERSION}"
            )
        solution_type = pybamm.Solution
        original_descriptor = solution_type.__dict__.get("_ensure_sorted_t")
        if not isinstance(original_descriptor, staticmethod):
            raise RuntimeError(
                "PyBaMM Solution._ensure_sorted_t is not the registered staticmethod"
            )
        original_method = original_descriptor.__func__

        def observed_ensure_sorted_t(ts, name):
            try:
                return original_method(ts, name)
            except ValueError as error:
                try:
                    event = _diagnostic_event(ts, name, error)
                except Exception as diagnostic_error:
                    event = {
                        "event": "pybamm_solution_time_validation_failure",
                        "exception_type": type(error).__name__,
                        "exception_message": str(error),
                        "name": _json_name(name),
                        "segment_count": None,
                        "finite_summary": {
                            "finite_segment_count": None,
                            "nonfinite_segment_count": None,
                            "unknown_segment_count": None,
                            "nonfinite_segment_indices_sample": [],
                            "nonfinite_segment_indices_truncated": False,
                        },
                        "segment_summaries": [],
                        "first_violation": None,
                        "diagnostic_error_type": type(diagnostic_error).__name__,
                        "diagnostic_error_message": str(diagnostic_error),
                    }
                    _log_secondary_observer_error(diagnostic_error)
                try:
                    event["call_context"] = _capture_call_context()
                except Exception as context_error:
                    _log_secondary_observer_error(context_error)
                    reason = f"context_capture_failed:{type(context_error).__name__}"
                    event["call_context"] = {
                        "solution_addition": _unavailable(reason),
                        "casadi_safe_window": _unavailable(reason),
                    }
                try:
                    on_failure(event)
                except Exception as observer_error:
                    _log_secondary_observer_error(observer_error)
                raise

        setattr(solution_type, "_ensure_sorted_t", staticmethod(observed_ensure_sorted_t))
        installed = True
        yield
    finally:
        try:
            if installed:
                setattr(solution_type, "_ensure_sorted_t", original_descriptor)
        finally:
            _PATCH_LOCK.release()
