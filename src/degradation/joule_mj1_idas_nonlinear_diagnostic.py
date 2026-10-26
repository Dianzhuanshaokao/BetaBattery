"""Read bounded, same-call native IDAS nonlinear-solver failure snapshots.

This is a text-only reader. It does not load a native extension, create a
solver, reconstruct a failed Newton state, or evaluate residuals or physics.
"""
from __future__ import annotations

from collections.abc import Mapping
import json
import math
import numbers
import os
import re


_PREFIX = b"BETABATTERY_IDAS_NLS_FAILURE "
_MAX_LINE_BYTES = 65536
_MAX_STATES = 512
_ARRAY_FIELDS = ("predictor_y", "predictor_yp", "correction")
_SCALAR_FIELDS = ("tn", "h", "cj")
_COUNT_FIELDS = (*_SCALAR_FIELDS, *_ARRAY_FIELDS)
_CAPTURE_STATUSES = {
    "captured",
    "state_limit",
    "unsupported_configuration",
    "vector_unavailable",
}
_RECORD_FIELDS = {
    "schema_version",
    "kind",
    "solve_call_id",
    "terminal_flag",
    "raw_nflag",
    "tn",
    "h",
    "order",
    "cj",
    "state_count",
    "capture_status",
    *_ARRAY_FIELDS,
    "nonfinite_counts",
}
_OPTIONAL_RECORD_FIELDS = {
    "nls_current_iteration",
    "nls_iteration_getter_flag",
}
_RATE_RECORD_FIELDS = {"rate_rejection"}
_RATE_SCALAR_FIELDS = (
    "current_norm",
    "initial_norm",
    "rate",
    "threshold",
    "tolerance",
)
_RATE_ARRAY_FIELDS = ("delta", "ewt")
_RATE_COUNT_FIELDS = (*_RATE_SCALAR_FIELDS, *_RATE_ARRAY_FIELDS)
_CALL_RE = re.compile(rb'"solve_call_id"\s*:\s*(\d+)')
_FLAG_RE = re.compile(rb'"terminal_flag"\s*:\s*(-?\d+)')


def _integer(value, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        raise ValueError(f"{name} must be an integer")
    return int(value)


def _finite_or_null(value, name: str) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise ValueError(f"{name} must be finite or null")
    try:
        result = float(value)
    except (OverflowError, TypeError, ValueError) as error:
        raise ValueError(f"{name} must be finite or null") from error
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite or null")
    return result


def _reject_json_constant(value: str):
    raise ValueError(f"non-standard JSON constant {value}")


def _json_integer_token(value: str):
    return -0.0 if value == "-0" else int(value)


def _qualification(status: str, **fields) -> dict:
    return {
        "status": status,
        "failed_Newton_state_claimed": False,
        "physical_acceptance_checked": False,
        "interpretation": (
            "The recorded predictor and correction buffers are raw solver internals; "
            "this reader does not reconstruct a failed Newton state, compute residuals, "
            "or infer physical acceptance or failure cause."
        ),
        **fields,
    }


def _validate_rate_rejection(
    record: object,
    *,
    raw_nflag: int,
    parent_state_count: int,
    parent_iteration: int | None,
    parent_getter_available: bool,
) -> tuple[str, dict | None, bool]:
    if record is None:
        return "not_observed", None, False
    if not isinstance(record, dict):
        raise ValueError("rate_rejection must be an object or null")
    expected_fields = {
        "capture_status",
        "iteration",
        *_RATE_SCALAR_FIELDS,
        "state_count",
        *_RATE_ARRAY_FIELDS,
        "nonfinite_counts",
    }
    if set(record) != expected_fields:
        raise ValueError("rate_rejection fields do not match schema")
    if raw_nflag != 902:
        raise ValueError("rate_rejection requires raw_nflag 902")

    capture_status = record.get("capture_status")
    if capture_status not in _CAPTURE_STATUSES:
        raise ValueError("unknown rate_rejection.capture_status")
    iteration = _integer(record.get("iteration"), "rate_rejection.iteration")
    if iteration < 1:
        raise ValueError("rate_rejection.iteration must be positive")
    state_count = _integer(record.get("state_count"), "rate_rejection.state_count")
    if state_count <= 0 or state_count != parent_state_count:
        raise ValueError("rate_rejection.state_count differs from parent state_count")
    if parent_getter_available and parent_iteration != iteration + 1:
        raise ValueError("parent iteration does not follow rate_rejection.iteration")

    nonfinite_counts = record.get("nonfinite_counts")
    if not isinstance(nonfinite_counts, dict) or set(nonfinite_counts) != set(_RATE_COUNT_FIELDS):
        raise ValueError("rate_rejection.nonfinite_counts must contain exactly seven fields")
    counts = {
        key: _integer(nonfinite_counts[key], f"rate_rejection.nonfinite_counts.{key}")
        for key in _RATE_COUNT_FIELDS
    }

    has_nonfinite = False
    result = {
        "capture_status": capture_status,
        "iteration": iteration,
        "state_count": state_count,
    }
    for key in _RATE_SCALAR_FIELDS:
        value = _finite_or_null(record.get(key), f"rate_rejection.{key}")
        if counts[key] != int(value is None):
            raise ValueError(f"rate_rejection.nonfinite_counts.{key} does not match null status")
        result[key] = value
        has_nonfinite |= value is None

    for key in _RATE_ARRAY_FIELDS:
        values = record.get(key)
        if not isinstance(values, list):
            raise ValueError(f"rate_rejection.{key} must be an array")
        if capture_status == "captured":
            if state_count > _MAX_STATES or len(values) != state_count:
                raise ValueError(
                    f"rate_rejection.{key} must contain exactly state_count values up to {_MAX_STATES}"
                )
        elif values:
            raise ValueError(
                f"rate_rejection.{key} must be empty when capture_status is {capture_status}"
            )
        converted = [
            _finite_or_null(value, f"rate_rejection.{key}[{i}]")
            for i, value in enumerate(values)
        ]
        null_count = sum(value is None for value in converted)
        if counts[key] != null_count:
            raise ValueError(
                f"rate_rejection.nonfinite_counts.{key} does not match null entries"
            )
        result[key] = converted
        has_nonfinite |= null_count > 0

    result["nonfinite_counts"] = counts
    result["data_status"] = "contains_nonfinite" if has_nonfinite else "finite"
    return capture_status, result, has_nonfinite


def _identity(data: bytes) -> tuple[int | None, int | None]:
    call_match = _CALL_RE.search(data)
    flag_match = _FLAG_RE.search(data)
    try:
        call_id = int(call_match.group(1)) if call_match else None
    except ValueError:
        call_id = None
    try:
        flag = int(flag_match.group(1)) if flag_match else None
    except ValueError:
        flag = None
    return (
        call_id,
        flag,
    )


def _validate_record(
    record: object,
    *,
    solve_call_id: int,
    terminal_flag: int,
    expected_state_count: int,
) -> dict:
    if not isinstance(record, dict):
        raise ValueError("record must be a JSON object")
    fields = set(record)
    optional_fields = fields & _OPTIONAL_RECORD_FIELDS
    if optional_fields not in (set(), _OPTIONAL_RECORD_FIELDS):
        raise ValueError("record fields do not match schema")
    expected_fields = _RECORD_FIELDS | optional_fields
    if fields & _RATE_RECORD_FIELDS:
        expected_fields |= _RATE_RECORD_FIELDS
    if fields != expected_fields:
        raise ValueError("record fields do not match schema")
    if _integer(record.get("schema_version"), "schema_version") != 1:
        raise ValueError("unsupported schema_version")
    if record.get("kind") != "idas_nls_failure":
        raise ValueError("unexpected record kind")
    call_id = _integer(record.get("solve_call_id"), "solve_call_id")
    if call_id != solve_call_id:
        raise ValueError("solve_call_id does not match requested call")
    flag = _integer(record.get("terminal_flag"), "terminal_flag")
    if flag != terminal_flag:
        raise ValueError("terminal_flag does not match requested call")
    if flag >= 0:
        raise ValueError("terminal_flag must be negative")
    raw_nflag = _integer(record.get("raw_nflag"), "raw_nflag")
    if raw_nflag == 0:
        raise ValueError("raw_nflag must be nonzero")

    state_count = _integer(record.get("state_count"), "state_count")
    if state_count <= 0 or state_count != expected_state_count:
        raise ValueError("state_count differs from model metadata")
    capture_status = record.get("capture_status")
    if capture_status not in _CAPTURE_STATUSES:
        raise ValueError("unknown capture_status")
    order = _integer(record.get("order"), "order")

    nonfinite_counts = record.get("nonfinite_counts")
    if not isinstance(nonfinite_counts, dict) or set(nonfinite_counts) != set(_COUNT_FIELDS):
        raise ValueError("nonfinite_counts must contain exactly the six required fields")
    counts = {
        key: _integer(nonfinite_counts[key], f"nonfinite_counts.{key}")
        for key in _COUNT_FIELDS
    }

    result = {
        "solve_call_id": call_id,
        "terminal_flag": flag,
        "raw_nflag": raw_nflag,
        "state_count": state_count,
        "order": order,
        "capture_status": capture_status,
    }
    if optional_fields:
        getter_flag = _integer(record["nls_iteration_getter_flag"], "nls_iteration_getter_flag")
        iteration_value = record["nls_current_iteration"]
        if getter_flag == 0:
            iteration = _integer(iteration_value, "nls_current_iteration")
            if iteration < 0:
                raise ValueError("nls_current_iteration must be nonnegative")
            iteration_status = "available"
        else:
            if iteration_value is not None:
                raise ValueError("nls_current_iteration must be null when the getter fails")
            iteration = None
            iteration_status = "unavailable"
        result["nls_current_iteration"] = iteration
        result["nls_iteration_getter_flag"] = getter_flag
    else:
        iteration_status = "not_recorded"
    result["nls_iteration_status"] = iteration_status
    has_nonfinite = False
    for key in _SCALAR_FIELDS:
        value = _finite_or_null(record.get(key), key)
        expected_count = int(value is None)
        if counts[key] != expected_count:
            raise ValueError(f"nonfinite_counts.{key} does not match null status")
        result[key] = value
        has_nonfinite |= value is None

    arrays = {}
    for key in _ARRAY_FIELDS:
        values = record.get(key)
        if not isinstance(values, list):
            raise ValueError(f"{key} must be an array")
        if capture_status == "captured":
            if state_count > _MAX_STATES or len(values) != state_count:
                raise ValueError(f"{key} must contain exactly state_count values up to {_MAX_STATES}")
        elif values:
            raise ValueError(f"{key} must be empty when capture_status is {capture_status}")
        converted = [_finite_or_null(value, f"{key}[{i}]") for i, value in enumerate(values)]
        null_count = sum(value is None for value in converted)
        if counts[key] != null_count:
            raise ValueError(f"nonfinite_counts.{key} does not match null entries")
        arrays[key] = converted
        has_nonfinite |= null_count > 0

    if capture_status == "state_limit" and any(arrays.values()):
        raise ValueError("state_limit capture must not contain arrays")
    if capture_status == "captured":
        status = "captured"
        result["data_status"] = "contains_nonfinite" if has_nonfinite else "finite"
    else:
        status = "not_captured"
        result["data_status"] = "contains_nonfinite" if has_nonfinite else "finite"
    result["nonfinite_counts"] = counts
    result.update(arrays)

    result["rate_rejection_status"] = "not_recorded"
    rate_has_nonfinite = False
    if "rate_rejection" in record:
        rate_status, rate_result, rate_has_nonfinite = _validate_rate_rejection(
            record["rate_rejection"],
            raw_nflag=raw_nflag,
            parent_state_count=state_count,
            parent_iteration=(
                result.get("nls_current_iteration")
                if result["nls_iteration_status"] == "available"
                else None
            ),
            parent_getter_available=result["nls_iteration_status"] == "available",
        )
        result["rate_rejection_status"] = rate_status
        if rate_result is not None:
            result["rate_rejection"] = rate_result
    if rate_has_nonfinite:
        result["data_status"] = "contains_nonfinite"
    return _qualification(status, **result)


def read_idas_nls_failure_log(
    path,
    *,
    solve_call_id,
    terminal_flag,
    model_metadata,
) -> dict:
    """Read exactly one native failure record matching call, flag, and model size.

    Log lines are consumed one at a time, with a hard 65536-byte line bound.
    Other stderr lines are discarded without retention. Invalid, truncated,
    duplicate, and mismatched records return explicit statuses so this optional
    diagnostic cannot replace the original solver failure.
    """
    try:
        requested_call = _integer(solve_call_id, "solve_call_id")
        requested_flag = _integer(terminal_flag, "terminal_flag")
        if requested_call <= 0 or requested_flag >= 0:
            raise ValueError("solve_call_id must be positive and terminal_flag negative")
        if not isinstance(model_metadata, Mapping):
            raise ValueError("model_metadata must be a mapping")
        expected_count = _integer(model_metadata.get("state_count"), "model_metadata.state_count")
        if expected_count <= 0:
            raise ValueError("model_metadata.state_count must be positive")
        if not isinstance(path, (str, os.PathLike)):
            raise ValueError("path must be a filesystem path")
    except (ValueError, TypeError, OverflowError) as error:
        return _qualification("invalid_request", reason=str(error)[:200])

    matching_count = 0
    first_record = None
    first_line = None
    first_error = None
    identity_mismatches = 0
    other_identity_records = 0
    malformed_prefixed_lines = 0

    try:
        stream = open(path, "rb")
    except FileNotFoundError:
        return _qualification("missing", reason="log_file_not_found")
    except OSError as error:
        return _qualification("unreadable", reason=type(error).__name__)

    with stream:
        line_number = 0
        while True:
            try:
                line = stream.readline(_MAX_LINE_BYTES + 1)
            except OSError as error:
                return _qualification("unreadable", reason=type(error).__name__)
            if not line:
                break
            line_number += 1
            is_too_long = len(line) > _MAX_LINE_BYTES
            if is_too_long:
                if line.startswith(_PREFIX):
                    call_id, flag = _identity(line[len(_PREFIX):])
                    if call_id == requested_call and flag == requested_flag:
                        matching_count += 1
                        if first_error is None:
                            first_error, first_line = "line_too_long", line_number
                    elif call_id == requested_call and flag is not None:
                        identity_mismatches += 1
                    elif call_id is not None and flag is not None:
                        other_identity_records += 1
                    else:
                        malformed_prefixed_lines += 1
                if not line.endswith(b"\n"):
                    while True:
                        try:
                            remainder = stream.readline(_MAX_LINE_BYTES + 1)
                        except OSError as error:
                            return _qualification("unreadable", reason=type(error).__name__)
                        if not remainder or remainder.endswith(b"\n"):
                            break
                continue

            if line.endswith(b"\n"):
                line = line[:-1]
            if line.endswith(b"\r"):
                line = line[:-1]
            if not line.startswith(_PREFIX):
                continue

            payload = line[len(_PREFIX):]
            try:
                text = payload.decode("utf-8")
                record = json.loads(
                    text,
                    parse_int=_json_integer_token,
                    parse_constant=_reject_json_constant,
                )
            except (UnicodeDecodeError, json.JSONDecodeError, ValueError, RecursionError):
                call_id, flag = _identity(payload)
                if call_id == requested_call and flag == requested_flag:
                    matching_count += 1
                    if first_error is None:
                        first_error, first_line = "invalid_json", line_number
                elif call_id == requested_call and flag is not None:
                    identity_mismatches += 1
                elif call_id is not None and flag is not None:
                    other_identity_records += 1
                else:
                    malformed_prefixed_lines += 1
                continue

            if not isinstance(record, dict):
                malformed_prefixed_lines += 1
                continue
            call_value = record.get("solve_call_id")
            flag_value = record.get("terminal_flag")
            try:
                call_id = _integer(call_value, "solve_call_id")
            except ValueError:
                malformed_prefixed_lines += 1
                continue
            if call_id != requested_call:
                other_identity_records += 1
                continue
            try:
                flag = _integer(flag_value, "terminal_flag")
            except ValueError:
                malformed_prefixed_lines += 1
                continue
            if flag != requested_flag:
                identity_mismatches += 1
                continue
            matching_count += 1
            if first_record is None and first_error is None:
                first_record, first_line = record, line_number

    if matching_count > 1:
        return _qualification(
            "ambiguous",
            solve_call_id=requested_call,
            terminal_flag=requested_flag,
            matching_record_count=matching_count,
        )
    if matching_count == 1:
        if first_error is not None:
            return _qualification(
                "invalid_record",
                solve_call_id=requested_call,
                terminal_flag=requested_flag,
                reason=first_error,
                line_number=first_line,
            )
        try:
            result = _validate_record(
                first_record,
                solve_call_id=requested_call,
                terminal_flag=requested_flag,
                expected_state_count=expected_count,
            )
        except (ValueError, TypeError, OverflowError) as error:
            return _qualification(
                "invalid_record",
                solve_call_id=requested_call,
                terminal_flag=requested_flag,
                reason=str(error)[:200],
                line_number=first_line,
            )
        result["line_number"] = first_line
        result["matching_record_count"] = 1
        return result
    if identity_mismatches or other_identity_records:
        return _qualification(
            "identity_mismatch",
            solve_call_id=requested_call,
            terminal_flag=requested_flag,
            mismatched_record_count=identity_mismatches + other_identity_records,
        )
    if malformed_prefixed_lines:
        return _qualification(
            "invalid_record",
            solve_call_id=requested_call,
            terminal_flag=requested_flag,
            reason="prefixed_record_identity_unavailable",
        )
    return _qualification(
        "missing",
        solve_call_id=requested_call,
        terminal_flag=requested_flag,
        reason="no_matching_record",
    )
