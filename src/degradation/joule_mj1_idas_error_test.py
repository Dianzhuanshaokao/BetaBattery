"""Read bounded error-test snapshots from the isolated IDAS observer build.

This module performs array arithmetic only; it neither loads nor calls a solver.
The masked WRMS norm divides by the full state count, as SUNDIALS 7.3 does.
"""
from __future__ import annotations

import math
import numbers
import json


_MAX_STATES = 512
_MAX_CORRECTED_TRIAL_BYTES = 131072
_CORRECTED_TRIAL_SEMANTICS = "nls_converged_lte_rejected_corrected_trial"


def _integer(value, name):
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        raise ValueError(f"{name} must be an integer")
    return int(value)


def _number(value, name):
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise ValueError(f"{name} must be real")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def _vector(snapshot, key, count):
    values = snapshot.get(key)
    if not isinstance(values, (list, tuple)) or len(values) != count:
        raise ValueError(f"{key} must contain exactly state_count values")
    return [_number(value, f"{key}[{i}]") for i, value in enumerate(values)]


def _names(index, metadata):
    names = []
    for entry in metadata.get("y_slices", [])[:64]:
        for part in entry.get("slices", [])[:4]:
            start, stop, step = part.get("start"), part.get("stop"), part.get("step")
            if isinstance(start, int) and isinstance(stop, int) and step in (None, 1):
                if start <= index < stop and isinstance(entry.get("name"), str):
                    names.append(entry["name"][:160])
                    break
    return names


def _reject_json_constant(value):
    raise ValueError(f"non-finite JSON constant {value} is not allowed")


def _finite_json_float(value):
    result = float(value)
    if not math.isfinite(result):
        raise ValueError("JSON number must be finite")
    return result


def _unique_json_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _trial_unavailable(reason):
    return {
        "status": "unavailable", "qualified": False,
        "reason": str(reason)[:200], "physical_acceptance_checked": False,
        "interpretation": "The original SolverError remains authoritative.",
    }


def _trial_invalid(reason):
    return {
        "status": "invalid_snapshot", "qualified": False,
        "reason": str(reason)[:200], "physical_acceptance_checked": False,
        "interpretation": "The original SolverError remains authoritative.",
    }


def _read_corrected_trial_json(path):
    """Read at most one bounded corrected-trial record without importing a solver."""
    try:
        with open(path, "rb") as handle:
            raw = handle.read(_MAX_CORRECTED_TRIAL_BYTES + 1)
    except FileNotFoundError:
        return None, "snapshot_file_missing", False
    except (OSError, TypeError, ValueError) as error:
        return None, f"snapshot_file_unreadable: {error}", False
    if len(raw) > _MAX_CORRECTED_TRIAL_BYTES:
        return None, "snapshot_exceeds_131072_byte_limit", True
    try:
        text = raw.decode("utf-8")
        data = json.loads(
            text, parse_constant=_reject_json_constant,
            parse_float=_finite_json_float, object_pairs_hook=_unique_json_object,
        )
    except (UnicodeDecodeError, ValueError, RecursionError) as error:
        return None, f"invalid_json: {error}", True
    return data, None, True


def read_idas_corrected_trial(path, failure_context):
    """Read and qualify the same-call raw IDAS corrected trial on an original failure path.

    This reads metadata and finite bounded arrays only. It does not import a
    solver, evaluate model equations or residuals, project a state, or check
    physical acceptance. Callers should invoke it only while handling the
    original ``SolverError``; an unavailable or invalid record never replaces
    that error.
    """
    try:
        if not isinstance(failure_context, dict):
            return _trial_unavailable("failure_context_missing")
        native = failure_context.get("native_error_test")
        model = failure_context.get("model")
        raw_solution = failure_context.get("raw_solution")
        if not isinstance(native, dict) or native.get("status") != "captured" or native.get("branch") != "main_state":
            return _trial_unavailable("native_main_state_snapshot_not_captured")
        if not isinstance(model, dict) or not isinstance(raw_solution, dict):
            return _trial_unavailable("model_or_raw_solution_context_missing")
        model_count = _integer(model.get("state_count"), "model state_count")
        if not isinstance(model.get("y_slices"), list):
            raise ValueError("model y_slices must be a list")
        native_count = _integer(native.get("state_count"), "state_count")
        native_call = _integer(native.get("solve_call_id"), "solve_call_id")
        native_captured_call = _integer(native.get("captured_solve_call_id"), "captured_solve_call_id")
        native_flag = _integer(native.get("native_terminal_flag"), "native_terminal_flag")
        raw_flag = raw_solution.get("flag")
        if isinstance(raw_flag, dict):
            if raw_flag.get("available") is not True:
                return _trial_unavailable("outer_solution_flag_unavailable")
            raw_flag = raw_flag.get("value")
        outer_flag = _integer(raw_flag, "raw solution flag")
        if outer_flag != _integer(native.get("solution_flag"), "native solution flag"):
            raise ValueError("raw solution flag differs from native context")
        terminal_error_test_failure = native.get("terminal_error_test_failure")
        if type(terminal_error_test_failure) is not bool:
            raise ValueError("native terminal_error_test_failure must be boolean")
        if not 0 < model_count <= _MAX_STATES or native_count != model_count or native_call <= 0 or native_captured_call != native_call:
            raise ValueError("native/model context is unpaired or outside the observer bound")
    except (ValueError, TypeError, AttributeError, OverflowError) as error:
        return _trial_unavailable(f"invalid_failure_context: {error}")

    data, read_error, file_exists = _read_corrected_trial_json(path)
    if read_error is not None:
        if file_exists:
            return _trial_invalid(read_error)
        return _trial_unavailable(read_error)
    try:
        if not isinstance(data, dict):
            raise ValueError("corrected-trial snapshot must be a JSON object")
        if _integer(data.get("schema_version"), "schema_version") != 1:
            raise ValueError("unsupported corrected-trial schema")
        if data.get("kind") != "idas_lte_corrected_trial":
            raise ValueError("unexpected corrected-trial kind")
        capture_status = data.get("capture_status")
        if not isinstance(capture_status, str) or not capture_status or len(capture_status) > 80:
            raise ValueError("capture_status must be a bounded nonempty string")
        if data.get("semantics") != _CORRECTED_TRIAL_SEMANTICS:
            raise ValueError("unexpected corrected-trial semantics")
        vectors = {key: data.get(key) for key in ("trial_y", "trial_yp")}
        if any(not isinstance(vector, list) for vector in vectors.values()):
            raise ValueError("trial_y and trial_yp must be JSON arrays")
        nonfinite_counts = data.get("nonfinite_counts")
        count_keys = {"trial_y", "trial_yp", "trial_time", "step_size", "ck"}
        if not isinstance(nonfinite_counts, dict) or set(nonfinite_counts) != count_keys:
            raise ValueError("nonfinite_counts has an unexpected shape")
        for key, value in nonfinite_counts.items():
            count = _integer(value, f"nonfinite_counts.{key}")
            if not 0 <= count <= _MAX_STATES:
                raise ValueError(f"nonfinite_counts.{key} is outside the observer bound")

        if capture_status != "captured":
            if vectors["trial_y"] or vectors["trial_yp"]:
                raise ValueError("unavailable corrected-trial record must not contain vectors")
            return {
                "status": "not_captured", "qualified": False,
                "capture_status": capture_status, "trial_y": [], "trial_yp": [],
                "nonfinite_counts": nonfinite_counts,
                "source_semantics": _CORRECTED_TRIAL_SEMANTICS,
                "physical_acceptance_checked": False,
                "interpretation": "The original SolverError remains authoritative.",
            }

        call = _integer(data.get("solve_call_id"), "solve_call_id")
        captured_call = _integer(data.get("captured_solve_call_id"), "captured_solve_call_id")
        terminal_flag = _integer(data.get("terminal_flag"), "terminal_flag")
        count = _integer(data.get("state_count"), "state_count")
        trial_time = _number(data.get("trial_time"), "trial_time")
        step_size = _number(data.get("step_size"), "step_size")
        order = _integer(data.get("order"), "order")
        ck = _number(data.get("ck"), "ck")
        if (call <= 0 or call != captured_call or call != native_call
                or captured_call != native_captured_call):
            raise ValueError("corrected-trial belongs to a stale or different solve call")
        if terminal_flag != native_flag or not 0 < count <= _MAX_STATES or count != native_count or count != model_count:
            raise ValueError("corrected-trial flag or state count differs from the failure context")
        expected = {
            "trial_time": _number(native.get("trial_time"), "native trial_time"),
            "step_size": _number(native.get("step_size"), "native step_size"),
            "order": _integer(native.get("order"), "native order"),
            "ck": _number(native.get("ck"), "native ck"),
        }
        if any(value != expected[key] for key, value in (
            ("trial_time", trial_time), ("step_size", step_size), ("order", order), ("ck", ck)
        )):
            raise ValueError("corrected-trial metadata differs from the native error-test trial")
        if step_size <= 0 or order <= 0 or ck <= 0:
            raise ValueError("corrected-trial metadata is outside valid bounds")
        if any(nonfinite_counts.values()):
            raise ValueError("captured corrected-trial record reports non-finite values")
        trial_y = _vector(data, "trial_y", count)
        trial_yp = _vector(data, "trial_yp", count)
        return {
            "status": "captured", "qualified": True,
            "capture_status": "captured", "kind": "idas_lte_corrected_trial",
            "schema_version": 1, "solve_call_id": call,
            "captured_solve_call_id": captured_call,
            "native_terminal_flag": terminal_flag, "terminal_flag": terminal_flag,
            "solution_flag": outer_flag,
            "terminal_error_test_failure": terminal_error_test_failure,
            "state_count": count, "trial_time": trial_time,
            "step_size": step_size, "order": order, "ck": ck,
            "trial_y": trial_y, "trial_yp": trial_yp,
            "nonfinite_counts": nonfinite_counts,
            "source_semantics": _CORRECTED_TRIAL_SEMANTICS,
            "physical_acceptance_checked": False,
            "interpretation": "Same-call main-state corrected trial on raw scaled coordinates; no equations, residuals, projection, or physical acceptance were evaluated.",
        }
    except (ValueError, TypeError, AttributeError, OverflowError) as error:
        return _trial_invalid(error)


def summarize_idas_error_test(snapshot, model_metadata, *, solution_flag):
    """Validate a paired native snapshot and rank its included error components.

    ``terminal_error_test_failure`` is supplied by the native observer, never
    inferred solely from flag -3. Earlier recovered rejections may be retained
    by a call that later ends through another path. Invalid input is described
    without replacing the original SolverError with a diagnostic exception.
    """
    if snapshot is None:
        return {"status": "unavailable", "reason": "native_observer_not_present"}
    try:
        if not isinstance(snapshot, dict):
            raise ValueError("native snapshot must be a dict")
        if snapshot.get("schema_version") != 1:
            raise ValueError("unsupported native snapshot schema")
        call = _integer(snapshot.get("solve_call_id"), "solve_call_id")
        flag = _integer(snapshot.get("terminal_flag"), "terminal_flag")
        outer_flag = _integer(solution_flag, "raw solution flag")
        flags = {
            "solve_call_id": call, "native_terminal_flag": flag if call > 0 else None,
            "solution_flag": outer_flag,
            "solution_flag_matches_native": flag == outer_flag if call > 0 else None,
        }
        if snapshot.get("captured") is False:
            return {"status": "not_captured", **flags,
                    "reason": str(snapshot.get("capture_status", "no_main_state_rejection"))[:160]}
        if snapshot.get("captured") is not True or snapshot.get("branch") != "main_state":
            raise ValueError("not a captured main-state error test")
        count = _integer(snapshot.get("state_count"), "state_count")
        if not 0 < count <= _MAX_STATES or model_metadata.get("state_count") != count:
            raise ValueError("state count differs or exceeds the observer bound")
        captured_call = _integer(snapshot.get("captured_solve_call_id"), "captured_solve_call_id")
        if call <= 0 or captured_call != call:
            raise ValueError("snapshot belongs to a different solve call")
        ck = _number(snapshot.get("ck"), "ck")
        if ck <= 0:
            raise ValueError("ck must be positive")
        suppress = snapshot.get("suppress_algebraic")
        terminal = snapshot.get("terminal_error_test_failure", False)
        if type(suppress) is not bool or type(terminal) is not bool:
            raise ValueError("observer flags must be boolean")
        if terminal and flag != -3:
            raise ValueError("terminal error-test claim conflicts with solver flag")
        ee, ewt, ids = (_vector(snapshot, key, count) for key in ("ee", "ewt", "id"))
        if any(value <= 0 for value in ewt) or any(value not in (0, 1) for value in ids):
            raise ValueError("invalid error weights or differential/algebraic IDs")
        included = [i for i in range(count) if not suppress or ids[i] > 0]
        weighted = [ck * ee[i] * ewt[i] for i in included]
        if not all(math.isfinite(value) for value in weighted):
            raise ValueError("weighted error overflowed")
        scalars = {key: _number(snapshot.get(key), key) for key in ("trial_time", "step_size", "wrms_norm")}
        order = _integer(snapshot.get("order"), "order")
        failures = _integer(snapshot.get("error_test_failures"), "error_test_failures")
        ranked = sorted(zip(included, weighted), key=lambda item: abs(item[1]), reverse=True)
        rms = math.hypot(*(value / math.sqrt(count) for value in weighted))
        native_rms = ck * scalars["wrms_norm"]
        if scalars["wrms_norm"] < 0 or not math.isfinite(native_rms):
            raise ValueError("native error norm is invalid")
        return {
            "status": "captured", "branch": "main_state", **flags,
            "captured_solve_call_id": captured_call,
            "terminal_error_test_failure": terminal,
            **scalars, "order": order, "error_test_failures": failures,
            "ck": ck, "suppress_algebraic": suppress,
            "state_count": count, "normalisation_count": count,
            "included_state_count": len(included), "ee": ee, "ewt": ewt, "id": ids,
            "weighted_error_rms": rms,
            "native_weighted_error_rms": native_rms,
            "rms_difference": rms - native_rms,
            "ranked_components": [
                {"index": i, "state_names": _names(i, model_metadata), "weighted_error": value}
                for i, value in ranked
            ],
            "physical_acceptance_checked": False,
            "interpretation": "Same-trial error-test contributions; ranking alone does not establish failure cause or physical acceptance.",
        }
    except (ValueError, TypeError, AttributeError, OverflowError) as error:
        return {"status": "invalid_snapshot", "reason": str(error)[:200]}
