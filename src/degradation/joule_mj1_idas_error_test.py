"""Read bounded error-test snapshots from the isolated IDAS observer build.

This module performs array arithmetic only; it neither loads nor calls a solver.
The masked WRMS norm divides by the full state count, as SUNDIALS 7.3 does.
"""
from __future__ import annotations

import math
import numbers


_MAX_STATES = 512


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
