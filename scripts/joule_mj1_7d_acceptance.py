"""Atomic accepted-step persistence retained after the RPT pilot retirement."""

from __future__ import annotations

from dataclasses import asdict
import hashlib
import os

import numpy as np

from scripts.joule_mj1_7d_evidence import (
    publish as _publish,
    record_step_arrays as _record,
    save_accepted_response_state as _save_accepted_response_state,
)

_TO_RPT200_NATIVE_KEYS = frozenset((
    "continuation_solution", "final_state", "final_boundary", "final_handoff",
    "native_state", "starting_solution",
))


def _sha256(path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _to_rpt200_json_value(value):
    if hasattr(value, "__dataclass_fields__"):
        return _to_rpt200_json_value(asdict(value))
    if isinstance(value, dict):
        return {
            str(key): _to_rpt200_json_value(item)
            for key, item in value.items()
            if key not in _TO_RPT200_NATIVE_KEYS
        }
    if isinstance(value, (list, tuple)):
        return [_to_rpt200_json_value(item) for item in value]
    if isinstance(value, np.ndarray):
        return _to_rpt200_json_value(value.tolist())
    if isinstance(value, np.generic):
        return value.item()
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def _atomic_save_to_rpt200_trajectory(path, arrays):
    pending = path.with_name(f".{path.name}.pending.npz")
    if path.exists() or pending.exists():
        raise FileExistsError(f"to-RPT200 trajectory artifact already exists: {path.name}")
    try:
        with pending.open("xb") as handle:
            np.savez_compressed(handle, **arrays)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(pending, path)
    finally:
        pending.unlink(missing_ok=True)


def save_to_rpt200_acceptance(output, kind, record, solved, name):
    """Persist an accepted cycle/batch state and trajectory through atomic files."""
    if not isinstance(record, dict):
        raise TypeError("accepted to-RPT200 record must be mutable")
    _save_accepted_response_state(solved, record, output, name)
    state_info = record["continuation_state"]
    arrays = {}
    compact_forward = _record(solved, name, arrays) if isinstance(solved, dict) else {}
    record["forward"] = compact_forward
    trajectory_path = output / f"{name}_trajectory.npz"
    _atomic_save_to_rpt200_trajectory(trajectory_path, arrays)
    report_path = output / f"{name}.json"
    if report_path.exists():
        raise FileExistsError(f"to-RPT200 acceptance record already exists: {report_path.name}")
    report = {
        "kind": kind,
        "name": name,
        "record": _to_rpt200_json_value(record),
        "continuation_state": state_info,
        "trajectory": {
            "path": trajectory_path.name,
            "sha256": _sha256(trajectory_path),
            "bytes": trajectory_path.stat().st_size,
            "series_count": len(arrays),
        },
    }
    _publish(report_path, report)
    return {
        "kind": kind,
        "name": name,
        "record": report_path.name,
        "state": state_info["path"],
        "trajectory": trajectory_path.name,
    }
