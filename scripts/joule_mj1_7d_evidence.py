"""Shared atomic evidence and state-persistence helpers for 7D runs."""

from __future__ import annotations

import cloudpickle
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from degradation.joule_mj1_state_transfer import cache_physical_state

_SERIES = (
    "time_s",
    "terminal_voltage_v",
    "current_a",
    "discharge_capacity_ah",
    "throughput_capacity_ah",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def record_step_arrays(result: dict, name: str, arrays: dict[str, np.ndarray]) -> dict:
    record = {key: value for key, value in result.items() if key not in ("final_state", "continuation_solution")}
    compact_steps = []
    for index, step in enumerate(record["step_results"]):
        compact = dict(step)
        for series in _SERIES:
            values = compact.pop(series, None)
            if values:
                arrays[f"{name}_step_{index}_{series}"] = np.asarray(values, dtype=np.float64)
        compact_steps.append(compact)
    record["step_results"] = compact_steps
    return record


def save_solution(solution, output_dir: Path, name: str, *, compact: bool = False) -> dict:
    """Persist a trusted solved state, including MJ1 local parameter functions."""
    path = output_dir / f"{name}_state.pkl"
    if path.exists():
        raise FileExistsError(f"continuation state already exists: {path}")
    temporary = output_dir / f".{name}_state.pending"
    with temporary.open("wb") as handle:
        cloudpickle.dump(solution.last_state if compact else solution, handle)
    os.replace(temporary, path)
    return {
        "path": path.name,
        "sha256": sha256(path),
        "bytes": path.stat().st_size,
        "serialization": (
            "cloudpickle_trusted_local_pybamm_last_state"
            if compact else "cloudpickle_trusted_local_pybamm_solution"
        ),
    }


def publish(path: Path, payload: dict) -> None:
    pending = path.with_name(f".{path.name}.pending")
    pending.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(pending, path)


def save_accepted_response_state(solved, record, output_dir, name):
    """Persist the pre-remap DFN state only after the coupled acceptance gates."""
    if (
        record.get("accepted_for_continuation") is not True
        or record.get("boundary_update", {}).get("accepted") is not True
        or solved.get("status") != "completed"
    ):
        raise ValueError("only a completed, coupled-accepted cycle can produce a resume checkpoint")
    info = save_solution(solved["continuation_solution"], output_dir, name, compact=True)
    record["continuation_state"] = {
        **info,
        "round_trip_verified": False,
        "state_position": "completed_dfn_cycle_before_accepted_boundary_remap",
    }
    path = output_dir / info["path"]
    if sha256(path) != info["sha256"]:
        raise ValueError("response checkpoint SHA differs after writing")
    restored = cloudpickle.loads(path.read_bytes())
    np.testing.assert_array_equal(
        np.asarray(restored.y), np.asarray(solved["continuation_solution"].last_state.y),
    )
    record["state_handoff_cache"] = cache_physical_state(restored)
    record["continuation_state"]["round_trip_verified"] = True
    return restored
