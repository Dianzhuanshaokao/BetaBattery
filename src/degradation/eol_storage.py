"""Durable storage primitives for Gate 2B trajectory workers."""

from __future__ import annotations

from dataclasses import dataclass
import fcntl
import json
import os
from pathlib import Path
import pickle
import shutil
from typing import Any, Mapping
import warnings

import numpy as np

from lifecycle.contracts import LifecycleState


CHECKPOINT_SCHEMA_VERSION = "route-a-gate2b-checkpoint-v1"


@dataclass
class TrajectoryCheckpoint:
    cycle_index: int
    state: LifecycleState
    crossed_branch_thresholds: tuple[float, ...]
    accumulated: dict[str, Any]
    solver_profile: str
    attempt_metadata: dict[str, Any]
    config_hash: str
    inventory_hash: str
    last_solution: Any
    schema_version: str = CHECKPOINT_SCHEMA_VERSION


def _fsync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _probe_storage(path: Path, min_free_gb: float) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    probe = path / f".write_probe_{os.getpid()}.tmp"
    try:
        with probe.open("wb") as handle:
            handle.write(b"gate2b-storage-probe")
            handle.flush()
            os.fsync(handle.fileno())
    finally:
        probe.unlink(missing_ok=True)
    required_bytes = float(min_free_gb) * 1024**3
    if shutil.disk_usage(path).free < required_bytes:
        raise OSError(f"Storage root {path} has less than {min_free_gb:g} GiB free")
    return path


def resolve_eol_storage_root(
    preferred: str | Path,
    fallback: str | Path,
    min_free_gb: float = 5.0,
) -> Path:
    preferred_path = Path(preferred).resolve()
    fallback_path = Path(fallback).resolve()
    try:
        return _probe_storage(preferred_path, min_free_gb)
    except OSError as error:
        warnings.warn(f"Gate 2B storage fallback: {error}", RuntimeWarning, stacklevel=2)
        return _probe_storage(fallback_path, min_free_gb)


def atomic_save_npz(path: str | Path, arrays: Mapping[str, Any]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f".{target.name}.tmp.{os.getpid()}")
    try:
        with temporary.open("wb") as handle:
            np.savez_compressed(handle, **arrays)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, target)
        _fsync_directory(target.parent)
    finally:
        temporary.unlink(missing_ok=True)


def _atomic_save_pickle(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    try:
        with temporary.open("wb") as handle:
            pickle.dump(value, handle, protocol=pickle.HIGHEST_PROTOCOL)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        _fsync_directory(path.parent)
    finally:
        temporary.unlink(missing_ok=True)


def save_checkpoint(
    path: str | Path,
    *,
    cycle_index: int,
    state: LifecycleState,
    crossed_branch_thresholds: tuple[float, ...],
    accumulated: dict[str, Any],
    solver_profile: str,
    attempt_metadata: dict[str, Any],
    config_hash: str,
    inventory_hash: str,
    last_solution: Any,
) -> None:
    checkpoint = TrajectoryCheckpoint(
        cycle_index=int(cycle_index),
        state=state,
        crossed_branch_thresholds=tuple(float(value) for value in crossed_branch_thresholds),
        accumulated=accumulated,
        solver_profile=str(solver_profile),
        attempt_metadata=dict(attempt_metadata),
        config_hash=str(config_hash),
        inventory_hash=str(inventory_hash),
        last_solution=last_solution,
    )
    _atomic_save_pickle(Path(path), checkpoint)


def load_checkpoint(
    path: str | Path,
    expected_config_hash: str,
    expected_inventory_hash: str,
) -> TrajectoryCheckpoint:
    with Path(path).open("rb") as handle:
        checkpoint = pickle.load(handle)
    if not isinstance(checkpoint, TrajectoryCheckpoint) or checkpoint.schema_version != CHECKPOINT_SCHEMA_VERSION:
        raise ValueError("Checkpoint schema is missing or incompatible")
    if checkpoint.config_hash != expected_config_hash:
        raise ValueError("Checkpoint config hash does not match the active run")
    if checkpoint.inventory_hash != expected_inventory_hash:
        raise ValueError("Checkpoint inventory hash does not match the active run")
    if checkpoint.cycle_index < 0 or len(checkpoint.state.to_array()) != 10:
        raise ValueError("Checkpoint state is partial or invalid")
    return checkpoint


def save_trajectory_shard(
    path: str | Path,
    arrays: Mapping[str, Any],
    *,
    trajectory_id: int,
) -> bool:
    target = Path(path)
    if target.exists():
        with np.load(target, allow_pickle=False) as existing:
            if "__complete__" not in existing or int(existing["__complete__"]) != 1:
                raise ValueError(f"Existing trajectory shard is not complete: {target}")
            if int(existing["trajectory_id"]) != int(trajectory_id):
                raise ValueError("Existing shard trajectory_id does not match requested trajectory_id")
        return False
    payload = dict(arrays)
    payload["trajectory_id"] = np.asarray(int(trajectory_id), dtype=np.int32)
    payload["__complete__"] = np.asarray(1, dtype=np.uint8)
    atomic_save_npz(target, payload)
    return True


def append_jsonl_locked(path: str | Path, record: Mapping[str, Any]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(dict(record), sort_keys=True, separators=(",", ":"))
    with target.open("a", encoding="utf-8") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            handle.write(line)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
