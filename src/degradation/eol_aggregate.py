"""Streaming aggregation and guarded canonical replacement for Gate 2B."""

from __future__ import annotations

from datetime import datetime, timezone
import os
from pathlib import Path
import shutil
import tempfile
from typing import Any, Mapping, Sequence

import numpy as np

from degradation.eol_audit import (
    ROW_VECTORS,
    ROW_WIDTHS,
    audit_eol_shards,
    build_grouped_split,
    validate_grouped_split,
)
from degradation.eol_storage import atomic_save_npz


DTYPES = {
    **{key: np.float32 for key in ROW_WIDTHS},
    "trajectory_ids": np.int32,
    "cycle_indices": np.int32,
    "protocol_family": np.uint8,
    "sample_kind": np.uint8,
    "parent_trajectory_ids": np.int32,
    "split": np.uint8,
}


def _trajectory_id(path: str | Path) -> int:
    with np.load(path, allow_pickle=False) as data:
        return int(data["trajectory_id"])


def aggregate_eol_shards(
    shard_paths: Sequence[str | Path],
    output_path: str | Path,
    config: Mapping[str, Any],
    *,
    split_seed: int,
    original_failures_path: str | Path | None = None,
) -> Path:
    audit_eol_shards(
        shard_paths,
        config,
        original_failures_path=original_failures_path,
    )
    ordered_paths = sorted((Path(path) for path in shard_paths), key=_trajectory_id)
    row_counts = []
    trajectory_ids = []
    for path in ordered_paths:
        with np.load(path, allow_pickle=False) as data:
            row_counts.append(int(data["states"].shape[0]))
            trajectory_ids.append(int(data["trajectory_id"]))
    total_rows = sum(row_counts)
    assignments = build_grouped_split(trajectory_ids, seed=split_seed)

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary_dir = Path(tempfile.mkdtemp(prefix=".gate2b_aggregate_", dir=output.parent))
    maps: dict[str, np.memmap] = {}
    try:
        for key, width in ROW_WIDTHS.items():
            maps[key] = np.lib.format.open_memmap(
                temporary_dir / f"{key}.npy",
                mode="w+",
                dtype=DTYPES[key],
                shape=(total_rows, width),
            )
        for key in ROW_VECTORS + ("split",):
            maps[key] = np.lib.format.open_memmap(
                temporary_dir / f"{key}.npy",
                mode="w+",
                dtype=DTYPES[key],
                shape=(total_rows,),
            )

        offset = 0
        for path, count in zip(ordered_paths, row_counts):
            with np.load(path, allow_pickle=False) as data:
                order = np.lexsort((data["sample_kind"], data["cycle_indices"]))
                target = slice(offset, offset + count)
                for key in ROW_WIDTHS:
                    maps[key][target] = data[key][order]
                for key in ROW_VECTORS:
                    maps[key][target] = data[key][order]
                parents = np.asarray(data["parent_trajectory_ids"])[order]
                maps["split"][target] = [assignments[int(parent)] for parent in parents]
                offset += count
        for values in maps.values():
            values.flush()
        validate_grouped_split(maps["parent_trajectory_ids"], maps["split"], assignments)
        atomic_save_npz(output, maps)
    finally:
        maps.clear()
        shutil.rmtree(temporary_dir, ignore_errors=True)
    return output


def _fsync_file(path: Path) -> None:
    with path.open("rb") as handle:
        os.fsync(handle.fileno())


def replace_canonical_dataset(
    staging_path: str | Path,
    canonical_path: str | Path,
    archive_dir: str | Path,
    *,
    audit_passed: bool,
) -> Path | None:
    if not audit_passed:
        raise ValueError("Canonical replacement requires a passing audit")
    staging = Path(staging_path)
    canonical = Path(canonical_path)
    archives = Path(archive_dir)
    if not staging.exists():
        raise FileNotFoundError(staging)
    canonical.parent.mkdir(parents=True, exist_ok=True)
    archive: Path | None = None
    if canonical.exists():
        archives.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        archive = archives / f"oxford_transitions_physics.{timestamp}.npz"
        shutil.copy2(canonical, archive)
        _fsync_file(archive)
    _fsync_file(staging)
    os.replace(staging, canonical)
    descriptor = os.open(canonical.parent, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
    return archive
