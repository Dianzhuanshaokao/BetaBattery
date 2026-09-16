#!/usr/bin/env python3
"""Run one logical Gate 2B trajectory matrix element."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from degradation.eol_inventory import EOLTrajectorySpec
from degradation.eol_recovery import resolve_matrix_index, run_logical_trajectory


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _load_jsonl(path: Path) -> list[EOLTrajectorySpec]:
    return [
        EOLTrajectorySpec.from_dict(json.loads(line))
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--replacements", type=Path, required=True)
    parser.add_argument("--matrix-index", type=int)
    parser.add_argument("--matrix-offset", type=int, default=int(os.getenv("MATRIX_OFFSET", "0")))
    parser.add_argument("--storage-root", type=Path, required=True)
    parser.add_argument("--max-cycles-override", type=int)
    args = parser.parse_args()

    config = json.loads(args.config.read_text(encoding="utf-8"))
    inventory = _load_jsonl(args.inventory)
    replacements = _load_jsonl(args.replacements)
    array_task_id = os.getenv("SLURM_ARRAY_TASK_ID")
    matrix_index = resolve_matrix_index(
        args.matrix_index,
        array_task_id=int(array_task_id) if array_task_id is not None else None,
        matrix_offset=args.matrix_offset,
        total=len(inventory),
    )
    return run_logical_trajectory(
        matrix_index,
        inventory,
        replacements,
        config,
        args.storage_root,
        max_cycles_override=args.max_cycles_override,
    )


if __name__ == "__main__":
    raise SystemExit(main())
