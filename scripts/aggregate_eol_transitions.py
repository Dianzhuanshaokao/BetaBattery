#!/usr/bin/env python3
"""Aggregate an audited Gate 2B run and optionally replace the canonical NPZ."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from degradation.eol_aggregate import aggregate_eol_shards, replace_canonical_dataset
from degradation.eol_audit import audit_eol_shards


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--storage-root", type=Path, required=True)
    parser.add_argument(
        "--canonical-output",
        type=Path,
        default=PROJECT_ROOT / "results" / "transition_data" / "oxford_transitions_physics.npz",
    )
    parser.add_argument("--replace-canonical", action="store_true")
    args = parser.parse_args()

    config = json.loads(args.config.read_text(encoding="utf-8"))
    shards = sorted((args.storage_root / "trajectories").glob("trajectory_*.npz"))
    failures = args.storage_root / "failures" / "original_failures.jsonl"
    report = audit_eol_shards(shards, config, original_failures_path=failures)
    staging = args.canonical_output.with_name("oxford_transitions_physics.gate2b.staging.npz")
    aggregate_eol_shards(
        shards,
        staging,
        config,
        split_seed=int(config["seed"]),
        original_failures_path=failures,
    )
    archive = None
    if args.replace_canonical:
        archive = replace_canonical_dataset(
            staging,
            args.canonical_output,
            args.canonical_output.parent / "archive",
            audit_passed=bool(report["passed"]),
        )
    print(json.dumps({"report": report, "staging": str(staging), "archive": str(archive) if archive else None}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
