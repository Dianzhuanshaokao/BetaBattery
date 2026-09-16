#!/usr/bin/env python3
"""Audit all completed Gate 2B trajectory shards."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from degradation.eol_audit import audit_eol_shards


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--storage-root", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    shards = sorted((args.storage_root / "trajectories").glob("trajectory_*.npz"))
    report = audit_eol_shards(
        shards,
        config,
        original_failures_path=args.storage_root / "failures" / "original_failures.jsonl",
    )
    output = args.output or args.storage_root / "audit_report.json"
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
