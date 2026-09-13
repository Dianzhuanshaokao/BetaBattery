#!/usr/bin/env python3
"""Build immutable Gate 2B primary and Sobol replacement inventories."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from degradation.eol_inventory import build_inventory_bundle
from degradation.eol_storage import resolve_eol_storage_root


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SHARED_ROOT = Path("/data/lab/simulation/BetaBattery/route_a_gate2b_eol_6000")
DEFAULT_FALLBACK_ROOT = PROJECT_ROOT / "results" / "transition_data" / "gate2b_eol_6000"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "route_a_gate2b_eol_6000.json",
    )
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--preferred-storage-root", type=Path, default=DEFAULT_SHARED_ROOT)
    parser.add_argument("--fallback-storage-root", type=Path, default=DEFAULT_FALLBACK_ROOT)
    parser.add_argument("--new-run-id")
    args = parser.parse_args()

    config = json.loads(args.config.read_text(encoding="utf-8"))
    if args.output_dir is None:
        storage_root = resolve_eol_storage_root(
            args.preferred_storage_root,
            args.fallback_storage_root,
            min_free_gb=5.0,
        )
        output_dir = storage_root / "inventory"
    else:
        output_dir = args.output_dir.resolve()
        storage_root = output_dir.parent
    manifest = build_inventory_bundle(config, output_dir, new_run_id=args.new_run_id)
    print(json.dumps({"storage_root": str(storage_root), **manifest}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
