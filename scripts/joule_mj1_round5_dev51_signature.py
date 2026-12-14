#!/usr/bin/env python3
"""Publish the offline Dev51 RPT-boundary and early-1C signature."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from cccv_simulation.round5_dev51_signature import (  # noqa: E402
    publish_dev51_boundary_signature,
)


DEFAULT_OUTPUT_RELATIVE = Path("CCCV/issue33_digital_twin/round5/round2_dev51_signature")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Analyze Dev51 RPT-boundary recovery and early-1C empirical signatures offline."
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path(os.environ.get("BETABATTERY_DATA_DIR", ROOT / "data")),
        help="read-only data root containing LG_MJ1/raw/retention/Retention.csv",
    )
    parser.add_argument(
        "--results-root",
        type=Path,
        default=Path(os.environ.get("BETABATTERY_RESULTS_DIR", ROOT / "results")),
        help="results root used to construct the default output directory",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help=(
            "output directory (default: RESULTS_ROOT/CCCV/issue33_digital_twin/"
            "round5/round2_dev51_signature)"
        ),
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    results_root = args.results_root.expanduser().resolve()
    output_dir = (
        args.output_dir.expanduser().resolve()
        if args.output_dir
        else results_root / DEFAULT_OUTPUT_RELATIVE
    )
    try:
        payload, paths = publish_dev51_boundary_signature(
            data_root=args.data_root,
            repo_root=ROOT,
            output_dir=output_dir,
        )
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    overall = payload["summaries"]["overall_dev51"]
    print(
        json.dumps(
            {
                "status": "completed",
                "expected_windows": overall["expected_count"],
                "valid_windows": overall["valid_count"],
                "missing_windows": overall["missing_count"],
                "sealed_columns_unread": payload["source_provenance"]["sealed_columns_unread"],
                "test48_read": payload["source_provenance"]["test48_read"],
                "output_paths": [str(path) for path in paths],
            },
            ensure_ascii=False,
            separators=(",", ":"),
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
