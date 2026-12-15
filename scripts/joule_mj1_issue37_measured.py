#!/usr/bin/env python3
"""Publish the Issue #37 Dev51 measured degradation diagnosis."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT, ROOT / "src"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from cccv_simulation.issue37_measured import publish_measured_diagnosis  # noqa: E402


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path(os.environ.get("BETABATTERY_DATA_DIR", ROOT / "data")),
    )
    parser.add_argument(
        "--results-root",
        type=Path,
        default=Path(os.environ.get("BETABATTERY_RESULTS_DIR", ROOT / "results")),
    )
    parser.add_argument("--output-dir", type=Path, default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    results_root = args.results_root.expanduser().resolve()
    output_dir = (
        args.output_dir.expanduser().resolve()
        if args.output_dir is not None
        else results_root / "CCCV" / "issue37_nonlinear_degradation" / "measured_diagnosis"
    )
    try:
        payload, paths = publish_measured_diagnosis(
            data_root=args.data_root.expanduser().resolve(),
            repo_root=ROOT,
            output_dir=output_dir,
        )
    except Exception as exc:
        print(f"error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    print(
        json.dumps(
            {
                "status": "completed",
                "classification_counts": payload["classification_counts"],
                "sealed_columns_unread": payload["cohort"]["sealed_columns_unread"],
                "test48_read": payload["cohort"]["test48_read"],
                "output_paths": [str(p) for p in paths],
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
