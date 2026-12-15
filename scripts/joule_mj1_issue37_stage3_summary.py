#!/usr/bin/env python3
"""Build the Issue #37 stage-three late-window summary and figures."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT, ROOT / "src"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from cccv_simulation.issue37_stage3_summary import build_stage3_late_summary  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    summary = build_stage3_late_summary(
        args.results_root, args.data_root, args.output_dir
    )
    print(summary["figures"][0])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
