#!/usr/bin/env python3
"""Issue #33 round-five cell-8 minimum physical controls CLI."""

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

from cccv_simulation.round5_cell8_controls import (
    preflight_contrast1,
    preflight_contrast2,
    run_contrast1,
    run_contrast2,
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run preflight or CPUcompute single-core cell-8 controls for Issue #33 round 5."
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--preflight-contrast1", action="store_true")
    group.add_argument("--run-contrast1", action="store_true")
    group.add_argument("--preflight-contrast2", action="store_true")
    group.add_argument("--run-contrast2", action="store_true")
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
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="exclusive output directory under RESULTS_ROOT/CCCV/issue33_digital_twin/round5",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    data_root = args.data_root.expanduser().resolve()
    results_root = args.results_root.expanduser().resolve()
    round5_root = results_root / "CCCV/issue33_digital_twin/round5"
    try:
        if args.preflight_contrast1 or args.run_contrast1:
            out = (
                args.output_dir.expanduser().resolve()
                if args.output_dir
                else round5_root / "contrast1_11d_start_anchor"
            )
            fn = preflight_contrast1 if args.preflight_contrast1 else run_contrast1
        else:
            out = (
                args.output_dir.expanduser().resolve()
                if args.output_dir
                else round5_root / "contrast2_rpt400_matched_sham"
            )
            fn = preflight_contrast2 if args.preflight_contrast2 else run_contrast2
        payload = fn(
            repo_root=ROOT,
            data_root=data_root,
            results_root=results_root,
            output_dir=out,
        )
        print(json.dumps({"status": payload["status"], "output_dir": str(out)}, ensure_ascii=False))
        return 0
    except Exception as exc:
        print(f"round5 controls failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
