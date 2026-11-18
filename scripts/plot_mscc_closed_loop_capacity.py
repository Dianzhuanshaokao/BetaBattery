#!/usr/bin/env python
"""Compare real LG MJ1 cell trajectory against rolling closed-loop MSCC runs and plot gaps."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from identification_7d.mscc_closed_loop import summarize_and_plot_rolling_capacity_gap


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cell-id", type=int, required=True, help="LG MJ1 cell identifier.")
    parser.add_argument(
        "--run-dir",
        type=Path,
        nargs="+",
        required=True,
        help="One or more completed closed-loop output directories containing closed_loop_summary.json.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Destination directory for capacity comparison plots, JSON summary, and README.md.",
    )
    parser.add_argument("--data-dir", type=Path, default=None, help="Optional explicit data root.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    summary = summarize_and_plot_rolling_capacity_gap(
        cell_id=args.cell_id,
        run_dirs=args.run_dir,
        output_dir=args.output_dir,
        data_dir=args.data_dir,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
