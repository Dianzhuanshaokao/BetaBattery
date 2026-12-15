#!/usr/bin/env python3
"""Run the pre-authorized Issue #38 Round 1 Track A verification wave."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import traceback

from cccv_simulation.issue38_track_a import (
    run_wave1a1,
    run_wave1a2,
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wave", required=True, choices=("1A-1", "1A-2", "1A-ALL"))
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        if (
            not os.environ.get("SLURM_JOB_ID")
            or os.environ.get("SLURM_JOB_PARTITION") != "CPUcompute"
        ):
            raise RuntimeError("Track A DFN solves and solver-backed regressions require a CPUcompute Slurm allocation")
        if args.wave == "1A-ALL":
            wave1a1 = run_wave1a1(
                data_root=args.data_root,
                output_dir=args.output_dir,
            )
            if wave1a1.get("all_wave1a1_gates_passed") is not True:
                print(json.dumps({
                    "wave": args.wave,
                    "status": "1A-1 gate failed; 1A-2 not run",
                    "all_wave1a_gates_passed": False,
                }, separators=(",", ":")), flush=True)
                return 1
            result = run_wave1a2(data_root=args.data_root, output_dir=args.output_dir)
        elif args.wave == "1A-1":
            result = run_wave1a1(
                data_root=args.data_root,
                output_dir=args.output_dir,
            )
        else:
            result = run_wave1a2(data_root=args.data_root, output_dir=args.output_dir)
        print(json.dumps({
            "wave": args.wave,
            "status": result.get("status"),
            "all_wave1a_gates_passed": result.get(
                "all_wave1a1_gates_passed",
                result.get("all_wave1a_gates_passed", False),
            ),
        }, separators=(",", ":")), flush=True)
        passed = result.get(
            "all_wave1a1_gates_passed",
            result.get("all_wave1a_gates_passed", False),
        )
        return 0 if passed is True else 1
    except Exception as error:
        print(json.dumps({
            "wave": args.wave,
            "status": "failed",
            "exception_type": type(error).__name__,
            "exception_message": str(error),
            "traceback": traceback.format_exc(),
        }, ensure_ascii=False), flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
