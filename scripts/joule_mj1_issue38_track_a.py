#!/usr/bin/env python3
"""Run Issue #38 Round 2 Track A checks, one Wave 1B arm, or the convergence probe."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import traceback

from cccv_simulation.issue38_track_a import (
    run_flux_convergence_probe,
    run_wave1a1,
    run_wave1a2,
    run_wave1b_arm,
    WAVE1B_ARM_NAMES,
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--wave",
        required=True,
        choices=("1A-1", "1A-2", "1A-ALL", "1B", "convergence-probe"),
    )
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--anchor-json", type=Path)
    parser.add_argument("--source-dir", type=Path)
    parser.add_argument("--arm", choices=WAVE1B_ARM_NAMES)
    parser.add_argument("--resume", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        if (
            not os.environ.get("SLURM_JOB_ID")
            or os.environ.get("SLURM_JOB_PARTITION") != "CPUcompute"
        ):
            raise RuntimeError("Track A DFN solves and solver-backed regressions require a CPUcompute Slurm allocation")
        if args.anchor_json is not None and args.wave != "1A-2":
            raise ValueError("--anchor-json is supported only for --wave 1A-2")
        if args.resume and args.wave != "1B":
            raise ValueError("--resume is supported only for --wave 1B")
        if args.wave == "convergence-probe":
            result = run_flux_convergence_probe(output_dir=args.output_dir)
            passed = result.get("all_short_physics_gates_passed") is True
            print(json.dumps({
                "wave": args.wave,
                "status": result.get("status"),
                "all_short_physics_gates_passed": passed,
                "posthoc_quadrature_error_supported": result.get(
                    "posthoc_quadrature_error_supported"
                ),
                "summary_path": str(args.output_dir / "convergence_probe_summary.json"),
            }, ensure_ascii=False, separators=(",", ":")), flush=True)
            return 0 if passed else 1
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
        elif args.wave == "1A-2":
            result = run_wave1a2(
                data_root=args.data_root,
                output_dir=args.output_dir,
                anchor_json=args.anchor_json,
            )
        else:
            if args.arm is None or args.source_dir is None:
                raise ValueError("Wave 1B requires both --arm and --source-dir")
            result = run_wave1b_arm(
                data_root=args.data_root,
                source_dir=args.source_dir,
                output_dir=args.output_dir,
                arm=args.arm,
                resume=args.resume,
            )
        passed = (
            result.get("status") == "completed"
            if args.wave == "1B"
            else result.get(
                "all_wave1a1_gates_passed",
                result.get("all_wave1a_gates_passed", False),
            )
        )
        print(json.dumps({
            "wave": args.wave,
            "status": result.get("status"),
            "all_wave1a_gates_passed": (
                result.get("all_wave1a1_gates_passed",
                           result.get("all_wave1a_gates_passed", False))
                if args.wave != "1B" else None
            ),
            "all_wave1b_arm_gates_passed": passed if args.wave == "1B" else None,
        }, separators=(",", ":")), flush=True)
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
