#!/usr/bin/env python3
"""Run the pre-authorized Issue #38 Round 0 Track A verification wave."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback

from cccv_simulation.issue38_track_a import (
    atomic_json,
    run_wave1a1,
    run_wave1a2,
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wave", required=True, choices=("1A-1", "1A-2"))
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser


def _run_cpucompute_round5_regressions(repo_root: Path, output_dir: Path) -> dict:
    """Run the four cell-8 solver-backed regressions before 1A-1 physics work."""
    from cccv_simulation.round5_hd_contrast import (
        EXPECTED_DATA_ROOT,
        EXPECTED_RESULTS_ROOT,
    )

    data_root = Path(os.environ.get("BETABATTERY_DATA_DIR", EXPECTED_DATA_ROOT)).resolve()
    if data_root != EXPECTED_DATA_ROOT.resolve():
        raise ValueError("Round5 regression data root differs from the registered cell-8 root")
    command = [
        "/home/zxsun/miniconda3/envs/pp/bin/pytest",
        "-q",
        "tests/test_joule_mj1_round5_hd_contrast.py::test_real_checkpoint_isolated_0p1c_probe_runs_four_charge_discharge_steps",
        "tests/test_joule_mj1_round5_hd_contrast.py::test_real_checkpoint_short_sham_stripping_compensation_reduces_overshoot",
        "tests/test_joule_mj1_round5_hd_contrast.py::test_real_checkpoint_one_cycle_h_and_d_cc_cv_and_conservation",
        "tests/test_joule_mj1_round5_hd_contrast.py::test_real_checkpoint_counterfactual_rpt_batch0_accepts_cycle420_labeled_state",
    ]
    environment = os.environ.copy()
    environment.update({
        "PYTHONPATH": "src:.",
        "BETABATTERY_DATA_DIR": str(data_root),
        "BETABATTERY_RESULTS_DIR": str(EXPECTED_RESULTS_ROOT.resolve()),
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
    })
    completed = subprocess.run(
        command,
        cwd=repo_root,
        env=environment,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )
    report = {
        "test_id": "subtask-track-a-1a1-cell8-regressions",
        "command": command,
        "cwd": str(repo_root),
        "data_root": str(data_root),
        "results_root_read_only": str(EXPECTED_RESULTS_ROOT.resolve()),
        "exit_code": int(completed.returncode),
        "stdout": completed.stdout,
        "started_inside_cpucompute_allocation": True,
        "completed_before_issue38_scientific_solves": True,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    atomic_json(output_dir / "1a1_round5_physical_regressions.json", report)
    print(completed.stdout, end="", flush=True)
    return report


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        if (
            not os.environ.get("SLURM_JOB_ID")
            or os.environ.get("SLURM_JOB_PARTITION") != "CPUcompute"
        ):
            raise RuntimeError("Track A DFN solves and solver-backed regressions require a CPUcompute Slurm allocation")
        if args.wave == "1A-1":
            repo_root = Path(__file__).resolve().parents[1]
            regressions = _run_cpucompute_round5_regressions(repo_root, args.output_dir)
            if regressions["exit_code"] != 0:
                failure = {
                    "status": "cpucompute_round5_regression_failed",
                    "task_id": "subtask-track-a-1a1",
                    "work_item": "1A-1",
                    "physical_regression_result": regressions,
                    "parameter_truth_available": False,
                    "verdict_emitted": False,
                    "release_ready": False,
                    "exact_waveform_match": False,
                    "all_wave1a1_gates_passed": False,
                }
                atomic_json(args.output_dir / "1a1_summary.json", failure)
                return 1
            result = run_wave1a1(
                data_root=args.data_root,
                output_dir=args.output_dir,
                physical_regression_result=regressions,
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
        return 0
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
