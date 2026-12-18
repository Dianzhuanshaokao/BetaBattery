#!/usr/bin/env python
"""Prepare or run the authorized Issue #38 Track B 11D forward workflows."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import socket
import subprocess
import sys

from identification_11d.issue38_track_b_seed import (
    ROOT,
    prepare_track_b1_identification,
    run_track_b1_identification_cell,
    run_track_b1_smoke,
)


def _git_commit() -> str:
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, check=True, capture_output=True, text=True
    )
    return result.stdout.strip()


def _runtime() -> dict[str, object]:
    thread_env = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
    return {
        "slurm_job_id": os.getenv("SLURM_JOB_ID"),
        "partition": os.getenv("SLURM_JOB_PARTITION"),
        "node": os.getenv("SLURMD_NODENAME", socket.gethostname()),
        "cpus_per_task": os.getenv("SLURM_CPUS_PER_TASK"),
        "thread_environment": {name: os.getenv(name) for name in thread_env},
        "gpu": os.getenv("GPU", "0"),
        "cuda_visible_devices": os.getenv("CUDA_VISIBLE_DEVICES", ""),
        "commit_sha": _git_commit(),
    }


def main(argv: list[str] | None = None) -> int:
    results_root = Path(os.environ.get("BETABATTERY_RESULTS_DIR", ROOT / "results"))
    data_root = Path(os.environ.get("BETABATTERY_DATA_DIR", ROOT / "data"))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=results_root / "CCCV/issue38_round0/track_b_b1_smoke",
    )
    parser.add_argument("--data-root", type=Path, default=data_root)
    parser.add_argument(
        "--prior-config", type=Path, default=ROOT / "configs/sbi_0p1c_prior.json"
    )
    parser.add_argument(
        "--simulation-config", type=Path, default=ROOT / "configs/sbi_0p1c_simulation.json"
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--prepare-identification", action="store_true",
        help="preflight allowlisted observations and freeze Round 1 inputs without DFN solves",
    )
    mode.add_argument(
        "--run-identification-cell", action="store_true",
        help="run one pre-registered three-start local identification on CPUcompute",
    )
    parser.add_argument(
        "--round0-root", type=Path,
        help="read-only verified Round 0 B1 result directory, required for preparation",
    )
    parser.add_argument("--cell-id", type=int, choices=(55, 71, 54))
    parser.add_argument("--prepared-dir", type=Path, help="prepared Round 1 output directory for a cell job")
    args = parser.parse_args(argv)

    if args.prepare_identification:
        if args.round0_root is None:
            parser.error("--round0-root is required with --prepare-identification")
        summary = prepare_track_b1_identification(
            output_dir=args.output_dir,
            round0_root=args.round0_root,
            data_root=args.data_root,
            prior_config_path=args.prior_config,
            simulation_config_path=args.simulation_config,
            commit_sha=_git_commit(),
        )
        print(json.dumps(summary, indent=2, allow_nan=False), flush=True)
        return 0

    if args.run_identification_cell:
        if args.cell_id is None or args.prepared_dir is None:
            parser.error("--cell-id and --prepared-dir are required with --run-identification-cell")
        implementation_paths = [
            "src/identification_11d/issue38_track_b_seed.py",
            "scripts/joule_mj1_issue38_track_b_seed.py",
            "src/identification_11d/startpoint_prior.py",
            "src/identification_11d/startpoint_simulation.py",
            "configs/sbi_0p1c_prior.json",
            "configs/sbi_0p1c_simulation.json",
        ]
        dirty_core = subprocess.run(
            ["git", "diff", "--quiet", "HEAD", "--", *implementation_paths],
            cwd=ROOT, check=False,
        )
        if dirty_core.returncode != 0:
            raise RuntimeError("Round 1 Slurm execution requires the committed clean simulation implementation")
        runtime = _runtime()
        result = run_track_b1_identification_cell(
            prepared_dir=args.prepared_dir,
            cell_id=args.cell_id,
            prior_config_path=args.prior_config,
            simulation_config_path=args.simulation_config,
            runtime=runtime,
        )
        print(json.dumps(result, indent=2, allow_nan=False), flush=True)
        return 0 if result.get("status") in {"completed", "completed_replay_failed", "no_finite_local_candidate"} else 2

    if not os.getenv("SLURM_JOB_ID") or os.getenv("SLURM_JOB_PARTITION") != "CPUcompute":
        raise RuntimeError("DFN execution requires the authorized CPUcompute Slurm job")
    if os.getenv("SLURM_CPUS_PER_TASK") != "1":
        raise RuntimeError("B1 requires exactly one Slurm CPU")
    thread_env = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
    if any(os.getenv(name) != "1" for name in thread_env):
        raise RuntimeError("B1 requires OMP/OPENBLAS/MKL thread counts fixed to one")

    runtime = _runtime()
    os.environ["BETABATTERY_GIT_COMMIT"] = runtime["commit_sha"]
    summary = run_track_b1_smoke(
        output_dir=args.output_dir,
        data_root=args.data_root,
        prior_config_path=args.prior_config,
        simulation_config_path=args.simulation_config,
        runtime=runtime,
    )
    print(json.dumps(summary, indent=2, allow_nan=False), flush=True)
    if summary["key_metrics"]["sha256_chain_verified"] is not True:
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
