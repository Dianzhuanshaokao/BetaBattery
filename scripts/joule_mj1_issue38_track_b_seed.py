#!/usr/bin/env python
"""Run the authorized Issue #38 Round 0 B1 seed throughput smoke on CPUcompute."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import socket
import subprocess
import sys

from identification_11d.issue38_track_b_seed import ROOT, run_track_b1_smoke


def _git_commit() -> str:
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, check=True, capture_output=True, text=True
    )
    return result.stdout.strip()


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
    args = parser.parse_args(argv)

    if not os.getenv("SLURM_JOB_ID") or os.getenv("SLURM_JOB_PARTITION") != "CPUcompute":
        raise RuntimeError("DFN execution requires the authorized CPUcompute Slurm job")
    if os.getenv("SLURM_CPUS_PER_TASK") != "1":
        raise RuntimeError("B1 requires exactly one Slurm CPU")
    thread_env = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
    if any(os.getenv(name) != "1" for name in thread_env):
        raise RuntimeError("B1 requires OMP/OPENBLAS/MKL thread counts fixed to one")

    runtime = {
        "slurm_job_id": os.environ["SLURM_JOB_ID"],
        "partition": os.environ["SLURM_JOB_PARTITION"],
        "node": os.getenv("SLURMD_NODENAME", socket.gethostname()),
        "cpus_per_task": os.getenv("SLURM_CPUS_PER_TASK"),
        "thread_environment": {name: os.environ[name] for name in thread_env},
        "gpu_count": 0,
        "commit_sha": _git_commit(),
    }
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
