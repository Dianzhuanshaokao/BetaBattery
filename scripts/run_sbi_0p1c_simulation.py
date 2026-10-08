#!/usr/bin/env python
"""Execute one frozen forward shard; no sampling, refills or training."""

import argparse
import json
import os
from pathlib import Path
import socket

from calibration.sbi_0p1c_simulation import run_shard


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--shard-id", type=int, required=True)
    args = parser.parse_args()
    if not os.getenv("SLURM_JOB_ID") or os.getenv("SLURM_JOB_PARTITION") != "CPUcompute":
        raise RuntimeError("forward execution requires Slurm on CPUcompute")
    runtime = {"slurm_job_id": os.environ["SLURM_JOB_ID"],
               "slurm_array_job_id": os.getenv("SLURM_ARRAY_JOB_ID"),
               "slurm_array_task_id": os.getenv("SLURM_ARRAY_TASK_ID"),
               "partition": os.environ["SLURM_JOB_PARTITION"],
               "node": os.getenv("SLURMD_NODENAME", socket.gethostname())}
    report = run_shard(args.run_root, args.shard_id, runtime=runtime)
    print(json.dumps(report, indent=2), flush=True)
    if report["status"] == "aborted_configuration_error":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
