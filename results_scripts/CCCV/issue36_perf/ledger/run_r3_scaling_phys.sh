#!/usr/bin/env bash
set -euo pipefail

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export PYTHONPATH="src:."
export BETABATTERY_RESULTS_DIR="/home/zxsun/BetaBattery/results"
export BETABATTERY_DATA_DIR="/home/zxsun/BetaBattery/data"

cd /home/zxsun/.t3/worktrees/BetaBattery/feat-issue-36-perf-84c4493dcb3c34e2
echo "HOST=$(hostname) JOB_ID=${SLURM_JOB_ID:-none} SHA=$(git rev-parse HEAD) NTASKS=${SLURM_NTASKS:-none}"

exec /home/zxsun/miniconda3/envs/pp/bin/python scripts/joule_mj1_perf_scaling.py \
  --run-all \
  --staging-dir /home/zxsun/BetaBattery/results/CCCV/issue36_perf/.staging_round3_scaling \
  --output-dir /home/zxsun/BetaBattery/results/CCCV/issue36_perf/round3_scaling \
  --contract-digest fnv1a64-utf16:e1c5ca5798dded7b \
  --ledger-round 3 \
  --results-dir /home/zxsun/BetaBattery/results
