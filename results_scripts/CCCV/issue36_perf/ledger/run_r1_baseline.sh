#!/usr/bin/env bash
set -euo pipefail
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export PYTHONPATH="/home/zxsun/.t3/worktrees/BetaBattery/feat-issue-36-perf-84c4493dcb3c34e2/src:/home/zxsun/.t3/worktrees/BetaBattery/feat-issue-36-perf-84c4493dcb3c34e2"
export BETABATTERY_DATA_DIR="/home/zxsun/BetaBattery/data"
export BETABATTERY_RESULTS_DIR="/home/zxsun/BetaBattery/results"
cd "/home/zxsun/.t3/worktrees/BetaBattery/feat-issue-36-perf-84c4493dcb3c34e2"
echo "HOST=$(hostname) JOB_ID=${SLURM_JOB_ID:-none} SHA=$(git rev-parse HEAD) START=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
conda run -n pp python -u scripts/joule_mj1_perf_benchmark.py \
  --mode all \
  --data-dir /home/zxsun/BetaBattery/data \
  --results-dir /home/zxsun/BetaBattery/results \
  --staging-dir /home/zxsun/BetaBattery/results/CCCV/issue36_perf/.staging_round1_baseline \
  --output-dir /home/zxsun/BetaBattery/results/CCCV/issue36_perf/round1_baseline
echo "END=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
