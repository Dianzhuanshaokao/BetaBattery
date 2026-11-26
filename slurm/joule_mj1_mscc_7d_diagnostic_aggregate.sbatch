#!/bin/bash
# Track C1-B aggregation. Submit with the array job id it must wait for:
#   sbatch --dependency=afterany:<array_job_id> ...aggregate.sbatch rollover
# The registered fit-replay aggregator runs from the shared checkout so the
# pool schema is byte-identical to the existing ``*n8_s44*`` development pools.
#SBATCH --job-name=c1b_7d_agg
#SBATCH --partition=CPUcompute
#SBATCH --nodelist=c11
#SBATCH --cpus-per-task=1
#SBATCH --mem=0
#SBATCH --time=04:00:00
#SBATCH --output=slurm_logs/%x-%A.out
#SBATCH --error=slurm_logs/%x-%A.err

set -euo pipefail
: "${PROJECT_WORKTREE:?set PROJECT_WORKTREE to the git worktree root}"
BATCH="${1:?usage: aggregate.sbatch <rollover|orthogonal|both>}"

export PYTHONPATH="$PROJECT_WORKTREE/src:$PROJECT_WORKTREE"
export BETABATTERY_RESULTS_DIR="${BETABATTERY_RESULTS_DIR:-/home/zxsun/BetaBattery/results}"
export BETABATTERY_DATA_DIR="${BETABATTERY_DATA_DIR:-/home/zxsun/BetaBattery/data}"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
PYTHON="${PYTHON:-/home/zxsun/miniconda3/envs/pp/bin/python}"

echo "host=$(hostname) batch=${BATCH} worktree=${PROJECT_WORKTREE}"
"$PYTHON" "$PROJECT_WORKTREE/scripts/joule_mj1_mscc_7d_diagnostic_probe.py" \
  aggregate --batch "${BATCH}"
