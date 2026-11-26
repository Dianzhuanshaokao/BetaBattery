#!/bin/bash
# Track C1-B orthogonal 2^4 development pool: 2 ``n8_s44`` anchors x 16 design rows.
# Submit from the shared checkout so the relative log paths land in its slurm_logs/.
#SBATCH --job-name=c1b_7d_ortho
#SBATCH --partition=CPUcompute
#SBATCH --nodelist=c11
#SBATCH --cpus-per-task=1
#SBATCH --mem=0
#SBATCH --time=24:00:00
#SBATCH --array=0-31
#SBATCH --output=slurm_logs/%x-%A_%a.out
#SBATCH --error=slurm_logs/%x-%A_%a.err

set -euo pipefail
: "${PROJECT_WORKTREE:?set PROJECT_WORKTREE to the git worktree root}"

export PYTHONPATH="$PROJECT_WORKTREE/src:$PROJECT_WORKTREE"
export BETABATTERY_RESULTS_DIR="${BETABATTERY_RESULTS_DIR:-/home/zxsun/BetaBattery/results}"
export BETABATTERY_DATA_DIR="${BETABATTERY_DATA_DIR:-/home/zxsun/BetaBattery/data}"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
PYTHON="${PYTHON:-/home/zxsun/miniconda3/envs/pp/bin/python}"

echo "host=$(hostname) task=${SLURM_ARRAY_TASK_ID} worktree=${PROJECT_WORKTREE}"
"$PYTHON" "$PROJECT_WORKTREE/scripts/joule_mj1_mscc_7d_diagnostic_probe.py" \
  run-task --batch orthogonal --task-index "${SLURM_ARRAY_TASK_ID}"
