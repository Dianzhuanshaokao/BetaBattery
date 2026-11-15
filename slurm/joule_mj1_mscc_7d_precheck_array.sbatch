#!/bin/bash
#SBATCH --job-name=mj1_mscc_7d_precheck_arr
#SBATCH --partition=CPUcompute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=0
#SBATCH --time=24:00:00
#SBATCH --no-requeue
#SBATCH --output=slurm_logs/%x-%A_%a.out
#SBATCH --error=slurm_logs/%x-%A_%a.err

set -euo pipefail

cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
mkdir -p slurm_logs

export PYTHONPATH="src:."
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

PYTHON_BIN="${PYTHON_BIN:-/home/zxsun/miniconda3/envs/pp/bin/python}"
TASK_INDEX="${SLURM_ARRAY_TASK_ID:?Submit with --array=0-(N-1)}"

echo "Host: $(hostname)"
echo "Job ID: ${SLURM_JOB_ID:-none} ArrayTask: ${TASK_INDEX}"
echo "Args: $*"

exec "${PYTHON_BIN}" scripts/joule_mj1_mscc_7d_precheck.py --sample-index "${TASK_INDEX}" "$@"
