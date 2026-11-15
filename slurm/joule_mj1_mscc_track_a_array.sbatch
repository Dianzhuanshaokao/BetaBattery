#!/bin/bash
#SBATCH --job-name=mj1_mscc_track_a_arr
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

if [[ -z "${PYTHON_BIN:-}" ]]; then
  if [[ -n "${CONDA_PREFIX:-}" && -x "${CONDA_PREFIX}/bin/python" ]]; then
    PYTHON_BIN="${CONDA_PREFIX}/bin/python"
  else
    PYTHON_BIN="$(command -v python3 || command -v python)"
  fi
fi
TASK_INDEX="${SLURM_ARRAY_TASK_ID:?Submit with --array=0-(M-1)}"

echo "Host: $(hostname)"
echo "Job ID: ${SLURM_JOB_ID:-none} ArrayTask: ${TASK_INDEX}"
echo "Args: $*"

exec "${PYTHON_BIN}" scripts/joule_mj1_mscc_track_a.py --particle-index "${TASK_INDEX}" "$@"
