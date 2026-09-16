#!/usr/bin/env bash
#SBATCH --job-name=oxford_p2d_trans
#SBATCH --partition=CPUcompute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=0
#SBATCH --exclude=c[8,10-11]
#SBATCH --array=0-19%10
#SBATCH --output=slurm_logs/%x-%A_%a.out
#SBATCH --error=slurm_logs/%x-%A_%a.err

# Ensure Slurm log directory exists
mkdir -p slurm_logs
set -euo pipefail

# Dynamic Module Management (Yanli HPC Cluster OpenHPC + Lmod)
if command -v module &>/dev/null; then
    module purge 2>/dev/null || true
    module load gnu9
fi

# Project Environment Setup
PROJECT_ROOT="${SLURM_SUBMIT_DIR:-/home/zxsun/BetaBattery}"
cd "${PROJECT_ROOT}"

# Activate conda environment
source /home/zxsun/miniconda3/etc/profile.d/conda.sh
conda activate pp
export PYTHONPATH=src
PYTHON_EXEC="/home/zxsun/miniconda3/envs/pp/bin/python"

# Thread isolation for multi-process PyBaMM / CasADi solving
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

# Configuration
NUM_SHARDS=20
SAMPLES_PER_SHARD=100
WORKER_JOBS=8
CAPACITY_AH=0.74
SHARD_ID="${SLURM_ARRAY_TASK_ID}"

echo "=========================================================="
echo "Job Name:           ${SLURM_JOB_NAME}"
echo "Array Task ID:      ${SHARD_ID} / ${NUM_SHARDS}"
echo "Compute Node:       ${SLURM_NODELIST}"
echo "Samples per Shard:  ${SAMPLES_PER_SHARD}"
echo "Worker Threads:     ${WORKER_JOBS}"
echo "Cell Capacity:      ${CAPACITY_AH} Ah (Oxford Kokam SLPB)"
echo "Python Executable:  ${PYTHON_EXEC}"
echo "Start Time:         $(date)"
echo "=========================================================="

"${PYTHON_EXEC}" scripts/data_processing/generate_oxford_transitions.py \
    --shard-id "${SHARD_ID}" \
    --num-shards "${NUM_SHARDS}" \
    --samples-per-shard "${SAMPLES_PER_SHARD}" \
    --jobs "${WORKER_JOBS}" \
    --capacity-ah "${CAPACITY_AH}"

echo "=========================================================="
echo "Shard ${SHARD_ID} Complete at $(date)"
echo "=========================================================="
