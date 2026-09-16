#!/usr/bin/env bash
#SBATCH --job-name=merge_oxford_shards
#SBATCH --partition=CPUcompute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=0
#SBATCH --exclude=c[8,10-11]
#SBATCH --output=slurm_logs/%x-%j.out
#SBATCH --error=slurm_logs/%x-%j.err

mkdir -p slurm_logs
set -euo pipefail

if command -v module &>/dev/null; then
    module purge 2>/dev/null || true
    module load gnu9
fi

PROJECT_ROOT="${SLURM_SUBMIT_DIR:-/home/zxsun/BetaBattery}"
cd "${PROJECT_ROOT}"

source /home/zxsun/miniconda3/etc/profile.d/conda.sh
conda activate pp
export PYTHONPATH=src
PYTHON_EXEC="/home/zxsun/miniconda3/envs/pp/bin/python"

MERGE_OUTPUT="results/transition_data/oxford_transitions_2000.npz"

echo "=========================================================="
echo "Job Name:       ${SLURM_JOB_NAME}"
echo "Slurm Job ID:   ${SLURM_JOB_ID}"
echo "Compute Node:   ${SLURM_NODELIST}"
echo "Target Output:  ${MERGE_OUTPUT}"
echo "Python Exec:    ${PYTHON_EXEC}"
echo "Start Time:     $(date)"
echo "=========================================================="

"${PYTHON_EXEC}" scripts/data_processing/generate_oxford_transitions.py \
    --merge \
    --merge-output "${MERGE_OUTPUT}"

echo "=========================================================="
echo "Merge complete at $(date)"
echo "=========================================================="
