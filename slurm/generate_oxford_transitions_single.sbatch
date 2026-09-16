#!/usr/bin/env bash
#SBATCH --job-name=oxford_p2d_single
#SBATCH --partition=CPUcompute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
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

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

N_SAMPLES=${N_SAMPLES:-1000}
JOBS=${JOBS:-16}
OUTPUT=${OUTPUT:-results/transition_data/oxford_transitions_1000.npz}

echo "=== Generating Oxford Kokam Transitions (${N_SAMPLES} samples on ${SLURM_NODELIST}) ==="

"${PYTHON_EXEC}" src/degradation/data_factory.py \
    --n-samples "${N_SAMPLES}" \
    --jobs "${JOBS}" \
    --output "${OUTPUT}" \
    --capacity-ah 0.74

echo "=== Complete ==="
