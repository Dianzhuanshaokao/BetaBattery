#!/usr/bin/env bash
#SBATCH --job-name=mj1_7d_postfwd
#SBATCH --partition=CPUcompute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=24:00:00
#SBATCH --array=0-2
#SBATCH --no-requeue
#SBATCH --output=slurm_logs/%x-%j.out
#SBATCH --error=slurm_logs/%x-%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?submit from the BetaBattery project root}"
mkdir -p slurm_logs
if command -v module >/dev/null 2>&1; then
    module load gnu9
    module load Miniforge/3
fi
export PYTHONPATH=src:.
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
python_bin="${BETABATTERY_PYTHON:-/home/zxsun/miniconda3/envs/pp/bin/python}"
root="${POSTERIOR_ROOT:?set POSTERIOR_ROOT to the identification result directory}"
"${python_bin}" -u scripts/joule_mj1_7d_posterior_forward.py \
    --selection "${root}/selection.json" \
    --task-id "${SLURM_ARRAY_TASK_ID}" \
    --output-root "${root}" \
    --simulation-config configs/joule_mj1_7d_simulation.json
