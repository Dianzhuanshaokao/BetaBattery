#!/usr/bin/env bash
# Train the shared interval NSF on GPUcompute with the pp PyTorch CUDA wheel.
# The pp wheel carries CUDA 12.8; the cluster's CUDA 11.5 module is not loaded.
#SBATCH --job-name=joule_7d_interval_train
#SBATCH --partition=GPUcompute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=0
#SBATCH --time=24:00:00
#SBATCH --output=slurm_logs/%x-%j.out
#SBATCH --error=slurm_logs/%x-%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?submit from the BetaBattery project root}"
mkdir -p slurm_logs

if command -v module >/dev/null 2>&1; then
    module purge 2>/dev/null || true
    module load gnu9/9.3.0
    module load Miniforge/3
fi

export PYTHONPATH=src:.
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
python_bin="${BETABATTERY_PYTHON:-/home/zxsun/miniconda3/envs/pp/bin/python}"
dataset="${BETABATTERY_INTERVAL_DATASET:?set BETABATTERY_INTERVAL_DATASET to the completed dataset.npz}"
config="${BETABATTERY_INTERVAL_MODEL_CONFIG:-configs/joule_mj1_7d_posterior.json}"
output_dir="${BETABATTERY_INTERVAL_MODEL_OUTPUT:-model/7D/joule_mj1_7d_interval_model}"

nvidia-smi --query-gpu=name,driver_version,memory.total,compute_cap --format=csv,noheader
"${python_bin}" -u scripts/joule_mj1_7d_interval_train.py \
    --dataset "${dataset}" \
    --config "${config}" \
    --output-dir "${output_dir}"
