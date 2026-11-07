#!/usr/bin/env bash
# 7D GPU training. Weights are published under model/7D/<run>/; results/7D/training/<run>/
# keeps the per-epoch log, scenario provenance and training manifest.
# Do not module load cuda/11.5: the pp torch build carries its own CUDA runtime.
#SBATCH --job-name=mj1_7d_train
#SBATCH --partition=GPUcompute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=0
#SBATCH --time=08:00:00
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
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
python_bin="${BETABATTERY_PYTHON:-/home/zxsun/miniconda3/envs/pp/bin/python}"
config="${TRAINING_CONFIG:-configs/joule_mj1_7d_posterior.json}"
dataset="${TRAINING_DATASET:?set TRAINING_DATASET to the frozen candidate directory}"
output_dir="${BETABATTERY_RESULTS_DIR:-results}/7D/training/${SLURM_JOB_ID}"
if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader || true
fi
"${python_bin}" -u scripts/joule_mj1_7d_train.py \
    --config "${config}" \
    --dataset-root "${dataset}" \
    --output-dir "${output_dir}"
