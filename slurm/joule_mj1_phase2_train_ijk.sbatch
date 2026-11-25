#!/bin/bash
#SBATCH --job-name=jmj1_p2_train_ijk
#SBATCH --partition=GPUcompute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=0
#SBATCH --time=12:00:00
#SBATCH --no-requeue
#SBATCH --array=0-2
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

CONFIGS=(
  "results/MSCC/joule_mj1_phase2_ablation/configs/model_i_r1r2_pcv16_vdrop05.json"
  "results/MSCC/joule_mj1_phase2_ablation/configs/model_j_r1r2_pcv16_vdrop12_w512.json"
  "results/MSCC/joule_mj1_phase2_ablation/configs/model_k_r1r2_pcv16_qdom_vdrop15.json"
)
CFG="${CONFIGS[$SLURM_ARRAY_TASK_ID]}"

echo "Host: $(hostname)"
echo "Job ID: ${SLURM_JOB_ID:-none}"
echo "Config: ${CFG}"

exec "${PYTHON_BIN}" scripts/joule_mj1_phase2_train.py --config "${CFG}" --diagnostic-samples 16
