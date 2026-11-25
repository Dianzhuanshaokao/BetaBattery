#!/bin/bash
#SBATCH --job-name=jmj1_p2_train_r1
#SBATCH --partition=GPUcompute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=0
#SBATCH --time=24:00:00
#SBATCH --array=0-2
#SBATCH --output=slurm_logs/%x-%A_%a.out
#SBATCH --error=slurm_logs/%x-%A_%a.err

set -euo pipefail

cd /home/zxsun/BetaBattery
export PYTHONPATH=src:.
export BETABATTERY_RESULTS_DIR=/home/zxsun/BetaBattery/results

CONFIGS=(
    results/MSCC/joule_mj1_phase2_ablation/configs/model_c_iw_clean.json
    results/MSCC/joule_mj1_phase2_ablation/configs/model_d_iw_vjitter.json
    results/MSCC/joule_mj1_phase2_ablation/configs/model_e_pcv_clean.json
)

/home/zxsun/miniconda3/envs/pp/bin/python scripts/joule_mj1_phase2_train.py \
    --config "${CONFIGS[$SLURM_ARRAY_TASK_ID]}" \
    --diagnostic-samples 32
