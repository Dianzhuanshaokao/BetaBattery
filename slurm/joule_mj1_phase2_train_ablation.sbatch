#!/bin/bash
#SBATCH --job-name=jmj1_p2_train_a1
#SBATCH --partition=GPUcompute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=0
#SBATCH --time=24:00:00
#SBATCH --array=0-1
#SBATCH --output=slurm_logs/%x-%A_%a.out
#SBATCH --error=slurm_logs/%x-%A_%a.err

set -euo pipefail

cd /home/zxsun/BetaBattery
export PYTHONPATH=src:.
export BETABATTERY_RESULTS_DIR=/home/zxsun/BetaBattery/results

CONFIGS=(
    results/MSCC/joule_mj1_phase2_ablation/configs/model_a_keep_y1.json
    results/MSCC/joule_mj1_phase2_ablation/configs/model_b_drop_y1.json
)

/home/zxsun/miniconda3/envs/pp/bin/python scripts/joule_mj1_phase2_train.py \
    --config "${CONFIGS[$SLURM_ARRAY_TASK_ID]}" \
    --diagnostic-samples 256
