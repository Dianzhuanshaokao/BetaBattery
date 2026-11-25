#!/bin/bash
#SBATCH --job-name=jmj1_p2_val_eval
#SBATCH --partition=CPUcompute
#SBATCH --exclude=c4,c9
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=0
#SBATCH --time=12:00:00
#SBATCH --array=0-65
#SBATCH --output=slurm_logs/%x-%A_%a.out
#SBATCH --error=slurm_logs/%x-%A_%a.err

set -euo pipefail

cd /home/zxsun/BetaBattery
export PYTHONPATH=src:.
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export BETABATTERY_RESULTS_DIR=/home/zxsun/BetaBattery/results

# 33 validation endpoints x 2 models (0..32 -> Model A, 33..65 -> Model B)
IDX=${SLURM_ARRAY_TASK_ID}
if [ "${IDX}" -lt 33 ]; then
    MODEL_DIR=model/11D/joule_mj1_phase2_ablation_a_keep_y1
    OUT_DIR=results/MSCC/joule_mj1_phase2_ablation/val_replay/model_a_keep_y1
    EP_IDX=${IDX}
else
    MODEL_DIR=model/11D/joule_mj1_phase2_ablation_b_drop_y1
    OUT_DIR=results/MSCC/joule_mj1_phase2_ablation/val_replay/model_b_drop_y1
    EP_IDX=$((IDX - 33))
fi

/home/zxsun/miniconda3/envs/pp/bin/python scripts/joule_mj1_phase2_replay_eval.py \
    run-one \
    --model-dir "${MODEL_DIR}" \
    --eval-manifest results/MSCC/joule_mj1_phase2_ablation/eval_manifests/validation_manifest.json \
    --index "${EP_IDX}" \
    --output-dir "${OUT_DIR}" \
    --draw-seed 0
