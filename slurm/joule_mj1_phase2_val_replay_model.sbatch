#!/bin/bash
#SBATCH --job-name=jmj1_p2_val_m
#SBATCH --partition=CPUcompute
#SBATCH --exclude=c4,c9
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=0
#SBATCH --time=12:00:00
#SBATCH --array=0-32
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

: "${PHASE2_VAL_MODEL_DIR:?Set PHASE2_VAL_MODEL_DIR before sbatch}"
: "${PHASE2_VAL_OUT_DIR:?Set PHASE2_VAL_OUT_DIR before sbatch}"

/home/zxsun/miniconda3/envs/pp/bin/python scripts/joule_mj1_phase2_replay_eval.py \
    run-one \
    --model-dir "${PHASE2_VAL_MODEL_DIR}" \
    --eval-manifest results/MSCC/joule_mj1_phase2_ablation/eval_manifests/validation_manifest.json \
    --index "${SLURM_ARRAY_TASK_ID}" \
    --output-dir "${PHASE2_VAL_OUT_DIR}" \
    --draw-seed 0
