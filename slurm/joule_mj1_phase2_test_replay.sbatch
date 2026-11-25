#!/bin/bash
#SBATCH --job-name=jmj1_p2_test_eval
#SBATCH --partition=CPUcompute
#SBATCH --exclude=c4,c9
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=0
#SBATCH --time=12:00:00
#SBATCH --array=0-20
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

: "${PHASE2_TEST_MODEL_DIR:?Set PHASE2_TEST_MODEL_DIR before sbatch}"
: "${PHASE2_TEST_OUT_DIR:?Set PHASE2_TEST_OUT_DIR before sbatch}"
: "${PHASE2_VALIDATION_SUMMARY:?Set PHASE2_VALIDATION_SUMMARY to the complete 33/33 summary for PHASE2_TEST_MODEL_DIR before sbatch}"

/home/zxsun/miniconda3/envs/pp/bin/python scripts/joule_mj1_phase2_replay_eval.py \
    run-one \
    --model-dir "${PHASE2_TEST_MODEL_DIR}" \
    --eval-manifest results/MSCC/joule_mj1_phase2_ablation/eval_manifests/test_manifest.json \
    --index "${SLURM_ARRAY_TASK_ID}" \
    --output-dir "${PHASE2_TEST_OUT_DIR}" \
    --validation-summary "${PHASE2_VALIDATION_SUMMARY}" \
    --draw-seed 0
