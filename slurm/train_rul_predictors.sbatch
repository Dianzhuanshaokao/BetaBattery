#!/usr/bin/env bash
#SBATCH --job-name=train_rul_head
#SBATCH --partition=CPUcompute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=0
#SBATCH --exclude=c[8,10-11]
#SBATCH --time=04:00:00
#SBATCH --output=slurm_logs/%x-%j.out
#SBATCH --error=slurm_logs/%x-%j.err

mkdir -p slurm_logs logs results/rul_prediction
set -euo pipefail

echo "============================================================"
echo "AlphaLIB Stage E: Action-Conditioned RUL Predictors Training"
echo "Job ID:         ${SLURM_JOB_ID:-local}"
echo "Node:           ${SLURM_NODELIST:-localhost}"
echo "CPUs allocated: ${SLURM_CPUS_PER_TASK:-8}"
echo "Start time:     $(date)"
echo "============================================================"

# 1. Environment Modules: gnu9
if command -v module &>/dev/null; then
    module purge 2>/dev/null || true
    module load gnu9
    module load Miniforge/3 2>/dev/null || true
fi

# 2. Activate Conda Environment pp
PROJECT_DIR="${SLURM_SUBMIT_DIR:-/home/zxsun/BetaBattery}"
cd "${PROJECT_DIR}"

source /home/zxsun/miniconda3/etc/profile.d/conda.sh
conda activate pp

export PYTHONPATH="${PROJECT_DIR}/src:${PROJECT_DIR}"
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}

# 3. Execute Stage E Dual-Mode RUL Predictors Training
python scripts/train_rul_predictors.py \
    --data results/transition_data/oxford_transitions_physics.npz \
    --output-dir results/rul_prediction \
    --n-estimators 300

# 4. Generate Deep-Dive Visualization Dashboard
python scripts/plot_rul_prediction_deepdive.py \
    --data results/transition_data/oxford_transitions_physics.npz \
    --actor-model results/rul_prediction/rul_predictor_actor.joblib \
    --critic-model results/rul_prediction/rul_predictor_critic.joblib \
    --output-dir results/rul_prediction

echo "============================================================"
echo "Stage E RUL Training Complete at $(date)"
echo "============================================================"
