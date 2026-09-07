#!/usr/bin/env bash
#SBATCH --job-name=policy_benchmark
#SBATCH --partition=CPUcompute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=0
#SBATCH --exclude=c[8,10-11]
#SBATCH --time=06:00:00
#SBATCH --output=slurm_logs/%x-%j.out
#SBATCH --error=slurm_logs/%x-%j.err

mkdir -p slurm_logs logs results/evaluation
set -euo pipefail

echo "============================================================"
echo "AlphaLIB Stage F: 5-Policy Closed-Loop Benchmark Evaluation"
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

# 3. Execute 5-Policy Replay Benchmark
python scripts/evaluate_policy_benchmarks.py \
    --max-cycles 100 \
    --actor-path results/rl_training/best_actor.pt \
    --output-dir results/evaluation \
    --use-mock

# 4. Generate Microphysics & DMA Dashboard
python scripts/plot_policy_benchmark_microphysics.py \
    --summary results/evaluation/benchmark_summary.json \
    --output results/evaluation/benchmark_microphysics_dashboard.png

# 5. Generate Stage E RUL Deep-Dive Dashboard
python scripts/plot_rul_prediction_deepdive.py \
    --data results/transition_data/oxford_transitions_2000.npz \
    --actor-model results/rul_prediction/rul_predictor_actor.joblib \
    --critic-model results/rul_prediction/rul_predictor_critic.joblib \
    --output-dir results/rul_prediction

# 6. Generate Single Charge Transients & Phase Portrait Dashboards
python scripts/plot_single_charge_transients.py
python scripts/plot_degradation_phase_portraits.py

# 7. Mirror All Figures to Artifact Directory
ARTIFACT_DIR="/home/zxsun/.gemini/antigravity-ide/brain/1ce31774-040c-4b05-9985-9f874cea3d28"
if [ -d "${ARTIFACT_DIR}" ]; then
    cp results/evaluation/*.png "${ARTIFACT_DIR}/" 2>/dev/null || true
    cp results/rul_prediction/*.png "${ARTIFACT_DIR}/" 2>/dev/null || true
    echo "Successfully mirrored visualization figures to ${ARTIFACT_DIR}"
fi

echo "============================================================"
echo "Stage F Benchmark Evaluation Complete at $(date)"
echo "============================================================"
