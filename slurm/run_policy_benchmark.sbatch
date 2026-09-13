#!/usr/bin/env bash
#SBATCH --job-name=policy_benchmark
#SBATCH --partition=CPUcompute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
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
fi

# 2. Python Environment Configuration
PROJECT_DIR="${SLURM_SUBMIT_DIR:-/home/zxsun/BetaBattery}"
cd "${PROJECT_DIR}"

PYTHON_BIN="/home/zxsun/miniconda3/envs/pp/bin/python"
export PYTHONPATH="${PROJECT_DIR}/src:${PROJECT_DIR}"
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-16}
export MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK:-16}

# 3. Execute 5-Policy Replay Benchmark (50 cycles for robust degradation extrapolation)
${PYTHON_BIN} scripts/evaluate_policy_benchmarks.py \
    --max-cycles 50 \
    --actor-path results/rl_training/best_actor.pt \
    --output-dir results/evaluation

# 4. Generate Microphysics & DMA Dashboard
${PYTHON_BIN} scripts/plot_policy_benchmark_microphysics.py \
    --summary results/evaluation/benchmark_summary.json \
    --output results/evaluation/benchmark_microphysics_dashboard.png

# 5. Generate Stage E RUL Deep-Dive Dashboard
${PYTHON_BIN} scripts/plot_rul_prediction_deepdive.py \
    --data results/transition_data/oxford_transitions_physics.npz \
    --actor-model results/rul_prediction/rul_predictor_actor.joblib \
    --critic-model results/rul_prediction/rul_predictor_critic.joblib \
    --output-dir results/rul_prediction

# 6. Generate Single Charge Transients & Phase Portrait Dashboards
${PYTHON_BIN} scripts/simulate_single_charge_transients.py
${PYTHON_BIN} scripts/plot_single_charge_transients.py
${PYTHON_BIN} scripts/plot_degradation_phase_portraits.py

# 7. Mirror All Figures to IDE Brain Artifact Directory
ARTIFACT_DIR="/home/zxsun/.gemini/antigravity-ide/brain/e573f7f6-5fa5-4e8b-9810-ba14517250c9"
if [ -d "${ARTIFACT_DIR}" ]; then
    mkdir -p "${ARTIFACT_DIR}/dashboards"
    cp results/transition_data/*.png "${ARTIFACT_DIR}/" 2>/dev/null || true
    cp results/transition_model/*.png "${ARTIFACT_DIR}/" 2>/dev/null || true
    cp results/rl_training/*.png "${ARTIFACT_DIR}/" 2>/dev/null || true
    cp results/rul_prediction/*.png "${ARTIFACT_DIR}/" 2>/dev/null || true
    cp results/evaluation/*.png "${ARTIFACT_DIR}/" 2>/dev/null || true
    # Also copy to dashboards subfolder for structured artifact view
    cp results/transition_data/p2d_simulation_metrics_dashboard.png "${ARTIFACT_DIR}/dashboards/stage_b_p2d_metrics.png" 2>/dev/null || true
    cp results/transition_model/surrogate_evaluation_dashboard.png "${ARTIFACT_DIR}/dashboards/stage_c_surrogate_evaluation.png" 2>/dev/null || true
    cp results/rl_training/rl_training_curves.png "${ARTIFACT_DIR}/dashboards/stage_d_rl_training.png" 2>/dev/null || true
    cp results/rul_prediction/rul_prediction_deepdive_dashboard.png "${ARTIFACT_DIR}/dashboards/stage_e_rul_deepdive.png" 2>/dev/null || true
    cp results/evaluation/benchmark_comparison_dashboard.png "${ARTIFACT_DIR}/dashboards/stage_f_benchmark_comparison.png" 2>/dev/null || true
    cp results/evaluation/benchmark_microphysics_dashboard.png "${ARTIFACT_DIR}/dashboards/stage_f_benchmark_microphysics.png" 2>/dev/null || true
    cp results/evaluation/single_charge_transient_dynamics.png "${ARTIFACT_DIR}/dashboards/stage_f_single_charge_transients.png" 2>/dev/null || true
    echo "Successfully mirrored visualization figures to ${ARTIFACT_DIR}"
fi

echo "============================================================"
echo "Stage F Benchmark Evaluation Complete at $(date)"
echo "============================================================"
