#!/usr/bin/env bash
#SBATCH --job-name=single_transients
#SBATCH --partition=CPUcompute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=0
#SBATCH --exclude=c[8,10-11]
#SBATCH --time=02:00:00
#SBATCH --output=slurm_logs/%x-%j.out
#SBATCH --error=slurm_logs/%x-%j.err

mkdir -p slurm_logs logs results/evaluation
set -euo pipefail

echo "============================================================"
echo "AlphaLIB Stage F: PyBaMM Single-Cycle Transient Dynamics & CV Hold"
echo "Job ID:         ${SLURM_JOB_ID:-local}"
echo "Node:           ${SLURM_NODELIST:-localhost}"
echo "CPUs allocated: ${SLURM_CPUS_PER_TASK:-16}"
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

# 3. Execute PyBaMM Single Charge Transient Simulations
${PYTHON_BIN} scripts/simulate_single_charge_transients.py \
    --output-data results/evaluation/single_charge_transients.npz \
    --actor-path results/rl_training/best_actor.pt

# 4. Generate 9-Panel Transient Dynamics & CV Hold Dashboard
${PYTHON_BIN} scripts/plot_single_charge_transients.py \
    --data-path results/evaluation/single_charge_transients.npz \
    --output results/evaluation/single_charge_transient_dynamics.png

# 5. Mirror Output Figures to IDE Brain Artifact Directory
ARTIFACT_DIR="/home/zxsun/.gemini/antigravity-ide/brain/e573f7f6-5fa5-4e8b-9810-ba14517250c9"
if [ -d "${ARTIFACT_DIR}" ]; then
    mkdir -p "${ARTIFACT_DIR}/dashboards"
    cp results/evaluation/single_charge_transient_dynamics.png "${ARTIFACT_DIR}/single_charge_transient_dynamics.png" 2>/dev/null || true
    cp results/evaluation/single_charge_transient_dynamics.png "${ARTIFACT_DIR}/dashboards/stage_f_single_charge_transients.png" 2>/dev/null || true
fi

echo "============================================================"
echo "Single-Cycle Transient Simulation & Dashboard Complete!"
echo "End time: $(date)"
echo "============================================================"
