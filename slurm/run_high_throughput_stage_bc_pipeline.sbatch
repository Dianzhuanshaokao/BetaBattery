#!/bin/bash
#SBATCH --job-name=alpha-ht-bc-pipeline
#SBATCH --partition=GPUcompute
#SBATCH --nodes=1
#SBATCH --nodelist=c1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=48
#SBATCH --mem=0
#SBATCH --time=04:00:00
#SBATCH --output=slurm_logs/%x-%j.out
#SBATCH --error=slurm_logs/%x-%j.err

set -eo pipefail

mkdir -p slurm_logs logs results/surrogate_calibration results/transition_data results/transition_model

echo "============================================================"
echo "AlphaLIB High-Throughput Stage B & C Pipeline (2,000 Samples)"
echo "Job ID:          ${SLURM_JOB_ID}"
echo "Node:            ${SLURM_NODELIST}"
echo "CPUs allocated:  ${SLURM_CPUS_PER_TASK}"
echo "Start time:      $(date)"
echo "============================================================"

# 1. Module and environment configuration
if command -v module &>/dev/null; then
    module purge 2>/dev/null || true
    module load gnu9
    module load cuda/11.5
fi

source /home/zxsun/miniconda3/etc/profile.d/conda.sh
conda activate pp

cd /home/zxsun/BetaBattery
export PYTHONPATH=.:src

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export MPLCONFIGDIR=/home/zxsun/.cache/codex-tmp/matplotlib-slurm-${SLURM_JOB_ID}
mkdir -p "${MPLCONFIGDIR}"

JOBS=${SLURM_CPUS_PER_TASK:-48}
echo "[Pipeline] Using ${JOBS} parallel simulation workers."

# ------------------------------------------------------------
# STEP 1: Stage B P2D 4-Stage MSCC Sampling (2,000 Samples)
# ------------------------------------------------------------
echo ""
echo "============================================================"
echo ">>> STEP 1: Stage B P2D Transition Sampling (2,000 Samples)"
echo "Start time: $(date)"
echo "============================================================"

python src/degradation/data_factory.py \
  --n-samples 2000 \
  --jobs "${JOBS}" \
  --output results/transition_data/oxford_transitions_physics.npz

echo "[Step 1] Stage B 2,000 transition sampling complete."
echo "  - Dataset: results/transition_data/oxford_transitions_physics.npz"

# ------------------------------------------------------------
# STEP 2: Stage C 10-MLP Deep Ensemble Training
# ------------------------------------------------------------
echo ""
echo "============================================================"
echo ">>> STEP 2: Stage C 10-MLP Deep Ensemble Training"
echo "Start time: $(date)"
echo "============================================================"

python scripts/train_transition_model.py \
  --data-path results/transition_data/oxford_transitions_physics.npz \
  --output-weights results/transition_model/oxford_ensemble_surrogate.npz \
  --num-models 10 \
  --hidden-dim 128 \
  --epochs 70 \
  --batch-size 64 \
  --lr 1e-3

echo "[Step 2] 10-MLP Deep Ensemble training complete."
echo "  - Weights: results/transition_model/oxford_ensemble_surrogate.npz"

# ------------------------------------------------------------
# STEP 3: Multi-Channel Publication-Grade Evaluation Dashboard
# ------------------------------------------------------------
echo ""
echo "============================================================"
echo ">>> STEP 3: Multi-Channel Dashboards & Deep Ensemble Metrics"
echo "Start time: $(date)"
echo "============================================================"

python scripts/visualize_simulation_and_surrogate.py \
  --data-path results/transition_data/oxford_transitions_physics.npz \
  --surrogate-weights results/transition_model/oxford_ensemble_surrogate.npz

echo "[Step 3] Evaluation dashboard complete."
echo "  - Metrics:   results/transition_model/surrogate_evaluation_metrics.json"
echo "  - Dashboard: results/transition_model/surrogate_evaluation_dashboard.png"

# ------------------------------------------------------------
# STEP 4: Sim-to-Real Consistency Audit (Cells 1~8, 511 Transitions)
# ------------------------------------------------------------
echo ""
echo "============================================================"
echo ">>> STEP 4: Sim-to-Real Consistency Audit (511 Transitions)"
echo "Start time: $(date)"
echo "============================================================"

python scripts/audit_sim_to_real_transitions.py

echo "[Step 4] Sim-to-Real consistency audit complete."
echo "  - Report:    results/transition_model/sim_to_real_audit_report.json"
echo "  - Dashboard: results/transition_model/sim_to_real_audit_dashboard.png"

echo ""
echo "============================================================"
echo "AlphaLIB High-Throughput Stage B & C Pipeline FINISHED SUCCESSFULLY!"
echo "Finish time:   $(date)"
echo "============================================================"
