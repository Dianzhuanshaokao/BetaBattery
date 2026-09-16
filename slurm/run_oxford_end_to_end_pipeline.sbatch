#!/bin/bash
#SBATCH --job-name=alpha-oxford-pipeline
#SBATCH --partition=GPUcompute
#SBATCH -w c1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --gres=gpu:1
#SBATCH --mem=0
#SBATCH --time=04:00:00
#SBATCH --output=slurm_logs/%x-%j.out
#SBATCH --error=slurm_logs/%x-%j.err

set -eo pipefail

mkdir -p slurm_logs logs results/surrogate_calibration results/transition_data results/transition_model

echo "============================================================"
echo "AlphaLIB Oxford Kokam End-to-End Digital Twin Pipeline"
echo "Job ID:         ${SLURM_JOB_ID}"
echo "Node:           ${SLURM_NODELIST}"
echo "CPUs allocated: ${SLURM_CPUS_PER_TASK}"
echo "Start time:     $(date)"
echo "============================================================"

# 1. Environment configuration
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

JOBS=${SLURM_CPUS_PER_TASK:-32}
echo "[Pipeline] Using ${JOBS} parallel simulation workers."

# ------------------------------------------------------------
# STEP 1: Stage A Calibration (Oxford Kokam P2D Inversion)
# ------------------------------------------------------------
echo ""
echo "============================================================"
echo ">>> STEP 1: Stage A Surrogate Calibration on Oxford Kokam"
echo "Start time: $(date)"
echo "============================================================"

if [ "${FORCE_STAGE_A:-0}" = "1" ] || [ ! -f results/surrogate_calibration/posterior_distribution.json ] || [ ! -f results/surrogate_calibration/residual_bias.json ]; then
    python src/calibration/run_surrogate_calibration.py \
      --mode full \
      --data-root /home/zxsun/BetaBattery/data/Oxford_Kokam/cleaned \
      --folders 40T_DriveCycle_Oxford_Kokam_cell_1 \
      --max-checkpoints 3 \
      --simulations 50 \
      --jobs "${JOBS}" \
      --cycles 10 \
      --epochs 300 \
      --inverse-steps 1000 \
      --output-dir results/surrogate_calibration \
      --solver-preference idaklu \
      --export-posterior-config configs/posterior_sampling_config.json

    echo "[Step 1] Stage A calibration complete."
    echo "  - Posterior: results/surrogate_calibration/posterior_distribution.json"
    echo "  - Residuals: results/surrogate_calibration/residual_bias.json"
else
    echo "[Step 1] Verified Stage A calibration outputs found, reusing posterior and residuals."
    echo "  - Posterior: results/surrogate_calibration/posterior_distribution.json"
    echo "  - Residuals: results/surrogate_calibration/residual_bias.json"
fi

# ------------------------------------------------------------
# STEP 2: Stage B State Transition Data Factory Sampling (4-Stage MSCC)
# ------------------------------------------------------------
echo ""
echo "============================================================"
echo ">>> STEP 2: Stage B P2D State Transition Data Factory (4-Stage MSCC)"
echo "Start time: $(date)"
echo "============================================================"

python src/degradation/data_factory.py \
  --n-samples 100 \
  --jobs "${JOBS}" \
  --output results/transition_data/oxford_transitions.npz

echo "[Step 2] Stage B transition sampling complete."
echo "  - Dataset: results/transition_data/oxford_transitions.npz"

# ------------------------------------------------------------
# STEP 3: Stage C Surrogate Fitting & Stage D Rollout Verification
# ------------------------------------------------------------
echo ""
echo "============================================================"
echo ">>> STEP 3: Stage C Surrogate Fitting & Stage D Rollout"
echo "Start time: $(date)"
echo "============================================================"

python scripts/run_end_to_end_rollout.py \
  --transition-data results/transition_data/oxford_transitions.npz \
  --surrogate-weights results/transition_data/surrogate_model.npz \
  --residual-bias results/surrogate_calibration/residual_bias.json \
  --episodes 10 \
  --steps-per-episode 30 \
  --output-report results/surrogate_calibration/closed_loop_report.json

# ------------------------------------------------------------
# STEP 4: Publication-Grade Multi-Channel Metrics Dashboard
# ------------------------------------------------------------
echo ""
echo "============================================================"
echo ">>> STEP 4: Multi-Channel Dashboards & Deep Ensemble Metrics"
echo "Start time: $(date)"
echo "============================================================"

python scripts/visualize_simulation_and_surrogate.py \
  --data-path results/transition_data/oxford_transitions.npz \
  --surrogate-weights results/transition_data/surrogate_model.npz

echo ""
echo "============================================================"
echo "AlphaLIB Oxford Kokam End-to-End Pipeline FINISHED SUCCESSFULLY!"
echo "Finish time:   $(date)"
echo "============================================================"
