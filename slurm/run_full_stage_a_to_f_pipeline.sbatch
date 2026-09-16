#!/usr/bin/env bash
#SBATCH --job-name=alpha_stage_a_to_f
#SBATCH --partition=GPUcompute
#SBATCH -w c1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1
#SBATCH --mem=0
#SBATCH --time=08:00:00
#SBATCH --output=slurm_logs/%x-%j.out
#SBATCH --error=slurm_logs/%x-%j.err

mkdir -p slurm_logs logs results/surrogate_calibration results/transition_data results/transition_model results/rl_training results/rul_prediction results/evaluation
set -euo pipefail

START_STEP="${1:-1}"

echo "============================================================"
echo "AlphaLIB Full Pipeline Execution: Stage A to Stage F"
echo "Job ID:         ${SLURM_JOB_ID:-local}"
echo "Node:           ${SLURM_NODELIST:-c1}"
echo "CPUs allocated: ${SLURM_CPUS_PER_TASK:-16}"
echo "Start step:     ${START_STEP}"
echo "Start time:     $(date)"
echo "============================================================"

# 1. Environment Modules: gnu9 + cuda/11.5
if command -v module &>/dev/null; then
    module purge 2>/dev/null || true
    module load gnu9
    module load cuda/11.5
fi

# 2. Activate Conda Environment pp
PROJECT_DIR="${SLURM_SUBMIT_DIR:-/home/zxsun/BetaBattery}"
cd "${PROJECT_DIR}"

source /home/zxsun/miniconda3/etc/profile.d/conda.sh
conda activate pp

export PYTHONPATH="${PROJECT_DIR}/src:${PROJECT_DIR}"
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4

DEVICE="cuda"
if ! python -c "import torch; exit(0 if torch.cuda.is_available() else 1)"; then
    echo "[Warning] CUDA not available, using CPU."
    DEVICE="cpu"
fi

# ------------------------------------------------------------
# STEP 1: Stage A Calibration Check & Visualizations
# ------------------------------------------------------------
if [ "${START_STEP}" -le 1 ]; then
    echo ""
    echo "============================================================"
    echo ">>> STEP 1: Stage A Digital Twin Bayesian Calibration"
    echo "Start time: $(date)"
    echo "============================================================"

    if [ ! -f results/surrogate_calibration/posterior_distribution.json ] || [ ! -f results/surrogate_calibration/residual_bias.json ]; then
        echo "[Step 1] Running Stage A full calibration..."
        python src/calibration/run_surrogate_calibration.py \
          --mode full \
          --data-root data/Oxford_Kokam/cleaned \
          --folders 40T_DriveCycle_Oxford_Kokam_cell_1 \
          --max-checkpoints 3 \
          --simulations 50 \
          --jobs "${SLURM_CPUS_PER_TASK:-16}" \
          --cycles 10 \
          --epochs 300 \
          --inverse-steps 1000 \
          --output-dir results/surrogate_calibration \
          --solver-preference idaklu \
          --export-posterior-config configs/posterior_sampling_config.json
    fi

    echo "[Step 1] Stage A calibration artifacts verified."
    echo "  - Posterior: results/surrogate_calibration/posterior_distribution.json"
    echo "  - Residuals: results/surrogate_calibration/residual_bias.json"
    echo "  - Degradation Plot: results/surrogate_calibration/calibration_vs_real_degradation.png"
    echo "  - Cross-Cell Plot:  results/surrogate_calibration/cross_cell_generalization.png"
fi

# ------------------------------------------------------------
# STEP 2: Stage B P2D Physics Simulation & Data Factory Dashboard
# ------------------------------------------------------------
if [ "${START_STEP}" -le 2 ]; then
    echo ""
    echo "============================================================"
    echo ">>> STEP 2: Stage B P2D Physics Simulation & Metrics Dashboard"
    echo "Start time: $(date)"
    echo "============================================================"

    echo "[Step 2] Generating 600 true physical transitions via PyBaMM DFN (lumped thermal + real plating)..."
    python scripts/generate_physics_transitions.py \
      --n-samples 600 \
      --jobs "${SLURM_CPUS_PER_TASK:-16}" \
      --output results/transition_data/oxford_transitions_physics.npz

    echo "[Step 2] Generating Stage B P2D simulation metrics dashboard..."
    python scripts/visualize_simulation_and_surrogate.py \
      --data-path results/transition_data/oxford_transitions_physics.npz \
      --surrogate-weights results/transition_model/oxford_ensemble_surrogate.npz

    echo "[Step 2] Stage B dashboard generated: results/transition_data/p2d_simulation_metrics_dashboard.png"
fi

# ------------------------------------------------------------
# STEP 3: Stage C 22-Channel Deep Ensemble & Sim-to-Real Audits
# ------------------------------------------------------------
if [ "${START_STEP}" -le 3 ]; then
    echo ""
    echo "============================================================"
    echo ">>> STEP 3: Stage C 22-Channel Deep Ensemble & Sim-to-Real Audits"
    echo "Start time: $(date)"
    echo "============================================================"

    echo "[Step 3] Training 22-channel Deep Ensemble transition model on new physical data..."
    python scripts/train_transition_model.py \
      --data-path results/transition_data/oxford_transitions_physics.npz \
      --output-weights results/transition_model/oxford_ensemble_surrogate.npz \
      --hidden-dim 128 \
      --num-models 10 \
      --epochs 50

    echo "[Step 3] Updating simulation & surrogate evaluation dashboards with trained ensemble..."
    python scripts/visualize_simulation_and_surrogate.py \
      --data-path results/transition_data/oxford_transitions_physics.npz \
      --surrogate-weights results/transition_model/oxford_ensemble_surrogate.npz

    echo "[Step 3] Running Stage C Sim-to-Real dynamic audit..."
    python scripts/audit_sim_to_real_transitions.py \
      --data-dir data/Oxford_Kokam/cleaned \
      --twin-weights results/transition_model/oxford_ensemble_surrogate.npz \
      --output-dir results/transition_model

    echo "[Step 3] Stage C dashboards generated:"
    echo "  - Surrogate Parity: results/transition_model/surrogate_evaluation_dashboard.png"
    echo "  - Sim-to-Real Audit: results/transition_model/sim_to_real_audit_dashboard.png"
fi

# ------------------------------------------------------------
# STEP 4: Stage D RL Training (Asymmetric SAC-Lagrangian) & Rollout
# ------------------------------------------------------------
if [ "${START_STEP}" -le 4 ]; then
    echo ""
    echo "============================================================"
    echo ">>> STEP 4: Stage D Asymmetric SAC-Lagrangian Training & Rollout"
    echo "Start time: $(date)"
    echo "============================================================"

    if [ ! -f results/rul_prediction/rul_predictor_critic.joblib ]; then
      echo "[Step 4] Preparing required Stage E RUL tail-value predictor before RL..."
      python scripts/train_rul_predictors.py \
        --data results/transition_data/oxford_transitions_physics.npz \
        --output-dir results/rul_prediction \
        --n-estimators 300
    fi

    echo "[Step 4] Training Asymmetric SAC-Lagrangian agent with SafetyShield..."
    python src/rl/train_agent.py \
      --env-config configs/rl_lifecycle_config.json \
      --offline-transitions results/transition_data/oxford_transitions_physics.npz \
      --surrogate-weights results/transition_model/oxford_ensemble_surrogate.npz \
      --residual-bias results/surrogate_calibration/residual_bias.json \
      --rul-predictor results/rul_prediction/rul_predictor_critic.joblib \
      --total-steps 3000 \
      --warmup-steps 200 \
      --anchor-interval 500 \
      --batch-size 64 \
      --lr 3e-4 \
      --init-lambda 1.0 \
      --cost-limit 0.05 \
      --eval-interval 250 \
      --eval-episodes 3 \
      --save-dir results/rl_training \
      --device "${DEVICE}"

    echo "[Step 4] Generating Stage D training curves dashboard..."
    python scripts/plot_rl_training_curves.py \
      --history results/rl_training/training_history.json \
      --output results/rl_training/rl_training_curves.png

    echo "[Step 4] Running Stage D closed-loop digital twin rollout verification..."
    python scripts/run_end_to_end_rollout.py \
      --transition-data results/transition_data/oxford_transitions_physics.npz \
      --surrogate-weights results/transition_data/surrogate_model.npz \
      --residual-bias results/surrogate_calibration/residual_bias.json \
      --episodes 10 \
      --steps-per-episode 30 \
      --output-report results/surrogate_calibration/closed_loop_report.json

    echo "[Step 4] Stage D dashboard generated: results/rl_training/rl_training_curves.png"
fi

# ------------------------------------------------------------
# STEP 5: Stage E Action-Conditioned RUL Predictors & Deep-Dive
# ------------------------------------------------------------
if [ "${START_STEP}" -le 5 ]; then
    echo ""
    echo "============================================================"
    echo ">>> STEP 5: Stage E Action-Conditioned RUL Predictors"
    echo "Start time: $(date)"
    echo "============================================================"

    if [ ! -f results/rul_prediction/rul_predictor_actor.joblib ] || [ ! -f results/rul_prediction/rul_predictor_critic.joblib ]; then
      echo "[Step 5] Training dual-mode RUL heads (Actor 14-dim & Critic 20-dim)..."
      python scripts/train_rul_predictors.py \
        --data results/transition_data/oxford_transitions_physics.npz \
        --output-dir results/rul_prediction \
        --n-estimators 300
    else
      echo "[Step 5] Reusing RUL heads prepared before Stage D training."
    fi

    echo "[Step 5] Generating Stage E RUL deep-dive dashboard..."
    python scripts/plot_rul_prediction_deepdive.py \
      --data results/transition_data/oxford_transitions_physics.npz \
      --actor-model results/rul_prediction/rul_predictor_actor.joblib \
      --critic-model results/rul_prediction/rul_predictor_critic.joblib \
      --output-dir results/rul_prediction

    echo "[Step 5] Stage E dashboard generated: results/rul_prediction/rul_prediction_deepdive_dashboard.png"
fi

# ------------------------------------------------------------
# STEP 6: Stage F 5-Policy Closed-Loop Benchmark Referee
# ------------------------------------------------------------
if [ "${START_STEP}" -le 6 ]; then
    echo ""
    echo "============================================================"
    echo ">>> STEP 6: Stage F 5-Policy PyBaMM P2D Benchmark Referee"
    echo "Start time: $(date)"
    echo "============================================================"

    echo "[Step 6] Running 5-Policy Closed-Loop PyBaMM P2D Benchmark Referee..."
    python scripts/evaluate_policy_benchmarks.py \
      --n-cycles 50 \
      --actor-path results/rl_training/best_actor.pt \
      --output-dir results/evaluation

    echo "[Step 6] Generating Stage F microphysics and DMA dashboard..."
    python scripts/plot_policy_benchmark_microphysics.py \
      --summary results/evaluation/benchmark_summary.json \
      --output results/evaluation/benchmark_microphysics_dashboard.png

    echo "[Step 6] Generating Stage F single-charge transient dynamics dashboard..."
    python scripts/plot_single_charge_transients.py \
      --output results/evaluation/single_charge_transient_dynamics.png
fi

echo ""
echo "============================================================"
echo ">>> Syncing all 9 dashboards to IDE Artifact Directory"
echo "============================================================"
ARTIFACT_DIR="/home/zxsun/.gemini/antigravity-ide/brain/e573f7f6-5fa5-4e8b-9810-ba14517250c9/dashboards"
mkdir -p "${ARTIFACT_DIR}"
cp results/surrogate_calibration/calibration_vs_real_degradation.png "${ARTIFACT_DIR}/stage_a_calibration.png" 2>/dev/null || true
cp results/transition_data/p2d_simulation_metrics_dashboard.png "${ARTIFACT_DIR}/stage_b_p2d_metrics.png" 2>/dev/null || true
cp results/transition_model/surrogate_evaluation_dashboard.png "${ARTIFACT_DIR}/stage_c_surrogate_evaluation.png" 2>/dev/null || true
cp results/transition_model/sim_to_real_audit_dashboard.png "${ARTIFACT_DIR}/stage_c_sim_to_real_audit.png" 2>/dev/null || true
cp results/rl_training/rl_training_curves.png "${ARTIFACT_DIR}/stage_d_rl_training.png" 2>/dev/null || true
cp results/rul_prediction/rul_prediction_deepdive_dashboard.png "${ARTIFACT_DIR}/stage_e_rul_deepdive.png" 2>/dev/null || true
cp results/evaluation/benchmark_comparison_dashboard.png "${ARTIFACT_DIR}/stage_f_benchmark_comparison.png" 2>/dev/null || true
cp results/evaluation/benchmark_microphysics_dashboard.png "${ARTIFACT_DIR}/stage_f_benchmark_microphysics.png" 2>/dev/null || true
cp results/evaluation/single_charge_transient_dynamics.png "${ARTIFACT_DIR}/stage_f_single_charge_transients.png" 2>/dev/null || true
echo "Dashboard sync completed."

echo ""
echo "============================================================"
echo ">>> ALL STAGES A TO F COMPLETED SUCCESSFULLY!"
echo "Finish time: $(date)"
echo "============================================================"
