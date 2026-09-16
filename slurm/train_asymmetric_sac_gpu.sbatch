#!/usr/bin/env bash
#SBATCH --job-name=alpha_asym_sac_gpu
#SBATCH --partition=GPUcompute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=0
#SBATCH --exclude=c2
#SBATCH --time=12:00:00
#SBATCH --output=slurm_logs/%x-%j.out
#SBATCH --error=slurm_logs/%x-%j.err

mkdir -p slurm_logs logs results/rl_training
set -euo pipefail

echo "============================================================"
echo "AlphaLIB Stage D: Asymmetric SAC-Lagrangian GPU Training"
echo "Job ID:         ${SLURM_JOB_ID:-local}"
echo "Node:           ${SLURM_NODELIST:-localhost}"
echo "CPUs allocated: ${SLURM_CPUS_PER_TASK:-8}"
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

# Check GPU availability
python -c "import torch; print(f'CUDA Available: {torch.cuda.is_available()}, Device Count: {torch.cuda.device_count()}, Name: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}')"

# 3. Execute Asymmetric SAC-Lagrangian Training Pipeline
DEVICE="cuda"
if ! python -c "import torch; exit(0 if torch.cuda.is_available() else 1)"; then
    echo "[Warning] CUDA not available on current host, falling back to CPU."
    DEVICE="cpu"
fi

RUL_PREDICTOR="results/rul_prediction/rul_predictor_critic.joblib"
if [ ! -f "${RUL_PREDICTOR}" ]; then
    echo "[Error] Missing ${RUL_PREDICTOR}; train Stage E RUL predictors before Stage D RL."
    exit 1
fi

python src/rl/train_agent.py \
    --env-config configs/rl_lifecycle_config.json \
    --offline-transitions results/transition_data/oxford_transitions_physics.npz \
    --surrogate-weights results/transition_model/oxford_ensemble_surrogate.npz \
    --residual-bias results/surrogate_calibration/residual_bias.json \
    --rul-predictor "${RUL_PREDICTOR}" \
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

# 4. Generate Publication-Grade Training Dashboard
echo ""
echo "============================================================"
echo ">>> Generating Publication-Grade Training Curves..."
echo "============================================================"

python scripts/plot_rl_training_curves.py \
    --history results/rl_training/training_history.json \
    --output results/rl_training/rl_training_curves.png

echo ""
echo "============================================================"
echo "AlphaLIB Stage D GPU Training Finished Successfully!"
echo "Finish time:    $(date)"
echo "============================================================"
