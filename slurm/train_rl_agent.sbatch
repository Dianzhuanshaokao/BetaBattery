#!/bin/bash
#SBATCH --job-name=alpha-rl-train
#SBATCH --partition=CPUcompute
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=48
#SBATCH --time=02:00:00
#SBATCH --output=/home/zxsun/BetaBattery/logs/%x-%j.out
#SBATCH --error=/home/zxsun/BetaBattery/logs/%x-%j.err

set -eo pipefail

echo "============================================================"
echo "AlphaLIB Stage D: Asymmetric SAC-Lagrangian RL Training"
echo "Job ID:        ${SLURM_JOB_ID}"
echo "Node:          ${SLURM_NODELIST}"
echo "CPUs allocated: ${SLURM_CPUS_PER_TASK}"
echo "Start time:    $(date)"
echo "============================================================"

# 1. Environment configuration
module load gnu9

source /home/zxsun/miniconda3/etc/profile.d/conda.sh
conda activate pp

cd /home/zxsun/BetaBattery
export PYTHONPATH=.:src

export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8
export OPENBLAS_NUM_THREADS=8
export MPLCONFIGDIR=/home/zxsun/.cache/codex-tmp/matplotlib-slurm-${SLURM_JOB_ID}

mkdir -p logs results/rl_training "${MPLCONFIGDIR}"

# 2. Run RL Training Pipeline
echo ""
echo "============================================================"
echo ">>> Starting Policy Optimization (5000 Steps)..."
echo "Start time: $(date)"
echo "============================================================"

python src/rl/train_agent.py \
  --env-config configs/rl_lifecycle_config.json \
  --offline-transitions results/transition_data/oxford_transitions.npz \
  --surrogate-weights results/transition_data/surrogate_model.npz \
  --residual-bias results/surrogate_calibration/residual_bias.json \
  --total-steps 5000 \
  --warmup-steps 200 \
  --batch-size 64 \
  --lr 3e-4 \
  --init-lambda 1.0 \
  --cost-limit 0.05 \
  --eval-interval 250 \
  --eval-episodes 3 \
  --save-dir results/rl_training

# 3. Generate Training Convergence Curves
echo ""
echo "============================================================"
echo ">>> Generating RL Training Curves & Diagnostic Plots..."
echo "Start time: $(date)"
echo "============================================================"

python scripts/plot_rl_training_curves.py \
  --history results/rl_training/training_history.json \
  --output results/rl_training/rl_training_curves.png

echo ""
echo "============================================================"
echo "AlphaLIB Stage D RL Training FINISHED SUCCESSFULLY!"
echo "Finish time:   $(date)"
echo "============================================================"
