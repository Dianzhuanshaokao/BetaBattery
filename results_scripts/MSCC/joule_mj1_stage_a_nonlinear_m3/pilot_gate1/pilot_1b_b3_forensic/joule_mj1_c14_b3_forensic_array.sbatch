#!/usr/bin/env bash
#SBATCH --job-name=c14_b3_forensic
#SBATCH --partition=CPUcompute
#SBATCH --exclude=c8
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --time=48:00:00
#SBATCH --no-requeue
#SBATCH --array=0-2%3
#SBATCH --output=/home/zxsun/BetaBattery/results/MSCC/joule_mj1_stage_a_nonlinear_m3/pilot_gate1/pilot_1b_b3_forensic/slurm_logs/%x-%A_%a.out
#SBATCH --error=/home/zxsun/BetaBattery/results/MSCC/joule_mj1_stage_a_nonlinear_m3/pilot_gate1/pilot_1b_b3_forensic/slurm_logs/%x-%A_%a.err

set -euo pipefail

WORKTREE=/home/zxsun/BetaBattery/worktrees/stage_a_nonlinear_m3
RESULTS=/home/zxsun/BetaBattery/results
FORENSIC_DIR="$RESULTS/MSCC/joule_mj1_stage_a_nonlinear_m3/pilot_gate1/pilot_1b_b3_forensic"
PYTHON_BIN="${BETABATTERY_PYTHON:-/home/zxsun/miniconda3/envs/pp/bin/python}"

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export BETABATTERY_RESULTS_DIR="$RESULTS"
export PYTHONPATH="$WORKTREE/src:$WORKTREE"

cd "$WORKTREE"
"$PYTHON_BIN" -u "$FORENSIC_DIR/joule_mj1_c14_b3_forensic.py" --array
