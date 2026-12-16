#!/bin/bash
#SBATCH --job-name=pilot-1a-drive
#SBATCH --partition=CPUcompute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --exclude=c8
#SBATCH --time=48:00:00
#SBATCH --no-requeue
#SBATCH --array=0-2%3
#SBATCH --output=/home/zxsun/BetaBattery/results/MSCC/joule_mj1_stage_a_nonlinear_m3/pilot_gate1/pilot_1a_drive_integral/logs/%x-%A_%a.out
#SBATCH --error=/home/zxsun/BetaBattery/results/MSCC/joule_mj1_stage_a_nonlinear_m3/pilot_gate1/pilot_1a_drive_integral/logs/%x-%A_%a.err

set -euo pipefail

PROJECT_ROOT=/home/zxsun/BetaBattery/worktrees/stage_a_nonlinear_m3
RESULTS_ROOT=/home/zxsun/BetaBattery/results
SCRIPT=/home/zxsun/BetaBattery/results/MSCC/joule_mj1_stage_a_nonlinear_m3/pilot_gate1/pilot_1a_drive_integral/pilot_1a_drive_integral.py
PYTHON_BIN=/home/zxsun/miniconda3/envs/pp/bin/python
CASES=(c9_400 c14_300 c13_400)

cd "$PROJECT_ROOT"
export BETABATTERY_PROJECT_ROOT="$PROJECT_ROOT"
export BETABATTERY_RESULTS_DIR="$RESULTS_ROOT"
export BETABATTERY_DATA_DIR=/home/zxsun/BetaBattery/data
export PYTHONPATH="$PROJECT_ROOT/src:$PROJECT_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

if [[ ! -x "$PYTHON_BIN" ]]; then
  echo "pp environment Python is unavailable: $PYTHON_BIN" >&2
  exit 2
fi
if [[ ! -r "$SCRIPT" ]]; then
  echo "diagnostic script is unavailable: $SCRIPT" >&2
  exit 2
fi

echo "host=$(hostname) job=${SLURM_JOB_ID:-none} task=${SLURM_ARRAY_TASK_ID:-none} case=${CASES[$SLURM_ARRAY_TASK_ID]}"
exec "$PYTHON_BIN" -u "$SCRIPT" --case "${CASES[$SLURM_ARRAY_TASK_ID]}"
