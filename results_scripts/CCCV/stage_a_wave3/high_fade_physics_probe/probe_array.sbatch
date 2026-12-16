#!/bin/bash
#SBATCH --job-name=w3_3a_probe
#SBATCH --partition=CPUcompute
#SBATCH --array=0-15
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --time=24:00:00
#SBATCH --output=/home/zxsun/BetaBattery/slurm_logs/wave3_3a_%A_%a.out
#SBATCH --error=/home/zxsun/BetaBattery/slurm_logs/wave3_3a_%A_%a.err

set -euo pipefail
ROOT="/home/zxsun/BetaBattery"
SPEC="$ROOT/results/CCCV/stage_a_wave3/high_fade_physics_probe/probe_tasks.json"
DRIVER="$ROOT/results/CCCV/stage_a_wave3/high_fade_physics_probe/run_probe_task.py"
PY="/home/zxsun/miniconda3/envs/pp/bin/python"

export PYTHONPATH="$ROOT/src:$ROOT"
export BETABATTERY_DATA_DIR="$ROOT/data"
export BETABATTERY_RESULTS_DIR="$ROOT/results"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

exec "$PY" "$DRIVER" "$SPEC"
