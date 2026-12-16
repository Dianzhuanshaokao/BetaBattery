#!/bin/bash
#SBATCH --job-name=w3_3a_eval
#SBATCH --partition=CPUcompute
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=01:00:00
#SBATCH --output=/home/zxsun/BetaBattery/slurm_logs/wave3_3a_eval_%j.out
#SBATCH --error=/home/zxsun/BetaBattery/slurm_logs/wave3_3a_eval_%j.err

set -euo pipefail
ROOT="/home/zxsun/BetaBattery"
PY="/home/zxsun/miniconda3/envs/pp/bin/python"
EVAL="$ROOT/results/CCCV/stage_a_wave3/high_fade_physics_probe/evaluate_probe.py"
export OMP_NUM_THREADS=1

exec "$PY" "$EVAL" "$1"
