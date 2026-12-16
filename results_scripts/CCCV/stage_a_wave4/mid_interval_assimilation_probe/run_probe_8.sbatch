#!/bin/bash
#SBATCH --job-name=w4_4b_k20_probe
#SBATCH --partition=CPUcompute
#SBATCH --exclude=c8,c9
#SBATCH --cpus-per-task=1
#SBATCH --array=0-7%8
#SBATCH --output=/home/zxsun/BetaBattery/slurm_logs/%x-%A_%a.out
#SBATCH --error=/home/zxsun/BetaBattery/slurm_logs/%x-%A_%a.err

set -euo pipefail
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTHONPATH=src:.
export BETABATTERY_DATA_DIR=/home/zxsun/BetaBattery/data
export BETABATTERY_RESULTS_DIR=/home/zxsun/BetaBattery/results

PROBE_DIR="/home/zxsun/BetaBattery/results/CCCV/stage_a_wave4/mid_interval_assimilation_probe"
MANIFEST="${PROBE_DIR}/probe_manifest.json"
SCRIPT="${PROBE_DIR}/run_mid_interval_probe.py"

cd /home/zxsun/BetaBattery
/home/zxsun/miniconda3/envs/pp/bin/python "$SCRIPT" \
  --manifest "$MANIFEST" \
  --task-index "$SLURM_ARRAY_TASK_ID"
