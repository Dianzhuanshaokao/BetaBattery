#!/bin/bash
#SBATCH --job-name=w5b_r100_cl12
#SBATCH --partition=CPUcompute
#SBATCH --exclude=c8,c9
#SBATCH --cpus-per-task=1
#SBATCH --array=0-11%12
#SBATCH --output=/home/zxsun/BetaBattery/slurm_logs/%x-%A_%a.out
#SBATCH --error=/home/zxsun/BetaBattery/slurm_logs/%x-%A_%a.err

set -euo pipefail
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTHONPATH=src:.
export BETABATTERY_DATA_DIR=/home/zxsun/BetaBattery/data
export BETABATTERY_RESULTS_DIR=/home/zxsun/BetaBattery/results

cd /home/zxsun/BetaBattery
/home/zxsun/miniconda3/envs/pp/bin/python \
  results/CCCV/stage_a_wave5/rpt100_dev6_closed_loop/run_rpt100_loo_closed_loop.py \
  results/CCCV/stage_a_wave5/rpt100_dev6_closed_loop/rpt100_cl12_manifest.json \
  "$SLURM_ARRAY_TASK_ID"
