#!/bin/bash
#SBATCH --job-name=w3_ext_anc60
#SBATCH --partition=CPUcompute
#SBATCH --exclude=c8,c9
#SBATCH --cpus-per-task=2
#SBATCH --array=0-59%60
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
  results/CCCV/stage_a_wave3/seven_d_pool_extended_dsei/run_anchor_task.py \
  results/CCCV/stage_a_wave3/seven_d_pool_extended_dsei/extended_anchor_tasks.json
