#!/bin/bash
#SBATCH --job-name=w4_4b_eval
#SBATCH --partition=CPUcompute
#SBATCH --exclude=c8,c9
#SBATCH --cpus-per-task=1
#SBATCH --output=/home/zxsun/BetaBattery/slurm_logs/%x-%j.out
#SBATCH --error=/home/zxsun/BetaBattery/slurm_logs/%x-%j.err

set -euo pipefail
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTHONPATH=src:.
export BETABATTERY_DATA_DIR=/home/zxsun/BetaBattery/data
export BETABATTERY_RESULTS_DIR=/home/zxsun/BetaBattery/results

cd /home/zxsun/BetaBattery
/home/zxsun/miniconda3/envs/pp/bin/python /home/zxsun/BetaBattery/results/CCCV/stage_a_wave4/mid_interval_assimilation_probe/evaluate_mid_interval_probe.py --job-id 59947
