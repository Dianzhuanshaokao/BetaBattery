#!/bin/bash
#SBATCH --job-name=w3_7dd_val18_ev
#SBATCH --partition=CPUcompute
#SBATCH --cpus-per-task=1
#SBATCH --output=/home/zxsun/BetaBattery/slurm_logs/%x-%j.out
#SBATCH --error=/home/zxsun/BetaBattery/slurm_logs/%x-%j.err

set -euo pipefail
export OMP_NUM_THREADS=1
export PYTHONPATH=src:.
export BETABATTERY_DATA_DIR=/home/zxsun/BetaBattery/data
export BETABATTERY_RESULTS_DIR=/home/zxsun/BetaBattery/results

cd /home/zxsun/BetaBattery
/home/zxsun/miniconda3/envs/pp/bin/python results/CCCV/stage_a_wave3/val18_7dd_blind/evaluate_val18_7dd.py
