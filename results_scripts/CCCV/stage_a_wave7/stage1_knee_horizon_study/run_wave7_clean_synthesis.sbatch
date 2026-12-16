#!/bin/bash
#SBATCH --job-name=wave7_7a_syn
#SBATCH --partition=CPUcompute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=00:30:00
#SBATCH --output=/home/zxsun/BetaBattery/slurm_logs/%x-%j.out
#SBATCH --error=/home/zxsun/BetaBattery/slurm_logs/%x-%j.err

set -euo pipefail
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTHONPATH=/home/zxsun/BetaBattery/src:/home/zxsun/BetaBattery

mkdir -p /home/zxsun/BetaBattery/slurm_logs
cd /home/zxsun/BetaBattery
conda run --no-capture-output -n pp python /home/zxsun/BetaBattery/results/CCCV/stage_a_wave7/stage1_knee_horizon_study/run_wave7_clean_synthesis.py
