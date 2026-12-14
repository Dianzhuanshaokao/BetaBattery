#!/usr/bin/env bash
#SBATCH --job-name=issue33-r5-hd
#SBATCH --partition=CPUcompute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=01:00:00
#SBATCH --no-requeue
#SBATCH --output=/home/zxsun/BetaBattery/slurm_logs/issue33-r5-hd-%j.out
#SBATCH --error=/home/zxsun/BetaBattery/slurm_logs/issue33-r5-hd-%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?submit this job from the BetaBattery worktree}"

export BETABATTERY_DATA_DIR=/home/zxsun/BetaBattery/data
export BETABATTERY_RESULTS_DIR=/home/zxsun/BetaBattery/results
export PYTHONPATH=src:.
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

/home/zxsun/miniconda3/envs/pp/bin/python scripts/joule_mj1_round5_hd_contrast.py
