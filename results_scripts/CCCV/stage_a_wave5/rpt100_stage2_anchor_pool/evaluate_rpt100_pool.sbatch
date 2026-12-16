#!/bin/bash
#SBATCH --job-name=w5b_eval_r100
#SBATCH --partition=CPUcompute
#SBATCH --exclude=c8,c9
#SBATCH --cpus-per-task=1
#SBATCH --output=/home/zxsun/BetaBattery/slurm_logs/%x-%j.out
#SBATCH --error=/home/zxsun/BetaBattery/slurm_logs/%x-%j.err

set -euo pipefail
export OMP_NUM_THREADS=1
export PYTHONPATH=src:.
cd /home/zxsun/BetaBattery
/home/zxsun/miniconda3/envs/pp/bin/python results/CCCV/stage_a_wave5/rpt100_stage2_anchor_pool/evaluate_rpt100_pool.py
