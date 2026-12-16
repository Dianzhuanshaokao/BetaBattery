#!/bin/bash
#SBATCH --job-name=wave7_7b_r3
#SBATCH --partition=CPUcompute
#SBATCH --array=0-6
#SBATCH --cpus-per-task=1
#SBATCH --time=48:00:00
#SBATCH --output=/home/zxsun/BetaBattery/slurm_logs/%x-%A_%a.out
#SBATCH --error=/home/zxsun/BetaBattery/slurm_logs/%x-%A_%a.err
set -euo pipefail
cd /home/zxsun/BetaBattery
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH=src:.
conda run --no-capture-output -n pp python results/CCCV/stage_a_wave7/mid_interval_horizon_probe/run_probe.py --manifest results/CCCV/stage_a_wave7/mid_interval_horizon_probe/probe_manifest_correction7.json --task-index "${SLURM_ARRAY_TASK_ID}"
