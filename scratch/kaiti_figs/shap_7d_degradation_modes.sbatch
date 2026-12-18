#!/bin/bash
#SBATCH --job-name=shap_7d_degradation_modes
#SBATCH --partition=CPUcompute
#SBATCH --nodelist=c10
#SBATCH --cpus-per-task=1
#SBATCH --time=24:00:00
#SBATCH --output=slurm_logs/%x-%j.out
#SBATCH --error=slurm_logs/%x-%j.err

set -euo pipefail
cd /home/zxsun/BetaBattery
mkdir -p slurm_logs results/parameter-shap
scratch/kaiti_figs/.venv_shap/bin/python -u scratch/kaiti_figs/shap_7d_degradation_modes.py
