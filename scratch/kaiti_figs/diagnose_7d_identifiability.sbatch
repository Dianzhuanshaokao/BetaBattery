#!/bin/bash
#SBATCH --job-name=diagnose_7d_identifiability
#SBATCH --partition=CPUcompute
#SBATCH --nodelist=c10
#SBATCH --cpus-per-task=1
#SBATCH --time=24:00:00
#SBATCH --output=slurm_logs/%x-%j.out
#SBATCH --error=slurm_logs/%x-%j.err

set -euo pipefail
cd /home/zxsun/BetaBattery
mkdir -p slurm_logs

# The project pp environment is shared from home; no model/P2D run is started.
PYTHONPATH=src:. /home/zxsun/miniconda3/envs/pp/bin/python \
  scratch/kaiti_figs/diagnose_7d_identifiability.py
