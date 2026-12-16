#!/bin/bash
#SBATCH --job-name=kaiti_11d_sens
#SBATCH --partition=CPUcompute
#SBATCH --nodelist=c11
#SBATCH --array=0-10
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=/home/zxsun/BetaBattery/results/kaiti_sensitivity/11d/logs/%A_%a.out
#SBATCH --error=/home/zxsun/BetaBattery/results/kaiti_sensitivity/11d/logs/%A_%a.err
set -euo pipefail
cd /home/zxsun/BetaBattery
source /home/zxsun/miniconda3/etc/profile.d/conda.sh
conda activate pp
export PYTHONPATH=src:.
python results/kaiti_sensitivity/11d/run_sensitivity_11d.py --param "${SLURM_ARRAY_TASK_ID}"
