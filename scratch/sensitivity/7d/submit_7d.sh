#!/bin/bash
#SBATCH --job-name=kaiti_7d_sens
#SBATCH --partition=CPUcompute
#SBATCH --nodelist=c10
#SBATCH --array=0-34
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --time=12:00:00
#SBATCH --output=/home/zxsun/BetaBattery/results/sensitivity/7d/logs/%A_%a.out
#SBATCH --error=/home/zxsun/BetaBattery/results/sensitivity/7d/logs/%A_%a.err
set -euo pipefail
cd /home/zxsun/BetaBattery
source /home/zxsun/miniconda3/etc/profile.d/conda.sh
conda activate pp
export PYTHONPATH=src:.
python scripts/joule_mj1_7d_interval_campaign.py run-candidate \
  --index results/7d-interval-campaign/interval_index.json \
  --candidate-spec "results/sensitivity/7d/specs/spec_$(printf '%02d' "${SLURM_ARRAY_TASK_ID}").json" \
  --candidate-root results/sensitivity/7d/candidates
