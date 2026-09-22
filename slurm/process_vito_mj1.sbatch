#!/usr/bin/env bash
#SBATCH --job-name=vito_mj1_clean
#SBATCH --partition=CPUcompute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=0
#SBATCH --array=0-9%3
#SBATCH --exclude=c[8,10-11]
#SBATCH --output=slurm_logs/%x-%A_%a.out
#SBATCH --error=slurm_logs/%x-%A_%a.err

set -euo pipefail
mkdir -p slurm_logs
cd /home/zxsun/BetaBattery

if command -v module &>/dev/null; then
    module purge 2>/dev/null || true
    module load gnu9/9.3.0
    module load Miniforge/3
fi

source /home/zxsun/miniconda3/etc/profile.d/conda.sh
conda deactivate 2>/dev/null || true
conda activate /home/zxsun/miniconda3/envs/pp
hash -r
export PYTHONPATH=src:.

CELL_IDS=(78 79 82 83 85 86 87 88 89 91)
CELL_ID="${CELL_IDS[${SLURM_ARRAY_TASK_ID}]}"

python data/VITO_MJ1/process_vito_4tu.py \
    --data-root data/VITO_MJ1 \
    --cell-id "${CELL_ID}"

python scripts/data_processing/export_vito_observations.py \
    --data-root data/VITO_MJ1 \
    --cell-id "${CELL_ID}"
