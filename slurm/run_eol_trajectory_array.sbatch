#!/usr/bin/env bash
#SBATCH --job-name=gate2b_eol
#SBATCH --partition=CPUcompute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --exclude=c[8,10-11]
#SBATCH --requeue
#SBATCH --output=slurm_logs/gate2b_eol_6000/%x-%A_%a.out
#SBATCH --error=slurm_logs/gate2b_eol_6000/%x-%A_%a.err

set -euo pipefail

if command -v module &>/dev/null; then
    module purge 2>/dev/null || true
    module load gnu9
    module load Miniforge/3
fi

cd /home/zxsun/BetaBattery
source /home/zxsun/miniconda3/etc/profile.d/conda.sh
conda activate pp
export PYTHONPATH="src:."
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

arguments=(
    --config "${CONFIG_PATH}"
    --inventory "${INVENTORY_PATH}"
    --replacements "${REPLACEMENTS_PATH}"
    --storage-root "${STORAGE_ROOT}"
)
if [[ -n "${MAX_CYCLES_OVERRIDE:-}" ]]; then
    arguments+=(--max-cycles-override "${MAX_CYCLES_OVERRIDE}")
fi

/home/zxsun/miniconda3/envs/pp/bin/python scripts/run_eol_trajectory_task.py "${arguments[@]}"
