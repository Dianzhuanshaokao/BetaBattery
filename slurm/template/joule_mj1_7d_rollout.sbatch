#!/usr/bin/env bash
#SBATCH --job-name=mj1_7d_rollout
#SBATCH --partition=CPUcompute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=0
#SBATCH --time=24:00:00
#SBATCH --output=slurm_logs/%x-%j.out
#SBATCH --error=slurm_logs/%x-%j.err

set -euo pipefail
mkdir -p slurm_logs

if command -v module >/dev/null 2>&1; then
    module purge 2>/dev/null || true
    module load gnu9/9.3.0
    module load Miniforge/3
fi

cd /home/zxsun/BetaBattery
export PYTHONPATH=src:.
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"

if [[ $# -ne 5 ]]; then
    echo "usage: sbatch slurm/template/joule_mj1_7d_rollout.sbatch FROM_RUN START_CYCLE STOP_CYCLE CONFIG OUTPUT_DIR" >&2
    exit 2
fi

"${BETABATTERY_PYTHON:-/home/zxsun/miniconda3/envs/pp/bin/python}" -u scripts/template/joule_mj1_7d_rollout.py \
    --from-run "$1" \
    --start-cycle "$2" \
    --stop-cycle "$3" \
    --config "$4" \
    --output-dir "$5"
