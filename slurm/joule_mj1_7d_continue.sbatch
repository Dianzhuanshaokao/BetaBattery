#!/usr/bin/env bash
#SBATCH --job-name=mj1_7d_continue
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

if [[ $# -lt 4 ]]; then
    echo "usage: sbatch slurm/joule_mj1_7d_continue.sbatch FROM_RUN CYCLE CONFIG OUTPUT_DIR [--compact-checkpoint] [--project-near-zero-plating --maximum-undershoot-mol-m3 X --maximum-transferred-lithium-mol Y]" >&2
    exit 2
fi

command=(
    "${BETABATTERY_PYTHON:-/home/zxsun/miniconda3/envs/pp/bin/python}" -u
    scripts/joule_mj1_7d_continue.py
    --from-run "$1"
    --cycle "$2"
    --config "$3"
    --output-dir "$4"
)
if [[ $# -gt 4 ]]; then
    command+=("${@:5}")
fi
"${command[@]}"
