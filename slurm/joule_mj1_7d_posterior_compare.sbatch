#!/usr/bin/env bash
#SBATCH --job-name=mj1_7d_postcmp
#SBATCH --partition=CPUcompute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=00:30:00
#SBATCH --no-requeue
#SBATCH --output=slurm_logs/%x-%j.out
#SBATCH --error=slurm_logs/%x-%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?submit from the BetaBattery project root}"
mkdir -p slurm_logs
if command -v module >/dev/null 2>&1; then
    module load gnu9
    module load Miniforge/3
fi
export PYTHONPATH=src:.
python_bin="${BETABATTERY_PYTHON:-/home/zxsun/miniconda3/envs/pp/bin/python}"
root="${POSTERIOR_ROOT:?set POSTERIOR_ROOT to the identification result directory}"
"${python_bin}" -u scripts/joule_mj1_7d_posterior_compare.py \
    --forward-root "${root}" \
    --selection "${root}/selection.json" \
    --output-dir "${root}/residual"
