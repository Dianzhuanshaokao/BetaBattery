#!/usr/bin/env bash
#SBATCH --job-name=joule_endpoint_long
#SBATCH --partition=CPUcompute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=0
#SBATCH --time=24:00:00
#SBATCH --no-requeue
#SBATCH --output=slurm_logs/%x-%j.out
#SBATCH --error=slurm_logs/%x-%j.err

# Prepared for the endpoint multi-cycle run; not submitted by the developer.
set -euo pipefail

code_root="${SLURM_SUBMIT_DIR:?submit from the endpoint long-run code worktree}"
source_root="${BETABATTERY_SOURCE_ROOT:-/home/zxsun/BetaBattery}"
cd "${code_root}"
mkdir -p slurm_logs

if command -v module &>/dev/null; then
    module purge 2>/dev/null || true
    module load gnu9/9.3.0
    module load Miniforge/3
fi

export PYTHONPATH="${code_root}/src:${code_root}"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
python_bin="${BETABATTERY_PYTHON:-${HOME}/miniconda3/envs/pp/bin/python}"
output_dir="${source_root}/results/MSCC/${SLURM_JOB_ID:?Slurm job id is required}"

"${python_bin}" -u scripts/joule_mj1_endpoint_long_run.py \
    --config "${code_root}/configs/joule_mj1_endpoint_long_run.json" \
    --data-root "${source_root}/data" \
    --results-root "${source_root}/results" \
    --output-dir "${output_dir}"
