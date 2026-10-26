#!/usr/bin/env bash
#SBATCH --job-name=mj1_7d_rpt_diag
#SBATCH --partition=CPUcompute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=0
#SBATCH --time=24:00:00
#SBATCH --no-requeue
#SBATCH --output=slurm_logs/%x-%j.out
#SBATCH --error=slurm_logs/%x-%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
mkdir -p slurm_logs

if [[ $# -lt 2 || $# -gt 3 ]]; then
    echo "usage: sbatch slurm/joule_mj1_7d_rpt_diagnostic.sbatch CONFIG OUTPUT_DIR [native_error_test]" >&2
    exit 2
fi

NATIVE_ARGS=()
OUTPUT_DIR="$2"
if [[ $# -eq 3 ]]; then
    if [[ "$3" != "native_error_test" ]]; then
        echo "third argument must be native_error_test" >&2
        exit 2
    fi
    : "${SLURM_JOB_ID:?native_error_test requires a Slurm job id}"
    OUTPUT_DIR="${OUTPUT_DIR}/${SLURM_JOB_ID}"
    NATIVE_ARGS+=(--native-error-test)
fi

if command -v module >/dev/null 2>&1; then
    module purge 2>/dev/null || true
    module load gnu9/9.3.0
    module load Miniforge/3
    if [[ $# -eq 3 ]]; then
        module load mkl/2020.4
    fi
fi

export PYTHONPATH=src:.
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"

"${BETABATTERY_PYTHON:-/home/zxsun/miniconda3/envs/pp/bin/python}" -u scripts/joule_mj1_7d_rpt_diagnostic.py \
    --config "$1" \
    --output-dir "$OUTPUT_DIR" \
    "${NATIVE_ARGS[@]}"
