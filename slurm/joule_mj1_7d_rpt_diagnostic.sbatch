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
    echo "usage: sbatch slurm/joule_mj1_7d_rpt_diagnostic.sbatch CONFIG OUTPUT_DIR [native_error_test|positive_current_probe|rpt_tail_failure_context|rpt_tail_native_error_test|rpt_tail_corrected_trial|rpt_tail_stable_ocp|rpt_tail_jtot_atol_probe]" >&2
    exit 2
fi

MODE_ARGS=()
MODE="${3:-}"
OUTPUT_DIR="$2"
if [[ $# -eq 3 ]]; then
    case "$MODE" in
        native_error_test)
            MODE_ARGS+=(--native-error-test)
            ;;
        positive_current_probe)
            MODE_ARGS+=(--positive-current-probe)
            ;;
        rpt_tail_failure_context)
            MODE_ARGS+=(--rpt-tail-failure-context)
            ;;
        rpt_tail_native_error_test)
            MODE_ARGS+=(--rpt-tail-native-error-test)
            ;;
        rpt_tail_corrected_trial)
            MODE_ARGS+=(--rpt-tail-corrected-trial)
            ;;
        rpt_tail_stable_ocp)
            MODE_ARGS+=(--rpt-tail-stable-ocp)
            ;;
        rpt_tail_jtot_atol_probe)
            MODE_ARGS+=(--rpt-tail-jtot-atol-probe)
            ;;
        *)
            echo "third argument must be native_error_test, positive_current_probe, rpt_tail_failure_context, rpt_tail_native_error_test, rpt_tail_corrected_trial, rpt_tail_stable_ocp, or rpt_tail_jtot_atol_probe" >&2
            exit 2
            ;;
    esac
    : "${SLURM_JOB_ID:?diagnostic mode requires a Slurm job id}"
    OUTPUT_DIR="${OUTPUT_DIR}/${SLURM_JOB_ID}"
fi

if command -v module >/dev/null 2>&1; then
    module purge 2>/dev/null || true
    module load gnu9/9.3.0
    module load Miniforge/3
    if [[ "$MODE" == "native_error_test" || "$MODE" == "rpt_tail_native_error_test" || "$MODE" == "rpt_tail_corrected_trial" ]]; then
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
    "${MODE_ARGS[@]}"
