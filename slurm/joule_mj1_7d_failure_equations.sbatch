#!/usr/bin/env bash
#SBATCH --job-name=mj1_7d_eq_audit
#SBATCH --partition=CPUcompute
#SBATCH --nodelist=c10
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=0
#SBATCH --time=01:00:00
#SBATCH --no-requeue
#SBATCH --output=slurm_logs/%x-%j.out
#SBATCH --error=slurm_logs/%x-%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
mkdir -p slurm_logs

if command -v module >/dev/null 2>&1; then
    module purge 2>/dev/null || true
    module load gnu9/9.3.0
    module load Miniforge/3
fi

if [[ $# -lt 2 || $# -gt 3 ]]; then
    echo "usage: sbatch slurm/joule_mj1_7d_failure_equations.sbatch CONFIG OUTPUT_DIR [positive_current_audit|negative_current_trial_audit]" >&2
    exit 2
fi

export PYTHONPATH=src:.
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
audit_args=(--config "$1" --output-dir "$2")
if [[ $# -eq 3 ]]; then
    if [[ "$3" == "positive_current_audit" ]]; then
        audit_args=(--config "$1" --output-dir "$2/${SLURM_JOB_ID}" --positive-current-audit)
    elif [[ "$3" == "negative_current_trial_audit" ]]; then
        audit_args=(--config "$1" --output-dir "$2/${SLURM_JOB_ID}" --negative-current-trial-audit)
    else
        echo "unsupported static audit mode: $3" >&2
        exit 2
    fi
fi
"${BETABATTERY_PYTHON:-/home/zxsun/miniconda3/envs/pp/bin/python}" -u scripts/joule_mj1_7d_failure_equations.py "${audit_args[@]}"
