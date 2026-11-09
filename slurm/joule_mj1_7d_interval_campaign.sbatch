#!/usr/bin/env bash
#SBATCH --job-name=joule_7d_interval
#SBATCH --partition=CPUcompute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --nodelist=c11
#SBATCH --time=48:00:00
#SBATCH --output=slurm_logs/%x-%A_%a.out
#SBATCH --error=slurm_logs/%x-%A_%a.err

set -euo pipefail

REPO_ROOT="${BETABATTERY_PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-}}"
if [[ -z "$REPO_ROOT" || ! -f "$REPO_ROOT/scripts/joule_mj1_7d_interval_campaign.py" ]]; then
    echo "Submit from the project root or set BETABATTERY_PROJECT_ROOT; unable to locate campaign code." >&2
    exit 2
fi
cd "$REPO_ROOT"
mkdir -p slurm_logs

if command -v module >/dev/null 2>&1; then
    module purge 2>/dev/null || true
    module load gnu9/9.3.0
    module load Miniforge/3
fi

: "${INTERVAL_INDEX:?set INTERVAL_INDEX to interval_index.json}"
: "${PLAN_MANIFEST:?set PLAN_MANIFEST to candidate_plan.json}"
: "${CANDIDATE_ROOT:?set CANDIDATE_ROOT to the planned candidate directory}"
DATA_ROOT="${BETABATTERY_DATA_DIR:-$REPO_ROOT/data}"
RESULTS_ROOT="${BETABATTERY_RESULTS_DIR:-$REPO_ROOT/results}"
PYTHON="${BETABATTERY_PYTHON:-/home/zxsun/miniconda3/envs/pp/bin/python}"

if [[ ! -x "$PYTHON" ]]; then
    echo "Python executable is not available: $PYTHON" >&2
    exit 2
fi

export BETABATTERY_DATA_DIR="$DATA_ROOT"
export BETABATTERY_RESULTS_DIR="$RESULTS_ROOT"
export BETABATTERY_PROJECT_ROOT="$REPO_ROOT"
export PYTHONPATH="$REPO_ROOT/src:$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

if [[ -n "${TASK_ID:-}" ]]; then
    "$PYTHON" scripts/joule_mj1_7d_interval_campaign.py run-task \
        --index "$INTERVAL_INDEX" \
        --plan "$PLAN_MANIFEST" \
        --task-id "$TASK_ID" \
        --candidate-root "$CANDIDATE_ROOT" \
        --data-root "$DATA_ROOT" \
        --results-root "$RESULTS_ROOT"
else
    TASK_OFFSET="${TASK_OFFSET:-0}"
    "$PYTHON" scripts/joule_mj1_7d_interval_campaign.py run-task \
        --index "$INTERVAL_INDEX" \
        --plan "$PLAN_MANIFEST" \
        --task-offset "$TASK_OFFSET" \
        --candidate-root "$CANDIDATE_ROOT" \
        --data-root "$DATA_ROOT" \
        --results-root "$RESULTS_ROOT"
fi
