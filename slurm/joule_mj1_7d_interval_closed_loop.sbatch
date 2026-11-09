#!/usr/bin/env bash
# One independent posterior-draw P2D forward. Submit as an array whose size is
# read from selected_draws.json; all-queryable initial scope is normally 0-319%32.
# Submit with --dependency=afterok:<query/infer job>.
#SBATCH --job-name=joule_7d_posterior_p2d
#SBATCH --partition=CPUcompute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --nodelist=c11
#SBATCH --mem=0
#SBATCH --time=48:00:00
#SBATCH --output=slurm_logs/%x-%A_%a.out
#SBATCH --error=slurm_logs/%x-%A_%a.err

set -euo pipefail

REPO_ROOT="${SLURM_SUBMIT_DIR:?submit from the BetaBattery project root}"
cd "$REPO_ROOT"
mkdir -p slurm_logs

if command -v module >/dev/null 2>&1; then
    module purge 2>/dev/null || true
    module load gnu9/9.3.0
    module load Miniforge/3
fi

: "${INTERVAL_INDEX:?set INTERVAL_INDEX to the collected interval_index.json}"
: "${SELECTED_DRAWS:?set SELECTED_DRAWS to selected_draws.json from the query stage}"
: "${POSTERIOR_CANDIDATE_ROOT:?set POSTERIOR_CANDIDATE_ROOT separate from the training candidate root}"

DATA_ROOT="${BETABATTERY_DATA_DIR:-$REPO_ROOT/data}"
RESULTS_ROOT="${BETABATTERY_RESULTS_DIR:-$REPO_ROOT/results}"
PYTHON_BIN="${BETABATTERY_PYTHON:-/home/zxsun/miniconda3/envs/pp/bin/python}"

if [[ ! -x "$PYTHON_BIN" ]]; then
    echo "Python executable is not available: $PYTHON_BIN" >&2
    exit 2
fi

export BETABATTERY_DATA_DIR="$DATA_ROOT"
export BETABATTERY_RESULTS_DIR="$RESULTS_ROOT"
export PYTHONPATH="$REPO_ROOT/src:$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

TASK_ID="${SLURM_ARRAY_TASK_ID:?submit this worker with a task array}"
CANDIDATE_SPEC="$("$PYTHON_BIN" scripts/joule_mj1_7d_interval_closed_loop.py \
    candidate-spec --selection "$SELECTED_DRAWS" --task-id "$TASK_ID")"

"$PYTHON_BIN" scripts/joule_mj1_7d_interval_campaign.py run-candidate \
    --index "$INTERVAL_INDEX" \
    --candidate-spec "$CANDIDATE_SPEC" \
    --candidate-root "$POSTERIOR_CANDIDATE_ROOT" \
    --data-root "$DATA_ROOT" \
    --results-root "$RESULTS_ROOT"
