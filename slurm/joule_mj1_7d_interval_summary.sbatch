#!/usr/bin/env bash
# Summarize the explicit posterior-draw P2D selection over the full 324-key
# source index. Submit with --dependency=afterany:<posterior P2D array job>.
#SBATCH --job-name=joule_7d_interval_summary
#SBATCH --partition=CPUcompute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=0
#SBATCH --time=04:00:00
#SBATCH --output=slurm_logs/%x-%j.out
#SBATCH --error=slurm_logs/%x-%j.err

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
: "${INTERVAL_RUN_ROOT:?set INTERVAL_RUN_ROOT to the posterior validation results directory}"
: "${POSTERIOR_CANDIDATE_ROOT:?set POSTERIOR_CANDIDATE_ROOT used by the P2D array}"
: "${INTERVAL_SUMMARY:?set INTERVAL_SUMMARY to a new summary.json path}"

DATA_ROOT="${BETABATTERY_DATA_DIR:-$REPO_ROOT/data}"
PYTHON_BIN="${BETABATTERY_PYTHON:-/home/zxsun/miniconda3/envs/pp/bin/python}"
SELECTED_DRAWS="${SELECTED_DRAWS:-$INTERVAL_RUN_ROOT/selection/selected_draws.json}"

if [[ ! -x "$PYTHON_BIN" ]]; then
    echo "Python executable is not available: $PYTHON_BIN" >&2
    exit 2
fi

export BETABATTERY_DATA_DIR="$DATA_ROOT"
export PYTHONPATH="$REPO_ROOT/src:$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"

validate_args=(
    --index "$INTERVAL_INDEX"
    --forward-root "$POSTERIOR_CANDIDATE_ROOT"
    --observation-root "$DATA_ROOT/LG_MJ1/observations"
    --output "$INTERVAL_SUMMARY"
)
if [[ -s "$SELECTED_DRAWS" ]]; then
    validate_args+=(--selection "$SELECTED_DRAWS")
else
    echo "Selected-draw overlay is missing; all source expected keys will remain missing/excluded." >&2
fi
"$PYTHON_BIN" scripts/joule_mj1_7d_interval_validate.py "${validate_args[@]}"
