#!/bin/bash
#SBATCH --job-name=cccv-stage-a
#SBATCH --partition=CPUcompute
#SBATCH --cpus-per-task=1
#SBATCH --time=48:00:00
#SBATCH --array=0-12
#SBATCH --output=slurm_logs/%x-%A_%a.out
#SBATCH --error=slurm_logs/%x-%A_%a.err

set -euo pipefail

REPO_ROOT="${BETABATTERY_PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-}}"
if [[ -z "$REPO_ROOT" || ! -f "$REPO_ROOT/scripts/joule_mj1_cccv_stage_a_screen.py" ]]; then
  echo "BETABATTERY_PROJECT_ROOT or SLURM_SUBMIT_DIR must identify the source worktree" >&2
  exit 2
fi
cd "$REPO_ROOT"

if [[ -z "${BETABATTERY_RESULTS_DIR:-}" || ! -d "$BETABATTERY_RESULTS_DIR" ]]; then
  echo "BETABATTERY_RESULTS_DIR must point to the main worktree results directory" >&2
  exit 2
fi
if [[ -z "${BETABATTERY_DATA_DIR:-}" || ! -d "$BETABATTERY_DATA_DIR" ]]; then
  echo "BETABATTERY_DATA_DIR must point to the main worktree data directory" >&2
  exit 2
fi
if [[ -z "${STAGE_A_SCREEN_MANIFEST:-}" ]]; then
  echo "STAGE_A_SCREEN_MANIFEST must identify the prepared 14-row manifest" >&2
  exit 2
fi

if command -v module >/dev/null 2>&1; then
  module load Miniforge/3
fi
if [[ -n "${BETABATTERY_PYTHON:-}" ]]; then
  PYTHON_BIN="$BETABATTERY_PYTHON"
else
  PYTHON_BIN="${PYTHON:-python}"
fi

export PYTHONPATH="$REPO_ROOT/src:$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"
"$PYTHON_BIN" scripts/joule_mj1_cccv_stage_a_screen.py run-one \
  --manifest "$STAGE_A_SCREEN_MANIFEST" \
  --index "$SLURM_ARRAY_TASK_ID"
