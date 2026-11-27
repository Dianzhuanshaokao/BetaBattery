#!/bin/bash
#SBATCH --job-name=mscc-eqdiag
#SBATCH --partition=CPUcompute
#SBATCH --cpus-per-task=1
#SBATCH --time=48:00:00
#SBATCH --array=0-23
#SBATCH --output=/home/zxsun/BetaBattery/slurm_logs/%x-%A_%a.out
#SBATCH --error=/home/zxsun/BetaBattery/slurm_logs/%x-%A_%a.err

set -euo pipefail

REPO_ROOT="${BETABATTERY_PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-}}"
if [[ -z "$REPO_ROOT" || ! -f "$REPO_ROOT/scripts/joule_mj1_mscc_equation_diagnostic.py" ]]; then
  echo "BETABATTERY_PROJECT_ROOT or SLURM_SUBMIT_DIR must identify the source worktree" >&2
  exit 2
fi
cd "$REPO_ROOT"

if [[ -z "${BETABATTERY_RESULTS_DIR:-}" ]]; then
  echo "BETABATTERY_RESULTS_DIR must point to the main worktree results directory" >&2
  exit 2
fi
if [[ -z "${BETABATTERY_DATA_DIR:-}" ]]; then
  echo "BETABATTERY_DATA_DIR must point to the main worktree data directory" >&2
  exit 2
fi
if [[ -z "${DIAGNOSTIC_TRACK:-}" || -z "${DIAGNOSTIC_MANIFEST:-}" ]]; then
  echo "DIAGNOSTIC_TRACK and DIAGNOSTIC_MANIFEST are required" >&2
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
PHASE="${DIAGNOSTIC_PHASE:-run}"
case "$PHASE" in
  preflight|run) ;;
  *) echo "DIAGNOSTIC_PHASE must be 'preflight' or 'run'" >&2; exit 2 ;;
esac

"$PYTHON_BIN" scripts/joule_mj1_mscc_equation_diagnostic.py run-one \
  --track "$DIAGNOSTIC_TRACK" \
  --manifest "$DIAGNOSTIC_MANIFEST" \
  --index "$SLURM_ARRAY_TASK_ID"
