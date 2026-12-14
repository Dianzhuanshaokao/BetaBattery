#!/usr/bin/env bash
set -euo pipefail

if [[ "${SLURM_CPUS_PER_TASK:-}" != "1" ]]; then
  echo "expected SLURM_CPUS_PER_TASK=1, got ${SLURM_CPUS_PER_TASK:-unset}" >&2
  exit 2
fi

: "${BETABATTERY_WORKTREE:?set BETABATTERY_WORKTREE to the reviewed worktree}"
: "${BETABATTERY_DATA_DIR:?set BETABATTERY_DATA_DIR}"
: "${BETABATTERY_RESULTS_DIR:?set BETABATTERY_RESULTS_DIR}"
: "${BETABATTERY_CONTROL_OUTPUT:?set BETABATTERY_CONTROL_OUTPUT}"
: "${BETABATTERY_PYTHON:?set BETABATTERY_PYTHON to the pp interpreter}"

if [[ "$#" -ne 1 || ( "$1" != "contrast1" && "$1" != "contrast2" ) ]]; then
  echo "usage: $0 contrast1|contrast2" >&2
  exit 2
fi

case "$1" in
  contrast1)
    preflight_flag=--preflight-contrast1
    run_flag=--run-contrast1
    ;;
  contrast2)
    preflight_flag=--preflight-contrast2
    run_flag=--run-contrast2
    ;;
esac

cd "$BETABATTERY_WORKTREE"
export PYTHONPATH=src:.
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

"$BETABATTERY_PYTHON" scripts/joule_mj1_round5_controls.py \
  "$preflight_flag" \
  --data-root "$BETABATTERY_DATA_DIR" \
  --results-root "$BETABATTERY_RESULTS_DIR" \
  --output-dir "$BETABATTERY_CONTROL_OUTPUT"

exec "$BETABATTERY_PYTHON" scripts/joule_mj1_round5_controls.py \
  "$run_flag" \
  --data-root "$BETABATTERY_DATA_DIR" \
  --results-root "$BETABATTERY_RESULTS_DIR" \
  --output-dir "$BETABATTERY_CONTROL_OUTPUT"
