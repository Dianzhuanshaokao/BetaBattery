#!/usr/bin/env bash
set -euo pipefail
: "${BETABATTERY_WORKTREE:?submit wrapper must set BETABATTERY_WORKTREE}"
: "${BETABATTERY_RESULTS_DIR:?submit wrapper must set BETABATTERY_RESULTS_DIR}"
: "${BETABATTERY_DATA_DIR:?submit wrapper must set BETABATTERY_DATA_DIR}"
: "${BETABATTERY_BOUNDARY_OUTPUT:?submit wrapper must set BETABATTERY_BOUNDARY_OUTPUT}"
: "${BETABATTERY_PYTHON:?submit wrapper must set BETABATTERY_PYTHON}"
if [[ "${SLURM_CPUS_PER_TASK:-1}" != "1" ]]; then
  echo "expected one Slurm CPU, got ${SLURM_CPUS_PER_TASK:-unset}" >&2
  exit 2
fi
cd "$BETABATTERY_WORKTREE"
export PYTHONPATH=src:.
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
exec "$BETABATTERY_PYTHON" scripts/joule_mj1_rpt_boundary_study.py \
  --run-no-rpt-control --output-dir "$BETABATTERY_BOUNDARY_OUTPUT"
