#!/usr/bin/env bash
set -euo pipefail
repo_root="$1"
run_root="$2"
python="$3"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export BETABATTERY_DATA_DIR="$repo_root/data"
export BETABATTERY_RESULTS_DIR="$repo_root/results"
export PYTHONPATH=src:.
case "$SLURM_ARRAY_TASK_ID" in
  0) alpha=0.0; arm=alpha0_baseline ;;
  1) alpha=0.10; arm=coupled_a0p10_tf4_ts20 ;;
  *) exit 2 ;;
esac
exec "$python" scripts/joule_mj1_cccv_coupled_chain.py eng-gate-c14 \
    --cell-id 14 --end-cycle 300 --alpha "$alpha" --tau-f-h 4.0 --tau-s-h 20.0 \
    --output-dir "$run_root/$arm"
