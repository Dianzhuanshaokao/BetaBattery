#!/usr/bin/env bash
set -euo pipefail
: "${BETABATTERY_RESULTS_DIR:?set BETABATTERY_RESULTS_DIR to the main BetaBattery results directory}"
: "${BETABATTERY_DATA_DIR:?set BETABATTERY_DATA_DIR to the Joule data directory}"
WORKTREE=/home/zxsun/.t3/worktrees/BetaBattery/t3-aef4310f-f79ee2ff344df2ef
BASE_OUTPUT="$BETABATTERY_RESULTS_DIR/CCCV/issue33_digital_twin/round4/physical_accuracy"
CONTROL_OUTPUT="$BASE_OUTPUT/no_rpt_control"
LOG_DIR="$(realpath "${BETABATTERY_RESULTS_DIR%/}/..")/slurm_logs"
PYTHON_BIN=${BETABATTERY_PYTHON:-/home/zxsun/miniconda3/envs/pp/bin/python}
RECEIPT="$CONTROL_OUTPUT/slurm_submission.txt"
if [[ -e "$RECEIPT" ]]; then
  echo "control submission receipt already exists; do not retry automatically" >&2
  exit 2
fi
if [[ ! -x "$PYTHON_BIN" ]]; then
  echo "Python executable is not available: $PYTHON_BIN" >&2
  exit 2
fi
mkdir -p "$LOG_DIR"
EXPORTS="ALL,BETABATTERY_WORKTREE=$WORKTREE,BETABATTERY_RESULTS_DIR=$BETABATTERY_RESULTS_DIR,BETABATTERY_DATA_DIR=$BETABATTERY_DATA_DIR,BETABATTERY_BOUNDARY_OUTPUT=$BASE_OUTPUT,BETABATTERY_PYTHON=$PYTHON_BIN"
rtk sbatch \
  --job-name=issue33_no_rpt_d401 \
  --partition=CPUcompute \
  --nodes=1 --ntasks=1 --cpus-per-task=1 \
  --time=00:15:00 --no-requeue --signal=B:USR1@90 \
  --chdir="$WORKTREE" \
  --output="$LOG_DIR/%x-%j.out" \
  --error="$LOG_DIR/%x-%j.err" \
  --export="$EXPORTS" \
  "$CONTROL_OUTPUT/run_no_rpt_d401.sh" | tee "$RECEIPT"
