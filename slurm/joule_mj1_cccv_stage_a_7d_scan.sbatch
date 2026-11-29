#!/bin/bash
#SBATCH --job-name=cccv-stage-a-7d
#SBATCH --partition=CPUcompute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=0
#SBATCH --time=48:00:00
#SBATCH --no-requeue
#SBATCH --array=0-47
#SBATCH --output=slurm_logs/%x-%A_%a.out
#SBATCH --error=slurm_logs/%x-%A_%a.err

set -euo pipefail

REPO_ROOT="${BETABATTERY_PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-}}"
if [[ -z "$REPO_ROOT" || ! -f "$REPO_ROOT/scripts/joule_mj1_cccv_stage_a_7d_scan.py" ]]; then
  echo "BETABATTERY_PROJECT_ROOT or SLURM_SUBMIT_DIR must identify the source worktree" >&2
  exit 2
fi
REPO_ROOT="$(cd "$REPO_ROOT" && pwd -P)"
cd "$REPO_ROOT"
mkdir -p slurm_logs

if [[ -z "${BETABATTERY_RESULTS_DIR:-}" || ! -d "$BETABATTERY_RESULTS_DIR" ]]; then
  echo "BETABATTERY_RESULTS_DIR must point to the main worktree results directory" >&2
  exit 2
fi
if [[ -z "${BETABATTERY_DATA_DIR:-}" || ! -d "$BETABATTERY_DATA_DIR" ]]; then
  echo "BETABATTERY_DATA_DIR must point to the main worktree data directory" >&2
  exit 2
fi
if [[ -z "${STAGE_A_7D_SCAN_MANIFEST:-}" || ! -r "$STAGE_A_7D_SCAN_MANIFEST" ]]; then
  echo "STAGE_A_7D_SCAN_MANIFEST must point to a readable prepared 48-row manifest" >&2
  exit 2
fi

if [[ -n "${BETABATTERY_PYTHON:-}" ]]; then
  PYTHON_BIN="$BETABATTERY_PYTHON"
else
  if command -v module >/dev/null 2>&1; then
    module load Miniforge/3
  fi
  BETA_PP_PREFIX="$(conda env list --json | python -c 'import json,sys; print(next(p for p in json.load(sys.stdin)["envs"] if p.rstrip("/").endswith("/envs/pp")))')"
  PYTHON_BIN="${BETA_PP_PREFIX}/bin/python"
fi

if [[ ! -x "$PYTHON_BIN" ]]; then
  echo "pp environment Python is unavailable: $PYTHON_BIN" >&2
  exit 2
fi

export PYTHONPATH="$REPO_ROOT/src:$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

"$PYTHON_BIN" - "$STAGE_A_7D_SCAN_MANIFEST" "$BETABATTERY_DATA_DIR" "$BETABATTERY_RESULTS_DIR" <<'PY'
import json
import sys
from pathlib import Path

import pybamm
import sbi
import torch

manifest_path = Path(sys.argv[1]).expanduser().resolve()
expected_data = Path(sys.argv[2]).expanduser().resolve()
expected_results = Path(sys.argv[3]).expanduser().resolve()
payload = json.loads(manifest_path.read_text(encoding="utf-8"))
manifest_data = Path(payload["data_dir"]).expanduser().resolve()
manifest_results = Path(payload["results_dir"]).expanduser().resolve()
if manifest_data != expected_data or manifest_results != expected_results:
    raise SystemExit(
        f"manifest data/results mismatch: manifest=({manifest_data}, {manifest_results}) "
        f"env=({expected_data}, {expected_results})"
    )
if payload.get("row_count") != 48 or len(payload.get("rows", [])) != 48:
    raise SystemExit("Stage A 7D scan manifest must contain exactly 48 rows")
if not manifest_path.is_relative_to(expected_results):
    raise SystemExit("Stage A 7D scan manifest must be inside BETABATTERY_RESULTS_DIR")
PY

echo "Host: $(hostname)"
echo "Job ID: ${SLURM_JOB_ID:-none} ArrayTask: ${SLURM_ARRAY_TASK_ID:-none}"
echo "Python: $PYTHON_BIN"
echo "Manifest: $STAGE_A_7D_SCAN_MANIFEST"

exec "$PYTHON_BIN" scripts/joule_mj1_cccv_stage_a_7d_scan.py run-one \
  --manifest "$STAGE_A_7D_SCAN_MANIFEST" \
  --index "$SLURM_ARRAY_TASK_ID"
