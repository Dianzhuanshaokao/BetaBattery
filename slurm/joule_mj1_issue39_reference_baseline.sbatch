#!/usr/bin/env bash
# Issue #39 independent synthetic/reference protocol-matched RPT100 baseline.
# CPUcompute, 1 core, no artificial walltime cap, no automatic retry.
#SBATCH --job-name=issue39-ref-baseline
#SBATCH --partition=CPUcompute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --no-requeue
#SBATCH --output=slurm_logs/%x-%j.out
#SBATCH --error=slurm_logs/%x-%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
mkdir -p slurm_logs

: "${BETABATTERY_DATA_DIR:?Set data root}"
: "${BETABATTERY_ISSUE39_BASELINE_CELL_ID:?Set cell id}"
: "${BETABATTERY_ISSUE39_BASELINE_PROTOCOL_HISTORY:?Set protocol history}"
: "${BETABATTERY_ISSUE39_BASELINE_OUTPUT:?Set new output directory}"

if command -v module >/dev/null 2>&1; then
    module purge
    module load gnu9/9.3.0
    module load Miniforge/3
fi
simulation_python="${BETABATTERY_PYTHON:-}"
if [[ -z "${simulation_python}" ]]; then
    if ! command -v conda >/dev/null 2>&1; then
        echo "pp environment discovery requires Miniforge/3 or BETABATTERY_PYTHON" >&2
        exit 2
    fi
    pp_prefix=$(conda env list --json | python -c '
import json, sys
for path in json.load(sys.stdin)["envs"]:
    if path.rstrip("/").endswith("/envs/pp"):
        print(path)
        break
')
    if [[ -z "${pp_prefix}" ]]; then
        echo "Miniforge has no project pp environment" >&2
        exit 2
    fi
    simulation_python="${pp_prefix}/bin/python"
fi
if [[ ! -x "${simulation_python}" ]]; then
    echo "pp environment Python is unavailable: ${simulation_python}" >&2
    exit 2
fi
if [[ "${SLURM_CPUS_PER_TASK}" != "1" || "${SLURM_JOB_PARTITION}" != "CPUcompute" ]]; then
    echo "Issue #39 baseline requires CPUcompute and exactly one CPU" >&2
    exit 2
fi

export PYTHONPATH=src:.
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=""
export GPU=0

exec "${simulation_python}" scripts/joule_mj1_issue39_reference_baseline.py \
  --cell-id "${BETABATTERY_ISSUE39_BASELINE_CELL_ID}" \
  --protocol-history "${BETABATTERY_ISSUE39_BASELINE_PROTOCOL_HISTORY}" \
  --output-dir "${BETABATTERY_ISSUE39_BASELINE_OUTPUT}" \
  --data-root "${BETABATTERY_DATA_DIR}" \
  --repo-root "${SLURM_SUBMIT_DIR}"
