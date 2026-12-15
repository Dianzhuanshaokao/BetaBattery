#!/usr/bin/env bash
# Issue #37 twin-branch consistency / local-LAM paired ablation (CPUcompute, 1 core).
#SBATCH --job-name=issue37-official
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

: "${BETABATTERY_DATA_DIR:?Set the shared BetaBattery data root}"
: "${BETABATTERY_RESULTS_DIR:?Set the primary BetaBattery results root}"
: "${BETABATTERY_ISSUE37S2_MODE:?Set consistency or ablation}"
: "${BETABATTERY_ISSUE37S2_OUTPUT:?Set the output directory}"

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
    echo "Issue #37 stage2 requires CPUcompute and exactly one CPU" >&2
    exit 2
fi

export PYTHONPATH=src:.
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

args=(
  "${BETABATTERY_ISSUE37S2_MODE}"
  --data-root "${BETABATTERY_DATA_DIR}"
  --results-root "${BETABATTERY_RESULTS_DIR}"
  --output-dir "${BETABATTERY_ISSUE37S2_OUTPUT}"
)
if [[ -n "${BETABATTERY_ISSUE37S2_CYCLES:-}" ]]; then
  args+=(--cycles "${BETABATTERY_ISSUE37S2_CYCLES}")
fi
if [[ -n "${BETABATTERY_ISSUE37S2_ARMS:-}" ]]; then
  args+=(--arms "${BETABATTERY_ISSUE37S2_ARMS}")
fi
if [[ -n "${BETABATTERY_ISSUE37S2_START_CYCLE:-}" ]]; then
  args+=(--start-cycle "${BETABATTERY_ISSUE37S2_START_CYCLE}")
fi
if [[ -n "${BETABATTERY_ISSUE37S2_PROTOCOL:-}" ]]; then
  args+=(--protocol-code "${BETABATTERY_ISSUE37S2_PROTOCOL}")
fi
if [[ -n "${BETABATTERY_ISSUE37S2_EXTRA_ARGS:-}" ]]; then
  # shellcheck disable=SC2206
  extra=( ${BETABATTERY_ISSUE37S2_EXTRA_ARGS} )
  args+=("${extra[@]}")
fi

exec "${simulation_python}" scripts/joule_mj1_issue37_official_twin.py "${args[@]}"
