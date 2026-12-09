#!/usr/bin/env bash
# R4-C: one serial cell_8 explicit C1/V1 action screen and selected ten-cycle rollouts.
# Submit from the implementation worktree after slurm_logs/ exists.
#SBATCH --job-name=joule-r4c-action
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
    echo "R4-C requires CPUcompute and exactly one CPU" >&2
    exit 2
fi

export PYTHONPATH=src:.
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export BETABATTERY_PYTHON="${simulation_python}"

echo "R4-C job=${SLURM_JOB_ID} node=${SLURMD_NODENAME:-unknown} partition=${SLURM_JOB_PARTITION} cpus=${SLURM_CPUS_PER_TASK}"
echo "data=${BETABATTERY_DATA_DIR}"
echo "results=${BETABATTERY_RESULTS_DIR}"
echo "python=${simulation_python}"
"${simulation_python}" -u scripts/joule_mj1_continuous_action_study.py
echo "R4-C terminal status: completed"
