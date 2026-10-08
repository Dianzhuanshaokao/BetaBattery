#!/usr/bin/env bash
#SBATCH --job-name=sbi01-full
#SBATCH --partition=CPUcompute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --array=0-99%8
#SBATCH --no-requeue
#SBATCH --output=slurm_logs/%x-%j.out
#SBATCH --error=slurm_logs/%x-%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
mkdir -p slurm_logs
: "${SBI_0P1C_SIMULATION_ROOT:?Set the explicit frozen simulation run root}"
if command -v module &>/dev/null; then
    module purge
    module load gnu9/9.3.0
    module load Miniforge/3
fi
export PYTHONPATH=src:.
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
simulation_python="${BETABATTERY_PYTHON:-/home/zxsun/miniconda3/envs/pp/bin/python}"
"${simulation_python}" -u scripts/run_sbi_0p1c_simulation.py \
    --run-root "${SBI_0P1C_SIMULATION_ROOT}" --shard-id "${SLURM_ARRAY_TASK_ID}"
