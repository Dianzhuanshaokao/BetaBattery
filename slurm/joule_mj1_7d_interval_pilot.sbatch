#!/usr/bin/env bash
#SBATCH --job-name=mj1_7d_interval
#SBATCH --partition=CPUcompute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=24:00:00
#SBATCH --output=slurm_logs/%x-%j.out
#SBATCH --error=slurm_logs/%x-%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?submit from project root}"
mkdir -p slurm_logs
module load gnu9
module load Miniforge/3
export PYTHONPATH=src:.
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
python_bin="${BETABATTERY_PYTHON:-${HOME}/miniconda3/envs/pp/bin/python}"
"${python_bin}" -u scripts/joule_mj1_7d_interval_pilot.py \
    --config "${INTERVAL_CONFIG:-configs/joule_mj1_7d_simulation.json}" \
    --output-dir "${BETABATTERY_RESULTS_DIR:-results}/7D/interval_pilot/${SLURM_JOB_ID}"
