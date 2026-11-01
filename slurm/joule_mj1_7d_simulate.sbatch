#!/usr/bin/env bash
#SBATCH --job-name=mj1_7d_candidates
#SBATCH --partition=CPUcompute
#SBATCH --nodelist=c9
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=24:00:00
#SBATCH --no-requeue
#SBATCH --output=slurm_logs/%x-%j.out
#SBATCH --error=slurm_logs/%x-%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?submit from the BetaBattery project root}"
mkdir -p slurm_logs

export PYTHONPATH=src:.
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export MKL_NUM_THREADS=4

python_bin="${BETABATTERY_PYTHON:-/home/zxsun/miniconda3/envs/pp/bin/python}"
"${python_bin}" -u scripts/joule_mj1_7d_simulate.py \
    --config configs/joule_mj1_7d_simulation.json \
    --output-dir "/data/lab/simulation/BetaBattery/joule_mj1_7d_simulation/${SLURM_JOB_ID}" \
    --data-root "${BETABATTERY_DATA_DIR:-data}" \
    --results-root "${BETABATTERY_RESULTS_DIR:-results}"
