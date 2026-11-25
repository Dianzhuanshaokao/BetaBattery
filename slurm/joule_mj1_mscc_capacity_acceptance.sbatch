#!/bin/bash
#SBATCH --job-name=jmj1_mscc_accept
#SBATCH --partition=CPUcompute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=0
#SBATCH --time=48:00:00
#SBATCH --no-requeue
#SBATCH --output=slurm_logs/%x-%j.out
#SBATCH --error=slurm_logs/%x-%j.err

set -euo pipefail

cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
mkdir -p slurm_logs

module load Miniforge/3
BETA_PP_PREFIX="$(conda env list --json | python -c 'import json,sys; print(next(p for p in json.load(sys.stdin)["envs"] if p.rstrip("/").endswith("/envs/pp")))')"
BETA_PP_PYTHON="${BETA_PP_PREFIX}/bin/python"
if [[ ! -x "${BETA_PP_PYTHON}" ]]; then
    echo "pp environment Python is unavailable: ${BETA_PP_PYTHON}" >&2
    exit 1
fi

export PYTHONPATH="src:."
export BETABATTERY_RESULTS_DIR="${SLURM_SUBMIT_DIR:-$(pwd)}/results"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

echo "Host: $(hostname)"
echo "Job ID: ${SLURM_JOB_ID:-none}"
echo "Python: ${BETA_PP_PYTHON}"
echo "Args: $*"

exec "${BETA_PP_PYTHON}" scripts/joule_mj1_mscc_capacity_acceptance.py "$@"
