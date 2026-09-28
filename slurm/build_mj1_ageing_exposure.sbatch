#!/usr/bin/env bash
#SBATCH --job-name=mj1-age-exposure
#SBATCH --partition=CPUcompute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=0
#SBATCH --exclude=c[8,10-11]
#SBATCH --time=24:00:00
#SBATCH --array=0-9%2
#SBATCH --output=slurm_logs/%x-%A_%a.out
#SBATCH --error=slurm_logs/%x-%A_%a.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
export PYTHONPATH=src:.
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
cells=(78 79 82 83 85 86 87 88 89 91)
/home/zxsun/miniconda3/envs/pp/bin/python -u scripts/build_mj1_ageing_exposure.py \
  --cell-id "${cells[${SLURM_ARRAY_TASK_ID}]}" --output-dir "$1"
