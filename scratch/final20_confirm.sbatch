#!/usr/bin/env bash
#SBATCH --job-name=dev_final20_confirm
#SBATCH --partition=CPUcompute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=0
#SBATCH --time=01:00:00
#SBATCH --no-requeue
#SBATCH --output=slurm_logs/%x-%j.out
#SBATCH --error=slurm_logs/%x-%j.err
set -euo pipefail
code_root="${SLURM_SUBMIT_DIR:?}"
cd "${code_root}"; mkdir -p slurm_logs
export PYTHONPATH="${code_root}/src:${code_root}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
exec "${HOME}/miniconda3/envs/pp/bin/python" "${code_root}/scratch/final20_confirm.py"
