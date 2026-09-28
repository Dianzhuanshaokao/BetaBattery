#!/usr/bin/env bash
#SBATCH --job-name=sbi01-dfn-pilot
#SBATCH --partition=CPUcompute
#SBATCH --nodelist=c8
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=0
#SBATCH --time=48:00:00
#SBATCH --no-requeue
#SBATCH --output=slurm_logs/%x-%j.out
#SBATCH --error=slurm_logs/%x-%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
mkdir -p slurm_logs
export PYTHONPATH=src:.
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python=/home/zxsun/miniconda3/envs/pp/bin/python
"${python}" -u scripts/run_sbi_0p1c_dfn_pilot.py \
  --config configs/sbi_0p1c.json --pilot-config configs/sbi_0p1c_pilot.json \
  --output-dir "results/SBI_0.1C/dfn_pilot/${SLURM_JOB_ID}"
