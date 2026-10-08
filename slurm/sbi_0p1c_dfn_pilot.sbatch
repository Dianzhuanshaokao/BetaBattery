#!/usr/bin/env bash
#SBATCH --job-name=sbi01-joint
#SBATCH --partition=CPUcompute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=0
#SBATCH --no-requeue
#SBATCH --output=slurm_logs/%x-%j.out
#SBATCH --error=slurm_logs/%x-%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
mkdir -p slurm_logs
if command -v module &>/dev/null; then
    module purge
    module load gnu9/9.3.0
    module load Miniforge/3
fi
export PYTHONPATH=src:.
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python=/home/zxsun/miniconda3/envs/pp/bin/python
"${python}" -u scripts/run_sbi_0p1c_dfn_pilot.py \
  --config configs/sbi_0p1c_physical_prior.json --pilot-config configs/sbi_0p1c_joint_validation.json \
  --output-dir "results/SBI_0.1C/dfn_pilot/${SLURM_JOB_ID}"
