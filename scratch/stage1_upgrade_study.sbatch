#!/usr/bin/env bash
#SBATCH --job-name=dev_stage1_upgrade
#SBATCH --partition=CPUcompute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --mem=0
#SBATCH --time=02:00:00
#SBATCH --no-requeue
#SBATCH --output=slurm_logs/%x-%j.out
#SBATCH --error=slurm_logs/%x-%j.err

set -euo pipefail
code_root="${SLURM_SUBMIT_DIR:?submit from the BetaBattery checkout}"
cd "${code_root}"
mkdir -p slurm_logs

export PYTHONPATH="${code_root}/src:${code_root}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python_bin="${BETABATTERY_PYTHON:-${HOME}/miniconda3/envs/pp/bin/python}"

echo "Host: $(hostname)  Job: ${SLURM_JOB_ID}  CPUs: ${SLURM_CPUS_PER_TASK}"
exec "${python_bin}" "${code_root}/scratch/dev_stage1_upgrade_study.py"
