#!/bin/bash
#SBATCH --job-name=w7_v7_unittest_b0fix
#SBATCH --partition=CPUcompute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=02:00:00
#SBATCH --no-requeue
#SBATCH --output=/home/zxsun/BetaBattery/slurm_logs/%x-%j.out
#SBATCH --error=/home/zxsun/BetaBattery/slurm_logs/%x-%j.err

set -euo pipefail
code_root="/home/zxsun/.t3/worktrees/BetaBattery/t3-a5d4e3a2-a202b8c846849347"
cd "${code_root}"
export PYTHONPATH="${code_root}/src:${code_root}"
export BETABATTERY_DATA_DIR="/home/zxsun/BetaBattery/data"
export BETABATTERY_RESULTS_DIR="/home/zxsun/BetaBattery/results"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python_bin="${HOME}/miniconda3/envs/pp/bin/python"

echo "Host: $(hostname)  Job: ${SLURM_JOB_ID}  CPUs: ${SLURM_CPUS_PER_TASK}"
exec "${python_bin}" -m pytest -q tests/test_joule_mj1_cccv_engine.py
