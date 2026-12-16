#!/bin/bash
#SBATCH --job-name=exp_a_fork
#SBATCH --partition=CPUcompute
#SBATCH --exclude=c8
#SBATCH --cpus-per-task=2
#SBATCH --array=0-3%4
#SBATCH --output=/home/zxsun/BetaBattery/slurm_logs/exp_a_fork-%A_%a.out
#SBATCH --error=/home/zxsun/BetaBattery/slurm_logs/exp_a_fork-%A_%a.err
set -euo pipefail

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTHONPATH=/home/zxsun/BetaBattery/worktrees/stage_a_nonlinear_m3/src:/home/zxsun/BetaBattery/worktrees/stage_a_nonlinear_m3
export BETABATTERY_DATA_DIR=/home/zxsun/BetaBattery/data
export BETABATTERY_RESULTS_DIR=/home/zxsun/BetaBattery/results

cd /home/zxsun/BetaBattery/worktrees/stage_a_nonlinear_m3

cases=(c10_400 c14_300 c9_400 c13_400)
case_key="${cases[${SLURM_ARRAY_TASK_ID}]}"
output_dir="${BETABATTERY_RESULTS_DIR}/MSCC/joule_mj1_stage_a_nonlinear_m3/exp_a_rpt_fork/${case_key}"

/home/zxsun/miniconda3/envs/pp/bin/python \
  scripts/joule_mj1_cccv_exp_a_fork.py \
  --case "${case_key}" \
  --output-dir "${output_dir}" \
  --data-dir "${BETABATTERY_DATA_DIR}" \
  --results-dir "${BETABATTERY_RESULTS_DIR}"
