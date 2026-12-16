#!/bin/bash
#SBATCH --job-name=w7_v7_fit
#SBATCH --partition=CPUcompute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=08:00:00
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
exec "${python_bin}" scripts/joule_mj1_cccv_interval.py fit-7d \
  --training-pool /home/zxsun/BetaBattery/results/CCCV/stage_a_wave3/seven_d_pool_extended_dsei \
  --model-out /home/zxsun/BetaBattery/results/CCCV/stage_a_wave7/model_7de_v7_fit/joule_mj1_cccv_interval_model.json \
  --report-out /home/zxsun/BetaBattery/results/CCCV/stage_a_wave7/model_7de_v7_fit/seven_d_fit_report_7de_v7.json \
  --loo-models-dir /home/zxsun/BetaBattery/results/CCCV/stage_a_wave7/model_7de_v7_fit/seven_d_loo_models_7de_v7 \
  --model-family 7de \
  --rpt100-anchor-pool-manifest /home/zxsun/BetaBattery/results/CCCV/stage_a_wave5/rpt100_stage2_anchor_pool/rpt100_anchor_pool_manifest.json
