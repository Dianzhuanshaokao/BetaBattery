#!/bin/bash
#SBATCH --job-name=stage_a_11d_r1
#SBATCH --partition=CPUcompute
#SBATCH --array=0-287%160
#SBATCH --cpus-per-task=1
#SBATCH --time=04:00:00
#SBATCH --output=/home/zxsun/BetaBattery/results/MSCC/joule_mj1_cccv_stage_a_uniform_native/stage_a_m1/conditional_11d_r1r2/slurm_logs/r1_shard-%A_%a.out
#SBATCH --error=/home/zxsun/BetaBattery/results/MSCC/joule_mj1_cccv_stage_a_uniform_native/stage_a_m1/conditional_11d_r1r2/slurm_logs/r1_shard-%A_%a.err
set -euo pipefail
cd /home/zxsun/BetaBattery/worktrees/stage_a_closed_loop
export PYTHONPATH=src:.
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export BETABATTERY_DATA_DIR=/home/zxsun/BetaBattery/data
export BETABATTERY_RESULTS_DIR=/home/zxsun/BetaBattery/results
"/home/zxsun/miniconda3/envs/pp/bin/python" scripts/joule_mj1_endpoint_pool_shard.py run-shard --manifest "/home/zxsun/BetaBattery/results/MSCC/joule_mj1_cccv_stage_a_uniform_native/stage_a_m1/conditional_11d_r1r2/r1_manifest.json" --task-index "$SLURM_ARRAY_TASK_ID" --shards-root "/home/zxsun/BetaBattery/results/MSCC/joule_mj1_cccv_stage_a_uniform_native/stage_a_m1/conditional_11d_r1r2/r1/shards" --crash-safe --candidate-timeout-s 180
