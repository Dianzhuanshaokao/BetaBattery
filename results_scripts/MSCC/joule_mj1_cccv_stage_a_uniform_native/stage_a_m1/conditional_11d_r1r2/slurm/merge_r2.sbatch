#!/bin/bash
#SBATCH --job-name=stage_a_merge_r2
#SBATCH --partition=CPUcompute
#SBATCH --cpus-per-task=1
#SBATCH --time=01:00:00
#SBATCH --output=/home/zxsun/BetaBattery/results/MSCC/joule_mj1_cccv_stage_a_uniform_native/stage_a_m1/conditional_11d_r1r2/slurm_logs/merge_r2-%j.out
#SBATCH --error=/home/zxsun/BetaBattery/results/MSCC/joule_mj1_cccv_stage_a_uniform_native/stage_a_m1/conditional_11d_r1r2/slurm_logs/merge_r2-%j.err
set -euo pipefail
cd /home/zxsun/BetaBattery/worktrees/stage_a_closed_loop
export PYTHONPATH=src:.
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export BETABATTERY_DATA_DIR=/home/zxsun/BetaBattery/data
export BETABATTERY_RESULTS_DIR=/home/zxsun/BetaBattery/results
"/home/zxsun/miniconda3/envs/pp/bin/python" scripts/joule_mj1_endpoint_pool_shard.py merge --manifest "/home/zxsun/BetaBattery/results/MSCC/joule_mj1_cccv_stage_a_uniform_native/stage_a_m1/conditional_11d_r1r2/r2_manifest.json" --shards-root "/home/zxsun/BetaBattery/results/MSCC/joule_mj1_cccv_stage_a_uniform_native/stage_a_m1/conditional_11d_r1r2/r2/shards" --pools-root "/home/zxsun/BetaBattery/results/MSCC/joule_mj1_cccv_stage_a_uniform_native/stage_a_m1/conditional_11d_r1r2/r2/pools"
