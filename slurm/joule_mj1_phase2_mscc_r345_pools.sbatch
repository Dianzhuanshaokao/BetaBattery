#!/bin/bash
#SBATCH --job-name=jmj1_p2_mscc_r345
#SBATCH --partition=CPUcompute
#SBATCH --exclude=c4,c9
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=0
#SBATCH --time=24:00:00
#SBATCH --array=0-287
#SBATCH --output=slurm_logs/%x-%A_%a.out
#SBATCH --error=slurm_logs/%x-%A_%a.err

set -euo pipefail

cd /home/zxsun/BetaBattery
export PYTHONPATH=src:.
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export BETABATTERY_RESULTS_DIR=/home/zxsun/BetaBattery/results

/home/zxsun/miniconda3/envs/pp/bin/python scripts/joule_mj1_endpoint_pool_shard.py \
    run-shard \
    --manifest results/MSCC/joule_mj1_phase2_pools/mscc_r345_manifest.json \
    --task-index "${SLURM_ARRAY_TASK_ID}" \
    --shards-root results/MSCC/joule_mj1_phase2_pools/shards \
    --crash-safe
