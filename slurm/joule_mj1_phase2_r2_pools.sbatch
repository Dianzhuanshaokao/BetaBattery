#!/bin/bash
#SBATCH --job-name=jmj1_p2_r2_pools
#SBATCH --partition=CPUcompute
#SBATCH --exclude=c4,c9
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=0
#SBATCH --time=24:00:00
#SBATCH --array=0-737
#SBATCH --output=slurm_logs/%x-%A_%a.out
#SBATCH --error=slurm_logs/%x-%A_%a.err

set -euo pipefail

cd "${SLURM_SUBMIT_DIR:-/home/zxsun/BetaBattery}"
mkdir -p slurm_logs

export PYTHONPATH=src:.
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export BETABATTERY_RESULTS_DIR=/home/zxsun/BetaBattery/results

/home/zxsun/miniconda3/envs/pp/bin/python scripts/joule_mj1_endpoint_pool_shard.py \
    run-shard \
    --manifest results/MSCC/joule_mj1_phase2_r2_pools/r2_manifest.json \
    --task-index "${SLURM_ARRAY_TASK_ID}" \
    --shards-root results/MSCC/joule_mj1_phase2_r2_pools/shards \
    --crash-safe \
    --candidate-timeout-s 600
