#!/bin/bash
#SBATCH --job-name=jmj1_p2_recover4
#SBATCH --partition=CPUcompute
#SBATCH --exclude=c4,c9
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=0
#SBATCH --time=24:00:00
#SBATCH --array=0-3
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

MANIFESTS=(
    results/MSCC/joule_mj1_phase2_pools/mdh_manifest.json
    results/MSCC/joule_mj1_phase2_pools/mdh_manifest.json
    results/MSCC/joule_mj1_phase2_pools/mscc_r200_manifest.json
    results/MSCC/joule_mj1_phase2_pools/mscc_r200_manifest.json
)
TASK_INDICES=(67 82 13 62)

IDX=${SLURM_ARRAY_TASK_ID}
/home/zxsun/miniconda3/envs/pp/bin/python scripts/joule_mj1_endpoint_pool_shard.py \
    run-shard \
    --manifest "${MANIFESTS[$IDX]}" \
    --task-index "${TASK_INDICES[$IDX]}" \
    --shards-root results/MSCC/joule_mj1_phase2_pools/shards \
    --crash-safe
