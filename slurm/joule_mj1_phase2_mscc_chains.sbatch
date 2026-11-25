#!/bin/bash
#SBATCH --job-name=jmj1_p2_mscc_chains
#SBATCH --partition=CPUcompute
#SBATCH --exclude=c4,c9
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=0
#SBATCH --time=24:00:00
#SBATCH --array=0-26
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

CELLS=(1 2 3 4 9 10 13 14 15 16 17 18 19 20 23 24 25 29 5 7 26 30 45 49 22 43 66)
CELL_GROUPS=(train train train train train train train train train train train train train train train train train train validation validation validation validation validation validation test test test)

IDX=${SLURM_ARRAY_TASK_ID}
CELL_ID=${CELLS[$IDX]}
CELL_GROUP=${CELL_GROUPS[$IDX]}

/home/zxsun/miniconda3/envs/pp/bin/python scripts/joule_mj1_mscc_chain_export.py \
    --cell-id "${CELL_ID}" \
    --group "${CELL_GROUP}" \
    --output-root results/MSCC/joule_mj1_phase2_mscc_chains
