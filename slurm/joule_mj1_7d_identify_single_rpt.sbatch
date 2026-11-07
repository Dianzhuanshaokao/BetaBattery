#!/usr/bin/env bash
#SBATCH --job-name=mj1_7d_ident_single
#SBATCH --partition=CPUcompute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=02:00:00
#SBATCH --no-requeue
#SBATCH --output=slurm_logs/%x-%j.out
#SBATCH --error=slurm_logs/%x-%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?submit from the BetaBattery project root}"
mkdir -p slurm_logs
if command -v module >/dev/null 2>&1; then
    module load gnu9
    module load Miniforge/3
fi
export PYTHONPATH=src:.
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
python_bin="${BETABATTERY_PYTHON:-/home/zxsun/miniconda3/envs/pp/bin/python}"
config="${IDENT_CONFIG:-/home/zxsun/betabattery_run_configs/joule_mj1_7d_single_rpt_identification.authorized.json}"
rpt_cycle="${RPT_CYCLE:?set RPT_CYCLE to 200, 300, 400, or 500}"
"${python_bin}" -u scripts/joule_mj1_7d_identify.py \
    --config "${config}" \
    --frozen-dataset results/joule_mj1_7d_frozen_dataset/40543_40614_splitA \
    --observations data/LG_MJ1/observations/cell_1_ageing_observations.json \
    --rpt-cycle "${rpt_cycle}" \
    --output-dir "results/joule_mj1_7d_identification_single_rpt/${SLURM_JOB_ID}" \
    --execute
