#!/usr/bin/env bash
# Stage 0. Engineering smoke only: progress byte cap and native-IC line throttle.
# No DFN, no training, no posterior sample.
# Submit from the project root:
#   sbatch slurm/joule_mj1_7d_log_governor_smoke.sbatch
# Expected artifact: ${BETABATTERY_RESULTS_DIR:-results}/joule_mj1_7d_log_governor_smoke/${SLURM_JOB_ID}/log_governor_smoke.json
#SBATCH --job-name=mj1_7d_log_smoke
#SBATCH --partition=CPUcompute
#SBATCH --nodelist=c4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=00:15:00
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
python_bin="${BETABATTERY_PYTHON:-/home/zxsun/miniconda3/envs/pp/bin/python}"
output_dir="${BETABATTERY_RESULTS_DIR:-results}/joule_mj1_7d_log_governor_smoke/${SLURM_JOB_ID}"
"${python_bin}" -u scripts/joule_mj1_7d_log_governor_smoke.py --output-dir "${output_dir}"
