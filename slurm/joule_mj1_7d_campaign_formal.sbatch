#!/usr/bin/env bash
# Stage 2. Formal prior-draw array, candidate ids 8-47 (40 attempts, no refill).
# No single nodelist: Slurm may place tasks on CPUcompute c4-c11.
# After a successful stage-1 pilot, submit --array=9-47 so id 8 is not repeated.
# A directory that already has terminal.json is left unchanged and the task exits 0.
# An incomplete directory without terminal.json exits 2; resume is not supported.
# 40318 used 1:34:00 and about 5.47 GB of result files for one full trajectory
# (results/.../40318/README.md). Plan disk for that order of magnitude per task.
# Expected artifact per task: summary.json, terminal.json, accepted-step records.
#SBATCH --job-name=mj1_7d_camp_formal
#SBATCH --partition=CPUcompute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=24:00:00
#SBATCH --array=8-47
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
config="${CAMPAIGN_CONFIG:-configs/joule_mj1_7d_candidate_campaign.json}"
candidate_id="${SLURM_ARRAY_TASK_ID:?array task id is the candidate id}"
printf -v candidate_name 'candidate_%02d' "${candidate_id}"
output_dir="${BETABATTERY_RESULTS_DIR:-results}/joule_mj1_7d_candidate_campaign/${SLURM_ARRAY_JOB_ID}/${candidate_name}"
"${python_bin}" -u scripts/joule_mj1_7d_campaign.py \
    --config "${config}" \
    --output-dir "${output_dir}" \
    --scope formal \
    --candidate-id "${candidate_id}" \
    --execute \
    --data-root "${BETABATTERY_DATA_DIR:-data}" \
    --results-root "${BETABATTERY_RESULTS_DIR:-results}"
