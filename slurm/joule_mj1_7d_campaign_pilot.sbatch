#!/usr/bin/env bash
# Stage 1. One new candidate, id 8, on CPUcompute/c4.
# The committed contract has execution_approved=false, so this job exits 2
# before PyBaMM until a named authorization is written into a run copy of
# configs/joule_mj1_7d_candidate_campaign.json and passed with CAMPAIGN_CONFIG.
# Do not reopen jobs 40196, 40305, 40318, 40341, or 40511.
# Expected artifact, after authorization: one candidate directory with
# summary.json, terminal.json, and accepted-step records.
# parameter_truth_available remains false.
# Submit:
#   sbatch slurm/joule_mj1_7d_campaign_pilot.sbatch
#SBATCH --job-name=mj1_7d_camp_pilot
#SBATCH --partition=CPUcompute
#SBATCH --nodelist=c4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=24:00:00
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
output_dir="${BETABATTERY_RESULTS_DIR:-results}/joule_mj1_7d_candidate_campaign/${SLURM_JOB_ID}/candidate_08"
"${python_bin}" -u scripts/joule_mj1_7d_campaign.py \
    --config "${config}" \
    --output-dir "${output_dir}" \
    --scope pilot \
    --candidate-id 8 \
    --execute \
    --data-root "${BETABATTERY_DATA_DIR:-data}" \
    --results-root "${BETABATTERY_RESULTS_DIR:-results}"
