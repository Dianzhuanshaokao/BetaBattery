#!/usr/bin/env bash
# Stage 5a. Two SBC forwards, candidate ids 100 and 101. Theta is a simulation
# label, not a Joule parameter truth. Submit only after stage 4 is authorized.
# calibration_claim_allowed stays false at this count.
# Expected artifact per task: the same terminal forward record as the campaign.
#SBATCH --job-name=mj1_7d_sbc_pilot
#SBATCH --partition=CPUcompute
#SBATCH --nodelist=c4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=24:00:00
#SBATCH --array=100-101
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
config="${FLOW_CONFIG:-configs/joule_mj1_7d_calibration_flow.json}"
manifest="${TRAINING_MANIFEST:?set TRAINING_MANIFEST to the stage-3 training_manifest.json}"
candidate_id="${SLURM_ARRAY_TASK_ID:?array task id is the SBC candidate id}"
output_dir="${BETABATTERY_RESULTS_DIR:-results}/joule_mj1_7d_sbc/${SLURM_ARRAY_JOB_ID}/candidate_${candidate_id}"
"${python_bin}" -u scripts/joule_mj1_7d_calibration_flow.py \
    --config "${config}" \
    --output-dir "${output_dir}" \
    --stage sbc \
    --scope pilot \
    --candidate-id "${candidate_id}" \
    --execute \
    --training-manifest "${manifest}" \
    --data-root "${BETABATTERY_DATA_DIR:-data}" \
    --results-root "${BETABATTERY_RESULTS_DIR:-results}"
