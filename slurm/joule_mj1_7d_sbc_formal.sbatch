#!/usr/bin/env bash
# Stage 5b. Formal SBC array, candidate ids 100-131 (32 simulation labels).
# No single nodelist. Ids 100-101 that already have terminal.json are not rerun.
# Do not claim calibration from a smaller count. Joule parameter truth stays false.
# Expected artifact per task: terminal forward record. Rank tables are computed
# from those simulation labels and posterior draws after the forwards exist;
# this script does not invent ranks.
#SBATCH --job-name=mj1_7d_sbc_formal
#SBATCH --partition=CPUcompute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=24:00:00
#SBATCH --array=100-131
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
    --scope formal \
    --candidate-id "${candidate_id}" \
    --execute \
    --training-manifest "${manifest}" \
    --data-root "${BETABATTERY_DATA_DIR:-data}" \
    --results-root "${BETABATTERY_RESULTS_DIR:-results}"
