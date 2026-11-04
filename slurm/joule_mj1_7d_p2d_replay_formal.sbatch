#!/usr/bin/env bash
# Stage 6b. Three descriptive P2D replays, candidate ids 200-202.
# No single nodelist. Same gates as the pilot. No verdict is emitted.
# Expected artifact per task: forward summary/terminal with verdict_emitted=false.
#SBATCH --job-name=mj1_7d_p2d_formal
#SBATCH --partition=CPUcompute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=24:00:00
#SBATCH --array=200-202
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
samples="${SAMPLES_NPY:?set SAMPLES_NPY to the stage-4 samples_log10.npy}"
candidate_id="${SLURM_ARRAY_TASK_ID:?array task id is the replay candidate id}"
output_dir="${BETABATTERY_RESULTS_DIR:-results}/joule_mj1_7d_p2d_replay/${SLURM_ARRAY_JOB_ID}/candidate_${candidate_id}"
"${python_bin}" -u scripts/joule_mj1_7d_calibration_flow.py \
    --config "${config}" \
    --output-dir "${output_dir}" \
    --stage p2d \
    --scope formal \
    --candidate-id "${candidate_id}" \
    --execute \
    --training-manifest "${manifest}" \
    --samples "${samples}" \
    --data-root "${BETABATTERY_DATA_DIR:-data}" \
    --results-root "${BETABATTERY_RESULTS_DIR:-results}"
