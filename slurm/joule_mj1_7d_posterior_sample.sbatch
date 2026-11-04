#!/usr/bin/env bash
# Stage 4. Posterior sampling stays closed unless the stage-3 manifest has
# training_release.training_release_allowed=true. This is not scientific acceptance.
# The sample entry still requires a cluster-side weight load after that manifest
# exists; with the committed flow contract the job exits 2 before sampling.
# Expected artifact, after authorization: samples_log10.npy and a JSON record
# with parameter_truth_available=false.
#SBATCH --job-name=mj1_7d_post_sample
#SBATCH --partition=GPUcompute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=0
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
python_bin="${BETABATTERY_PYTHON:-/home/zxsun/miniconda3/envs/pp/bin/python}"
config="${FLOW_CONFIG:-configs/joule_mj1_7d_calibration_flow.json}"
manifest="${TRAINING_MANIFEST:?set TRAINING_MANIFEST to the stage-3 training_manifest.json}"
posterior_dir="${POSTERIOR_DIR:?set POSTERIOR_DIR to one scenario weight directory}"
observation="${OBSERVATION_NPY:?set OBSERVATION_NPY to one 488-D difference vector}"
output_dir="${BETABATTERY_RESULTS_DIR:-results}/joule_mj1_7d_posterior_sample/${SLURM_JOB_ID}"
# Do not module load cuda/11.5. The wrapper still requires posterior_execution_authorized.
"${python_bin}" -u scripts/joule_mj1_7d_calibration_flow.py \
    --config "${config}" \
    --output-dir "${output_dir}" \
    --stage sample \
    --execute \
    --training-manifest "${manifest}" \
    --posterior-dir "${posterior_dir}" \
    --observation "${observation}" \
    --training-config "${TRAINING_CONFIG:-configs/joule_mj1_7d_training.json}"
