#!/usr/bin/env bash
# Evaluating the published SBI_0.1C posterior on the frozen holdout. GPU only.
#
# This is the second half of the 2026-10-13 sign-off: the recipe was approved and
# the owner ran it as job 38056 (c1, 200/200 epochs, registered_recipe_reproduced
# true), and the same decision asked for the evaluation to cover the whole frozen
# holdout -- validation.max_evaluation_points is 4,975, so nothing is subsampled
# and the subset machinery stays inert.
#
# It runs on the GPU rather than the CPU that the CLI defaults to. sample_batched
# rejects per holdout column until each of the 4,975 has 1,000 region-valid draws,
# so the work is many millions of flow evaluations; the card is what makes that a
# short job. device is recorded in the evaluation report either way, so the choice
# is visible in the artifact rather than only in this file.
#
# No module load cuda/...: torch 2.11.0+cu128 ships its own CUDA 12.8 runtime and
# the GPU nodes run driver 570.133.07, which supports it. The site cuda/11.5 module
# would put CUDA 11.5 libraries ahead of torch's bundled ones on LD_LIBRARY_PATH.
#
# No node exclusion, same as the training script: the exclusion was a 2026-10-09
# workaround for c1/c2 lacking /home and it is repaired, while c3 is IDLE+DRAIN
# since 2026-10-12, so an exclusion list would queue rather than fail.
#SBATCH --job-name=sbi01-eval
#SBATCH --partition=GPUcompute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=0
#SBATCH --time=12:00:00
#SBATCH --no-requeue
#SBATCH --output=slurm_logs/%x-%j.out
#SBATCH --error=slurm_logs/%x-%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
mkdir -p slurm_logs

if command -v module &>/dev/null; then
    module purge
    module load gnu9/9.3.0
    module load Miniforge/3
fi

export PYTHONPATH=src:.
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1

training_config="${SBI_0P1C_TRAINING_CONFIG:-configs/sbi_0p1c_posterior.json}"
output_dir="${SBI_0P1C_EVAL_OUTPUT:-results/11D}"
run_root="${SBI_0P1C_RUN_ROOT:-results/11D/training}"

# One registered source-drift acceptance, and only this one. Between job 38056
# publishing and this evaluation, src/identification_11d/startpoint_posterior.py gained two
# fixes to the sampling wrapper, both found by failed evaluation jobs: tensors now
# move to the estimator's device (job 38068), and the conditions handed to sbi's
# batched rejection sampler are now chunked (job 38072, which otherwise spends its
# whole 600 s budget in a single call that cannot make progress). That file also
# holds the training entry points, but neither fix touches them: no weight, no
# prior, no region mask, no sample count and no seed changes, so the evaluated
# posterior is 38056's, not a re-run's. Re-running instead would swap in different
# weights (device_identity records deterministic_algorithms false), which is a
# larger change to the result than the drift itself. verify_training_run records
# this verbatim in the report and still refuses any other drifted file.
source_drift='src/identification_11d/startpoint_posterior.py=sampling-wrapper only: device placement (job 38068) and condition chunking (job 38072); no weight, prior, region mask, sample count or seed is affected'

echo "Job ID:   ${SLURM_JOB_ID}"
echo "Node:     ${SLURMD_NODENAME:-$(hostname)}"
echo "Start:    $(date -Is)"
echo "Run root: ${run_root}"
echo "Output:   ${output_dir}"

# Preflight: the run being evaluated has to be readable from this node before
# torch loads, so a node that cannot see /home fails at the top instead of after
# minutes of sampling. evaluate-posterior re-hashes the run against both configs
# and refuses anything that does not match, which is the check that matters.
test -f "${run_root}/estimator.pt" \
    || { echo "FATAL: no published training run at ${run_root}"; exit 1; }
test -f "${training_config}" || { echo "FATAL: no checkout at ${SLURM_SUBMIT_DIR}"; exit 1; }

if command -v nvidia-smi &>/dev/null; then
    nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader || true
fi

"${BETABATTERY_PYTHON:-/home/zxsun/miniconda3/envs/pp/bin/python}" -u scripts/startpoint.py \
    evaluate-posterior \
    --config configs/sbi_0p1c_prior.json \
    --training-config "${training_config}" \
    --run-root "${run_root}" \
    --output-dir "${output_dir}" \
    --device cuda \
    --accept-source-drift "${source_drift}"

echo "Finish:   $(date -Is)"
