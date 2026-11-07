#!/usr/bin/env bash
# Reproduce the registered all-RPT closed loop with the current calibration modules.
# This is a separate rerun; it does not overwrite the published job 38121 output.
# Expected workload: 1604 DFN solves (401 curves x 4 coordinates).
#SBATCH --job-name=sbi01-loop-repro
#SBATCH --partition=CPUcompute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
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
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1

python=/home/zxsun/miniconda3/envs/pp/bin/python
run_root=results/SBI_0.1C/training
output_root=results/SBI_0.1C/closed_loop_reproduction
workers="${SLURM_CPUS_PER_TASK:-1}"

test -f "${run_root}/estimator.pt" \
    || { echo "FATAL: no published training run at ${run_root}"; exit 1; }
test ! -e "${output_root}/closed_loop" \
    || { echo "FATAL: refusing to overwrite ${output_root}/closed_loop"; exit 1; }

source_drift_args=(
    --accept-source-drift "src/calibration/sbi_0p1c_training.py=workflow consolidation moved frozen-dataset loading into this module; training recipe and weights are unchanged"
    --accept-source-drift "src/calibration/sbi_0p1c_dataset.py=compatibility shim after frozen-dataset functions were moved unchanged to sbi_0p1c_training.py"
    --accept-source-drift "src/calibration/sbi_0p1c_posterior.py=sampling-wrapper only: device placement (job 38068) and condition chunking (job 38072); no weight, prior, region mask, sample count or seed is affected"
    --accept-source-drift "src/calibration/sbi_0p1c_prior.py=workflow consolidation moved parameter decoding and initial-state mapping; validate_prior, domain_diagnostics and sample_prior are unchanged"
    --accept-source-drift "src/calibration/sbi_0p1c_observation.py=workflow consolidation moved registration and Q-V encoding; encode_qv contract is unchanged"
    --accept-source-drift "scripts/run_sbi_0p1c_training.py=output-path validation only; training settings and published weights are unchanged"
)

echo "Job ID:   ${SLURM_JOB_ID}"
echo "Node:     ${SLURMD_NODENAME:-$(hostname)}"
echo "Start:    $(date -Is)"
echo "Run root: ${run_root}"
echo "Output:   ${output_root}/closed_loop"
echo "Workers:  ${workers}"

"${python}" -u scripts/run_sbi_0p1c_closed_loop.py \
    --config configs/sbi_0p1c_closed_loop.json \
    --split-config configs/internal/sbi_0p1c_real_split.json \
    --run-root "${run_root}" \
    --output-dir "${output_root}" \
    --workers "${workers}" \
    "${source_drift_args[@]}"

echo "Finish:   $(date -Is)"
