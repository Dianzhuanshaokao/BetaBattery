#!/usr/bin/env bash
# One real RPT curve inverted to 11D, then solved forward and overlaid. CPU only.
#
# Budget: configs/internal/sbi_0p1c_real_identification.json -- development-split cell, 100 cycles, one
# posterior mean plus two posterior draws, so three DFN solves under the same solver and fixed
# constant-SEI physics the registered prior forwards use. Development is the piece the split
# reserves for development; validation and test stay untouched for model selection and final
# evaluation. The cell comes from the registered rule (lowest development id with an encoded
# record), never from looking at a curve.
#
# Three solves serially on one core, matching the pilot sbatch: each is ~15-20 minutes, so the
# wall limit is generous rather than tight. No node exclusion -- c3 has been IDLE+DRAIN since
# 2026-10-12, so an exclusion list would queue rather than fail.
#SBATCH --job-name=sbi01-real
#SBATCH --partition=CPUcompute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=0
#SBATCH --time=06:00:00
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
run_root=results/11D/training

# The same single registered source-drift acceptance the 2026-10-13 evaluation used, and only
# this one: src/identification_11d/startpoint_posterior.py gained two sampling-wrapper fixes after job
# 38056 published. Neither touches a weight, so the posterior read here is 38056's.
source_drift='src/identification_11d/startpoint_posterior.py=sampling-wrapper only: device placement (job 38068) and condition chunking (job 38072); no weight, prior, region mask, sample count or seed is affected'

test -f "${run_root}/estimator.pt" \
    || { echo "FATAL: no published training run at ${run_root}"; exit 1; }

echo "Job ID:   ${SLURM_JOB_ID}"
echo "Node:     ${SLURMD_NODENAME:-$(hostname)}"
echo "Start:    $(date -Is)"
echo "Run root: ${run_root}"

"${python}" -u scripts/startpoint.py real-identify \
    --config configs/internal/sbi_0p1c_real_identification.json \
    --split-config configs/internal/sbi_0p1c_real_split.json \
    --run-root "${run_root}" \
    --output-dir results/11D \
    --accept-source-drift "${source_drift}"

echo "Finish:   $(date -Is)"
