#!/usr/bin/env bash
# Every encoded MJ1 RPT curve inverted to 11D, solved forward, and summarized. CPU only.
#
# Budget: configs/sbi_0p1c_closed_loop.json -- all 401 encoded curves, a posterior mean plus the
# theta_p 10%/90% draws per curve (three solves, matching job 38078), plus one shared-coordinate
# baseline over the same curves. 1604 DFN solves in total. Job 38078 solved three curves in 46 s
# of wall time including imports, so a generous limit is chosen rather than a tight estimate and
# the 16 workers spread the solves; each worker rebuilds the PyBaMM model, which is why the limit
# is hours and not minutes. No node exclusion -- c3 has been IDLE+DRAIN since 2026-10-12, so an
# exclusion list would queue rather than fail.
#SBATCH --job-name=sbi01-loop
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

# One thread per worker: the parallelism is across curves, not inside a solve.
export PYTHONPATH=src:.
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1

python=/home/zxsun/miniconda3/envs/pp/bin/python
run_root=results/11D/training
workers="${SLURM_CPUS_PER_TASK:-1}"

# The same single registered source-drift acceptance the 2026-10-13 evaluation and job 38078 used,
# and only this one: src/identification_11d/startpoint_posterior.py gained two sampling-wrapper fixes after
# job 38056 published. Neither touches a weight, so the posterior read here is 38056's.
source_drift='src/identification_11d/startpoint_posterior.py=sampling-wrapper only: device placement (job 38068) and condition chunking (job 38072); no weight, prior, region mask, sample count or seed is affected'

test -f "${run_root}/estimator.pt" \
    || { echo "FATAL: no published training run at ${run_root}"; exit 1; }

echo "Job ID:   ${SLURM_JOB_ID}"
echo "Node:     ${SLURMD_NODENAME:-$(hostname)}"
echo "Start:    $(date -Is)"
echo "Run root: ${run_root}"
echo "Workers:  ${workers}"

"${python}" -u scripts/startpoint.py closed-loop \
    --config configs/sbi_0p1c_closed_loop.json \
    --split-config configs/internal/sbi_0p1c_real_split.json \
    --run-root "${run_root}" \
    --output-dir results/11D \
    --workers "${workers}" \
    --accept-source-drift "${source_drift}"

echo "Finish:   $(date -Is)"
