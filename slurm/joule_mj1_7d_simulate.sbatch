#!/usr/bin/env bash
#SBATCH --job-name=mj1_7d_candidates
#SBATCH --partition=CPUcompute
#SBATCH --nodelist=c9
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=24:00:00
#SBATCH --no-requeue
#SBATCH --output=slurm_logs/%x-%j.out
#SBATCH --error=slurm_logs/%x-%j.err

# After separate approval, the IC diagnostic proposal uses
# sbatch --nodelist=c5 slurm/joule_mj1_7d_simulate.sbatch --ic-step-context.
# The header above retains c9 for the historical candidate modes.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?submit from the BetaBattery project root}"
mkdir -p slurm_logs

export PYTHONPATH=src:.
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export MKL_NUM_THREADS=4

python_bin="${BETABATTERY_PYTHON:-/home/zxsun/miniconda3/envs/pp/bin/python}"
diagnostic_args=()
output_dir="/data/lab/simulation/BetaBattery/joule_mj1_7d_simulation/${SLURM_JOB_ID}"
if (($# == 1)) && [[ "$1" == "--rpt-batch-diagnostic" ]]; then
    diagnostic_args=(--rpt-batch-diagnostic)
    output_dir="/data/lab/simulation/BetaBattery/joule_mj1_7d_rpt_batch_diagnostic/${SLURM_JOB_ID}"
elif (($# == 1)) && [[ "$1" == "--candidate-trajectory-verification" ]]; then
    diagnostic_args=(--candidate-trajectory-verification)
    output_dir="/data/lab/simulation/BetaBattery/joule_mj1_7d_candidate_trajectory_verification/${SLURM_JOB_ID}"
elif (($# == 1)) && [[ "$1" == "--ic-step-context" ]]; then
    diagnostic_args=(--ic-step-context)
    output_dir="/data/lab/simulation/BetaBattery/joule_mj1_7d_ic_step_context/${SLURM_JOB_ID}"
elif (($# != 0)); then
    echo "usage: $0 [--rpt-batch-diagnostic|--candidate-trajectory-verification|--ic-step-context]" >&2
    exit 2
fi

"${python_bin}" -u scripts/joule_mj1_7d_simulate.py \
    --config configs/joule_mj1_7d_simulation.json \
    --output-dir "${output_dir}" \
    --data-root "${BETABATTERY_DATA_DIR:-data}" \
    --results-root "${BETABATTERY_RESULTS_DIR:-results}" \
    "${diagnostic_args[@]}"
