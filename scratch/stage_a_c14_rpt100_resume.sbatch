#!/usr/bin/env bash
#SBATCH --job-name=eng-gate-c14-resume
#SBATCH --partition=CPUcompute
#SBATCH --exclude=c8
#SBATCH --array=0-1
#SBATCH --cpus-per-task=2
#SBATCH --time=06:00:00
set -euo pipefail

source_root="$1"
output_root="$2"
python="$3"
zero_pool_prefix="${4:-}"
: "${BETABATTERY_DATA_DIR:?set the main-checkout data directory}"
: "${BETABATTERY_RESULTS_DIR:?set the main-checkout results directory}"
export PYTHONPATH=src:. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

case "${SLURM_ARRAY_TASK_ID:?missing array index}" in
    0) alpha=0.0; arm=alpha0_baseline ;;
    1) alpha=0.10; arm=coupled_a0p10_tf4_ts20 ;;
    *) exit 2 ;;
esac

prefix_args=()
if [[ "$alpha" == 0.0 && -n "$zero_pool_prefix" ]]; then
    prefix_args=(--reuse-zero-pool-prefix "$zero_pool_prefix")
fi

exec "$python" scripts/joule_mj1_cccv_coupled_chain.py eng-gate-c14 \
    --cell-id 14 --end-cycle 300 --alpha "$alpha" --tau-f-h 4.0 --tau-s-h 20.0 \
    --resume-rpt100-summary "$source_root/$arm/chain_summary.json" \
    --output-dir "$output_root/$arm" "${prefix_args[@]}"
