#!/usr/bin/env bash
#SBATCH --job-name=mj1_porosity_audit
#SBATCH --partition=CPUcompute
#SBATCH --nodelist=c10
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=0
#SBATCH --time=01:00:00
#SBATCH --no-requeue
#SBATCH --output=slurm_logs/%x-%j.out
#SBATCH --error=slurm_logs/%x-%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
mkdir -p slurm_logs

if command -v module >/dev/null 2>&1; then
    module purge 2>/dev/null || true
    module load gnu9/9.3.0
    module load Miniforge/3
fi

export PYTHONPATH=src:.
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"

if [[ $# -ne 2 && $# -ne 3 ]]; then
    echo "usage: sbatch slurm/joule_mj1_7d_porosity_audit.sbatch CONFIG OUTPUT_PARENT [graph|initial]" >&2
    exit 2
fi
if [[ ! "${SLURM_JOB_ID:-}" =~ ^[0-9]+$ ]]; then
    echo "material-porosity audit requires a numeric SLURM_JOB_ID" >&2
    exit 2
fi

mode="${3:-graph}"
case "$mode" in
    graph)
        audit_mode="--material-porosity-graph-audit"
        ;;
    initial)
        audit_mode="--material-porosity-initial-audit"
        ;;
    *)
        echo "unsupported material-porosity audit mode: $mode" >&2
        exit 2
        ;;
esac

"${BETABATTERY_PYTHON:-/home/zxsun/miniconda3/envs/pp/bin/python}" -u \
    scripts/joule_mj1_7d_rpt_pilot.py \
    "$audit_mode" \
    --config "$1" \
    --output-dir "$2/$SLURM_JOB_ID"
