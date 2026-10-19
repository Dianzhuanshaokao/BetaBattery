#!/usr/bin/env bash
#SBATCH --job-name=mj1_7d_m102
#SBATCH --partition=CPUcompute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=0
#SBATCH --time=24:00:00
#SBATCH --output=slurm_logs/%x-%j.out
#SBATCH --error=slurm_logs/%x-%j.err

set -euo pipefail
mkdir -p slurm_logs

if command -v module >/dev/null 2>&1; then
    module purge 2>/dev/null || true
    module load gnu9/9.3.0
    module load Miniforge/3
fi

cd /home/zxsun/BetaBattery
export PYTHONPATH=src:.
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"

"${BETABATTERY_PYTHON:-/home/zxsun/miniconda3/envs/pp/bin/python}" -u scripts/joule_mj1_7d_continue.py \
    --from-run results/degradation_priors/cell_1_pilot/solver_precision \
    --cycle 102 \
    --config configs/joule_mj1_7d_solver_precision.json \
    --output-dir results/degradation_priors/cell_1_pilot/m102_state_handoff \
    --project-near-zero-plating \
    --maximum-undershoot-mol-m3 1e-9 \
    --maximum-added-lithium-mol 1e-12
