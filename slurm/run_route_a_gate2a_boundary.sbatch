#!/usr/bin/env bash
#SBATCH --job-name=route_a_gate2a
#SBATCH --partition=CPUcompute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=0
#SBATCH --exclude=c[8,10-11]
#SBATCH --time=06:00:00
#SBATCH --output=slurm_logs/%x-%j.out
#SBATCH --error=slurm_logs/%x-%j.err

mkdir -p slurm_logs results/transition_data
set -euo pipefail

if command -v module &>/dev/null; then
    module purge 2>/dev/null || true
    module load gnu9
    module load Miniforge/3
fi

cd /home/zxsun/BetaBattery
export PYTHONPATH="src:."
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"

# Use the project environment explicitly.  On compute nodes the Miniforge
# module's default interpreter is intentionally bare, while this environment
# contains the tested PyBaMM/numpy stack used by the existing Stage F jobs.
PYTHON_BIN="/home/zxsun/miniconda3/envs/pp/bin/python"
if [ ! -x "${PYTHON_BIN}" ]; then
    source /home/zxsun/miniconda3/etc/profile.d/conda.sh
    conda activate pp
    PYTHON_BIN="$(command -v python)"
fi

"${PYTHON_BIN}" scripts/run_boundary_discovery.py \
    --jobs "${SLURM_CPUS_PER_TASK:-4}" \
    --output results/transition_data/route_a_gate2a_boundary.npz \
    --manifest results/transition_data/route_a_gate2a_boundary_manifest.json
