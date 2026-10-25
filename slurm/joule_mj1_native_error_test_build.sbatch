#!/usr/bin/env bash
#SBATCH --job-name=mj1_native_build
#SBATCH --partition=CPUcompute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=0
#SBATCH --time=04:00:00
#SBATCH --no-requeue
#SBATCH --output=slurm_logs/%x-%j.out
#SBATCH --error=slurm_logs/%x-%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
mkdir -p slurm_logs
if command -v module >/dev/null 2>&1; then
    module purge
    module load gnu9/9.3.0
    module load Miniforge/3
    module load mkl/2020.4
fi
export PYTHONPATH=src:.
export CMAKE_BUILD_PARALLEL_LEVEL=4
export CC="$(command -v gcc)"
export CXX="$(command -v g++)"
export FC="$(command -v gfortran)"
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

if [[ $# -ne 2 ]]; then
    echo "usage: sbatch slurm/joule_mj1_native_error_test_build.sbatch CONFIG OUTPUT_ROOT" >&2
    exit 2
fi

output_dir="$2/${SLURM_JOB_ID}"

tool_root="${BETABATTERY_NATIVE_TOOLS:-scratch/native_error_test_tools}"
"${BETABATTERY_PYTHON:-$HOME/miniconda3/envs/pp/bin/python}" -u scripts/joule_mj1_native_error_test_build.py \
    --config "$1" --output-dir "$output_dir" \
    --pybammsolvers-root "$tool_root/sources/pybammsolvers" \
    --sundials-root "$tool_root/sources/sundials" \
    --suitesparse-root "$tool_root/sources/suitesparse" \
    --cmake "$tool_root/cmake/cmake/data/bin/cmake" \
    --ninja "$tool_root/ninja/ninja/data/bin/ninja" \
    --pybind11-dir "$tool_root/pybind11/pybind11/share/cmake/pybind11"
