#!/usr/bin/env bash
#SBATCH --job-name=wave7_7a_knee_horizon
#SBATCH --partition=CPUcompute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=06:00:00
#SBATCH --no-requeue
#SBATCH --output=slurm_logs/%x-%j.out
#SBATCH --error=slurm_logs/%x-%j.err

set -euo pipefail
code_root="/home/zxsun/BetaBattery"
cd "${code_root}"
mkdir -p slurm_logs && test -d slurm_logs

export PYTHONPATH="${code_root}/src:${code_root}"
export BETABATTERY_DATA_DIR="${code_root}/data"
export BETABATTERY_RESULTS_DIR="${code_root}/results"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python_bin="${BETABATTERY_PYTHON:-${HOME}/miniconda3/envs/pp/bin/python}"

echo "Host: $(hostname)  Job: ${SLURM_JOB_ID}  CPUs: ${SLURM_CPUS_PER_TASK}"
exec "${python_bin}" "${code_root}/results/CCCV/stage_a_wave7/stage1_knee_horizon_study/run_study.py" \
    --parts 1,2,3,4 \
    --out "${code_root}/results/CCCV/stage_a_wave7/stage1_knee_horizon_study/study_report.json"
