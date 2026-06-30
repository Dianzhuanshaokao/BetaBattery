#!/bin/bash
#SBATCH --job-name=visualize-shard
#SBATCH --partition=CPUcompute
#SBATCH -w c10
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=0
#SBATCH --time=0
#SBATCH --array=1-42%42
#SBATCH --output=/home/zxsun/BetaBattery/logs/%x-%A_%a.out
#SBATCH --error=/home/zxsun/BetaBattery/logs/%x-%A_%a.err

set -euo pipefail

source /home/zxsun/miniconda3/etc/profile.d/conda.sh
conda activate pp

cd /home/zxsun/BetaBattery
export PYTHONPATH=src
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

RESULT_DIR=${RESULT_DIR:-/home/zxsun/BetaBattery/results/surrogate_calibration}
SHARD_PATH=${SHARD_PATH:-${RESULT_DIR}/sample_shards/shard_000.npz}
OUTPUT_DIR=${OUTPUT_DIR:-${RESULT_DIR}/visualizations}
CELL_FOLDER=${CELL_FOLDER:-40T_DriveCycle_Oxford_Kokam_cell_1}
N_CHECKPOINTS=${N_CHECKPOINTS:-77}
SAMPLE_INDEX=$((SLURM_ARRAY_TASK_ID - 1))

export MPLCONFIGDIR="/home/zxsun/.cache/codex-tmp/matplotlib-visualize-${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
mkdir -p "${OUTPUT_DIR}" "${MPLCONFIGDIR}" /home/zxsun/BetaBattery/logs

echo "SLURM_JOB_ID=${SLURM_JOB_ID}"
echo "SLURM_ARRAY_JOB_ID=${SLURM_ARRAY_JOB_ID}"
echo "SLURM_ARRAY_TASK_ID=${SLURM_ARRAY_TASK_ID}"
echo "SHARD_PATH=${SHARD_PATH}"
echo "SAMPLE_INDEX=${SAMPLE_INDEX}"

python -u src/calibration/visualize_sampling_shard.py \
  --shard "${SHARD_PATH}" \
  --sample-index "${SAMPLE_INDEX}" \
  --output-dir "${OUTPUT_DIR}" \
  --cell-folder "${CELL_FOLDER}" \
  --n-checkpoints "${N_CHECKPOINTS}"
