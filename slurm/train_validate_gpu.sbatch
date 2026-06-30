#!/bin/bash
#SBATCH --job-name=beta-train-validate
#SBATCH --partition=GPUcompute
#SBATCH -w c1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=32
#SBATCH --output=/home/zxsun/BetaBattery/logs/%x-%j.out
#SBATCH --error=/home/zxsun/BetaBattery/logs/%x-%j.err

module load gnu9
module load cuda/11.5

source /home/zxsun/miniconda3/etc/profile.d/conda.sh
conda activate pp

cd /home/zxsun/BetaBattery
export PYTHONPATH=src

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export MPLCONFIGDIR=/home/zxsun/.cache/codex-tmp/matplotlib-slurm

RESULT_DIR=/home/zxsun/BetaBattery/results/surrogate_calibration
SHARD_DIR=${RESULT_DIR}/sample_shards
mkdir -p "${RESULT_DIR}" "${SHARD_DIR}" /home/zxsun/BetaBattery/logs

JOBS=${JOBS:-32}
EPOCHS=${EPOCHS:-800}
INVERSE_STEPS=${INVERSE_STEPS:-1500}
FOLDERS=${FOLDERS:-40T_DriveCycle_Oxford_Kokam_cell_1}
MAX_CHECKPOINTS=${MAX_CHECKPOINTS:-all}
SOLVER=${SOLVER:-idaklu}

echo "=== Training surrogate and running inverse validation on GPU node ==="
echo "Loading sample shards from ${SHARD_DIR}"
echo "Using checkpoints: ${MAX_CHECKPOINTS}"
echo "Using solver: ${SOLVER}"

python src/calibration/run_surrogate_calibration.py \
  --mode train-validate \
  --data-root /home/zxsun/BetaBattery/data/Oxford_Kokam/cleaned \
  --folders "${FOLDERS}" \
  --max-checkpoints "${MAX_CHECKPOINTS}" \
  --jobs "${JOBS}" \
  --epochs "${EPOCHS}" \
  --inverse-steps "${INVERSE_STEPS}" \
  --sample-output-dir "${SHARD_DIR}" \
  --output-dir "${RESULT_DIR}" \
  --device auto \
  --multi-gpu \
  --solver-preference "${SOLVER}"
