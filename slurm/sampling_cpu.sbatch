#!/bin/bash
#SBATCH --job-name=beta-sampling
#SBATCH --partition=CPUcompute
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=64
#SBATCH --exclusive
#SBATCH --output=/home/zxsun/BetaBattery/logs/%x-%j.out
#SBATCH --error=/home/zxsun/BetaBattery/logs/%x-%j.err

module load gnu9

source /home/zxsun/miniconda3/etc/profile.d/conda.sh
conda activate pp

cd /home/zxsun/BetaBattery
export PYTHONPATH=src

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

RESULT_DIR=/home/zxsun/BetaBattery/results/surrogate_calibration
SHARD_DIR=${RESULT_DIR}/sample_shards
mkdir -p "${RESULT_DIR}" "${SHARD_DIR}" /home/zxsun/BetaBattery/logs

SIMULATIONS=${SIMULATIONS:-1000}
JOBS=${JOBS:-64}
FOLDERS=${FOLDERS:-40T_DriveCycle_Oxford_Kokam_cell_1}
MAX_CHECKPOINTS=${MAX_CHECKPOINTS:-all}
SOLVER=${SOLVER:-idaklu}
SHARD_INDEX=${SHARD_INDEX:-0}
SHARD_COUNT=${SHARD_COUNT:-1}
PROPOSAL_FROM_EXISTING=${PROPOSAL_FROM_EXISTING:-0}
PROPOSAL_Q_LOW=${PROPOSAL_Q_LOW:-0.05}
PROPOSAL_Q_HIGH=${PROPOSAL_Q_HIGH:-0.95}
PROPOSAL_MARGIN=${PROPOSAL_MARGIN:-0.25}
export MPLCONFIGDIR=/home/zxsun/.cache/codex-tmp/matplotlib-slurm-${SHARD_INDEX}

echo "=== CPU surrogate sampling shard $((SHARD_INDEX + 1))/${SHARD_COUNT} on ${SLURM_NODELIST} ==="
echo "Workers: ${JOBS}"
echo "Using checkpoints: ${MAX_CHECKPOINTS}"
echo "Using solver: ${SOLVER}"
echo "Proposal from existing: ${PROPOSAL_FROM_EXISTING}"

PROPOSAL_ARGS=()
if [ "${PROPOSAL_FROM_EXISTING}" = "1" ]; then
  PROPOSAL_ARGS=(
    --proposal-from-existing
    --proposal-q-low "${PROPOSAL_Q_LOW}"
    --proposal-q-high "${PROPOSAL_Q_HIGH}"
    --proposal-margin "${PROPOSAL_MARGIN}"
  )
fi

python src/calibration/run_surrogate_calibration.py \
  --mode sample \
  --data-root /home/zxsun/BetaBattery/data/Oxford_Kokam/cleaned \
  --folders "${FOLDERS}" \
  --max-checkpoints "${MAX_CHECKPOINTS}" \
  --simulations "${SIMULATIONS}" \
  --jobs "${JOBS}" \
  --sample-output-dir "${SHARD_DIR}" \
  --sample-shard-index "${SHARD_INDEX}" \
  --sample-shards "${SHARD_COUNT}" \
  --output-dir "${RESULT_DIR}" \
  --solver-preference "${SOLVER}" \
  "${PROPOSAL_ARGS[@]}"

python src/calibration/surrogate_result_index.py --result-dir "${RESULT_DIR}"
