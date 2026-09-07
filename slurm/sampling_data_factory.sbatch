#!/bin/bash
#SBATCH --job-name=p2d-data-factory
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
export PYTHONPATH=.:src

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

RESULT_DIR=/home/zxsun/BetaBattery/results/transition_data
mkdir -p "${RESULT_DIR}" /home/zxsun/BetaBattery/logs

N_SAMPLES=${N_SAMPLES:-1000}
JOBS=${JOBS:-64}
OUTPUT=${OUTPUT:-${RESULT_DIR}/transition_samples.npz}
USE_MOCK=${USE_MOCK:-0}
CAPACITY_AH=${CAPACITY_AH:-0.74}

MOCK_ARG=""
if [ "${USE_MOCK}" = "1" ]; then
    MOCK_ARG="--use-mock"
fi

echo "=== Stage B: P2D State Transition Data Factory Sampling ==="
echo "Node: ${SLURM_NODELIST}"
echo "Samples: ${N_SAMPLES}"
echo "Workers: ${JOBS}"
echo "Output: ${OUTPUT}"
echo "Use mock: ${USE_MOCK}"

python src/degradation/data_factory.py \
    --n-samples "${N_SAMPLES}" \
    --jobs "${JOBS}" \
    --output "${OUTPUT}" \
    --capacity-ah "${CAPACITY_AH}" \
    ${MOCK_ARG}

echo "=== Sampling complete ==="
