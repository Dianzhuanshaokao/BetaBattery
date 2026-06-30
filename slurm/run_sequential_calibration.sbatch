#!/bin/bash
#SBATCH --job-name=beta-sbi-expanded
#SBATCH --partition=GPUcompute
#SBATCH -w c1
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --output=/home/zxsun/BetaBattery/logs/%x-%j.out
#SBATCH --error=/home/zxsun/BetaBattery/logs/%x-%j.err

# Load modules
module load gnu9
module load cuda/11.5

# Load conda and activate environment
source /home/zxsun/miniconda3/etc/profile.d/conda.sh
conda activate pp

# Change directory and set PYTHONPATH
cd /home/zxsun/BetaBattery
export PYTHONPATH=src

# Prevent NumPy and CasADi from oversubscribing CPU cores
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

# Run Sequential SBI calibration
# Runs iteration-by-iteration over RPT checkpoints, accumulating features
python src/calibration/run_sequential_calibration.py \
    --simulations 1000 \
    --jobs 32 \
    --data-root /home/zxsun/BetaBattery/data/Oxford_Kokam/cleaned \
    --folders "40T_DriveCycle_Oxford_Kokam_cell_1" \
    --max-checkpoints 3 \
    --force-fresh
