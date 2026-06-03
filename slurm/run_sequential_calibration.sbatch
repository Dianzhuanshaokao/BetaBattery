#!/bin/bash
#SBATCH --job-name=beta-sequential-calibration
#SBATCH --partition=GPUcompute
#SBATCH -w c1
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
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
    --folders "25T_1C_Expt5_StandardCycle_cell_D" \
    --force-fresh \
    --max-checkpoints 3

# Generate predictive check comparison plots
python src/calibration/plot_predictive_check.py \
    --max-checkpoints 3 \
    --cell-folder "25T_1C_Expt5_StandardCycle_cell_D"


