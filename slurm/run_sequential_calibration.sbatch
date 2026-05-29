#!/bin/bash
#SBATCH --job-name=beta-sequential-calibration
#SBATCH --partition=CPUcompute
#SBATCH -w c11
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --output=/home/zxsun/BetaBattery/logs/%x-%j.out
#SBATCH --error=/home/zxsun/BetaBattery/logs/%x-%j.err

# Load conda and activate environment
source /home/zxsun/miniconda3/etc/profile.d/conda.sh
conda activate pp

# Change directory and set PYTHONPATH
cd /home/zxsun/BetaBattery
export PYTHONPATH=src

# Run Sequential SBI calibration
# Runs iteration-by-iteration over RPT checkpoints, accumulating features
python src/calibration/run_sequential_calibration.py \
    --simulations 200 \
    --jobs 32 \
    --folders "25T_1C_Expt2_C_cell_C" \
    --force-fresh \
    --max-checkpoints 3


