#!/bin/bash
#SBATCH --job-name=single-comparison
#SBATCH --partition=CPUcompute
#SBATCH -w c9
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=0
#SBATCH --time=01:00:00
#SBATCH --output=/home/zxsun/BetaBattery/logs/%x-%j.out
#SBATCH --error=/home/zxsun/BetaBattery/logs/%x-%j.err

# Load conda and activate environment
source /home/zxsun/miniconda3/etc/profile.d/conda.sh
conda activate pp

# Change directory and set PYTHONPATH
cd /home/zxsun/BetaBattery
export PYTHONPATH=src
export PYTHONUNBUFFERED=1
mkdir -p logs results

# Run simulation and comparison with passed arguments
python -u src/calibration/run_single_comparison.py "$@"
