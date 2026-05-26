#!/bin/bash
#SBATCH --job-name=beta-sbi-calibration
#SBATCH --partition=CPUcompute
#SBATCH -w c11
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=10
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=/home/zxsun/BetaBattery/logs/%x-%j.out
#SBATCH --error=/home/zxsun/BetaBattery/logs/%x-%j.err

# Load conda and activate environment
source /home/zxsun/miniconda3/etc/profile.d/conda.sh
conda activate pp

# Change directory and set PYTHONPATH
cd /home/zxsun/BetaBattery
export PYTHONPATH=src

# Run SBI calibration
# Defaults: 500 simulations, saved to results/calibrated_parameters.json
python src/calibration/run_sbi_calibration.py \
    --summary data/experimental_summary_sample.csv \
    --traces data/experimental_traces_sample.csv \
    --output results/calibrated_parameters.json \
    --simulations 500 \
    --jobs 10
