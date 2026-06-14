#!/bin/bash
#SBATCH --job-name=single-comparison
#SBATCH --partition=CPUcompute
#SBATCH -w c9
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=0
#SBATCH --time=0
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

echo "SLURM_JOB_ID=${SLURM_JOB_ID:-unknown}"
echo "SLURM_SUBMIT_LINE=${SLURM_SUBMIT_LINE:-unknown}"
echo "Received $# script argument(s)."
arg_index=0
for arg in "$@"; do
    echo "  argv[$arg_index]=$arg"
    arg_index=$((arg_index + 1))
done

if [[ "${1:-}" == "--" ]]; then
    echo "Dropping leading sbatch argument separator '--'."
    shift
fi

DEFAULT_ARGS=(
    --output-plot results/simulation_comparison_5coupled_cutoff_skip_empty.png
    --sei_lithium_diffusivity -18.0083309926
    --inner_outer_sei_partial_molar_volume -4.2823294970
    --sei_growth_activation_energy 5000
    --dead_lithium_decay_constant -7
    --plating_rate_constant -10
    --positive_lam_rate -17.5257837359
    --negative_lam_rate -8.54668165995
    --negative_cracking_rate_factor -24.2765443270
    --negative_electrode_diffusivity_activation_energy 20000
)

if [[ "$#" -gt 0 ]]; then
    RUN_ARGS=("$@")
    echo "Using CLI-provided run arguments."
else
    RUN_ARGS=("${DEFAULT_ARGS[@]}")
    echo "Using embedded 5 coupled run arguments."
fi

echo "Python argument list:"
arg_index=0
for arg in "${RUN_ARGS[@]}"; do
    echo "  py_argv[$arg_index]=$arg"
    arg_index=$((arg_index + 1))
done

# Run simulation and comparison with passed arguments
python -u src/calibration/run_single_comparison.py "${RUN_ARGS[@]}"
