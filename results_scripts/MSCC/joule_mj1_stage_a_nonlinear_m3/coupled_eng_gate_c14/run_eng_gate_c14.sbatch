#!/usr/bin/env bash
#SBATCH --job-name=eng-gate-c14
#SBATCH --partition=CPUcompute
#SBATCH --exclude=c8
#SBATCH --array=0-1
#SBATCH --cpus-per-task=2
#SBATCH --time=06:00:00
#SBATCH --output=/home/zxsun/BetaBattery/results/MSCC/joule_mj1_stage_a_nonlinear_m3/coupled_eng_gate_c14/slurm_logs/%A_%a.out
#SBATCH --error=/home/zxsun/BetaBattery/results/MSCC/joule_mj1_stage_a_nonlinear_m3/coupled_eng_gate_c14/slurm_logs/%A_%a.err
set -euo pipefail

WORKTREE=/home/zxsun/BetaBattery/worktrees/stage_a_nonlinear_m3
BASE=/home/zxsun/BetaBattery/results/MSCC/joule_mj1_stage_a_nonlinear_m3/coupled_eng_gate_c14
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export BETABATTERY_DATA_DIR=/home/zxsun/BetaBattery/data
export BETABATTERY_RESULTS_DIR=/home/zxsun/BetaBattery/results
export PYTHONPATH=src:.
cd "$WORKTREE"

case "$SLURM_ARRAY_TASK_ID" in
    0)
        alpha=0.0
        output_dir="$BASE/alpha0_baseline"
        ;;
    1)
        alpha=0.10
        output_dir="$BASE/coupled_a0p10_tf4_ts20"
        ;;
    *)
        echo "unexpected array index: $SLURM_ARRAY_TASK_ID" >&2
        exit 2
        ;;
esac
mkdir -p "$output_dir"
exec /home/zxsun/miniconda3/envs/pp/bin/python scripts/joule_mj1_cccv_coupled_chain.py eng-gate-c14 \
    --cell-id 14 --end-cycle 300 --alpha "$alpha" --tau-f-h 4.0 --tau-s-h 20.0 \
    --output-dir "$output_dir"
