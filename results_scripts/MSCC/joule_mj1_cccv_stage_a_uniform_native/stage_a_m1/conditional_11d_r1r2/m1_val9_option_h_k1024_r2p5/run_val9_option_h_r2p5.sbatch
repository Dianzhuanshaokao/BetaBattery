#!/bin/bash
#SBATCH --job-name=val9_opth_r2p5
#SBATCH --partition=CPUcompute
#SBATCH --cpus-per-task=2
#SBATCH --array=0-8%9
#SBATCH --output=/home/zxsun/BetaBattery/slurm_logs/%x-%A_%a.out
#SBATCH --error=/home/zxsun/BetaBattery/slurm_logs/%x-%A_%a.err

set -euo pipefail
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTHONPATH=src:.
export BETABATTERY_DATA_DIR=/home/zxsun/BetaBattery/data
export BETABATTERY_RESULTS_DIR=/home/zxsun/BetaBattery/results

CELLS=(14 14 14 29 29 29 79 79 79)
RPTS=(200 300 400 200 300 400 200 300 400)
IDX=${SLURM_ARRAY_TASK_ID}
CID=${CELLS[$IDX]}
RPT=${RPTS[$IDX]}
END=$((RPT + 100))

CKPT="/home/zxsun/BetaBattery/results/MSCC/joule_mj1_cccv_stage_a_uniform_native/stage_a_cccv_18cells/cell_${CID}/rpt_${RPT}/endpoint_full_charge/endpoint_checkpoint.json"
OUT="/home/zxsun/BetaBattery/results/MSCC/joule_mj1_cccv_stage_a_uniform_native/stage_a_m1/conditional_11d_r1r2/m1_val9_option_h_k1024_r2p5/dev12_val_cell_${CID}_rpt_${RPT}"
MODEL_DIR="/home/zxsun/BetaBattery/worktrees/stage_a_closed_loop/model/11D/joule_mj1_stage_a_m1_conditional_11d_r1r2"
SURR="/home/zxsun/BetaBattery/results/MSCC/joule_mj1_cccv_stage_a_uniform_native/stage_a_m1/conditional_11d_r1r2/surrogate_train9/train9_q25_local_phys_mmse_cell_equal.joblib"

cd /home/zxsun/BetaBattery/worktrees/stage_a_closed_loop
/home/zxsun/miniconda3/envs/pp/bin/python scripts/joule_mj1_cccv_interval.py \
  --cell-id "$CID" \
  --start-rpt "$RPT" \
  --end-rpt "$END" \
  --max-cycles 1 \
  --checkpoint-path "$CKPT" \
  --seven-d-mode checkpoint \
  --eleven-d-mode conditional_sbi \
  --eleven-d-selection capacity_anchored \
  --eleven-d-count 1024 \
  --eleven-d-seed 0 \
  --model-dir "$MODEL_DIR" \
  --capacity-surrogate "$SURR" \
  --m1-only \
  --output-dir "$OUT"
