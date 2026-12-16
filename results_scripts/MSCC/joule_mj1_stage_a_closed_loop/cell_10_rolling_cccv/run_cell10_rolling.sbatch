#!/bin/bash
#SBATCH --job-name=cell10_roll
#SBATCH --partition=CPUcompute
#SBATCH --exclude=c8
#SBATCH --cpus-per-task=2
#SBATCH --array=0-2%3
#SBATCH --output=/home/zxsun/BetaBattery/slurm_logs/%x-%A_%a.out
#SBATCH --error=/home/zxsun/BetaBattery/slurm_logs/%x-%A_%a.err

set -euo pipefail
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTHONPATH=src:.
export BETABATTERY_DATA_DIR=/home/zxsun/BetaBattery/data
export BETABATTERY_RESULTS_DIR=/home/zxsun/BetaBattery/results

MANIFEST="/home/zxsun/BetaBattery/results/MSCC/joule_mj1_stage_a_closed_loop/cell_10_rolling_cccv/manifest.json"
MODEL_11D="/home/zxsun/BetaBattery/worktrees/stage_a_closed_loop/model/11D/joule_mj1_stage_a_m1_conditional_11d_r1r2"
SURR="/home/zxsun/BetaBattery/results/MSCC/joule_mj1_cccv_stage_a_uniform_native/stage_a_m1/conditional_11d_r1r2/surrogate_train9/train9_q25_local_phys_mmse_cell_equal.joblib"
M7D="/home/zxsun/BetaBattery/results/MSCC/joule_mj1_stage_a_closed_loop/seven_d_loo_models_7db/cell_10"

cd /home/zxsun/BetaBattery/worktrees/stage_a_closed_loop
read -r RPT END CKPT OUT < <(
  /home/zxsun/miniconda3/envs/pp/bin/python - "$MANIFEST" "$SLURM_ARRAY_TASK_ID" <<'PY'
import json, sys
t = json.loads(open(sys.argv[1]).read())["tasks"][int(sys.argv[2])]
print(t["start_rpt"], t["end_rpt"], t["checkpoint_path"], t["output_dir"])
PY
)

/home/zxsun/miniconda3/envs/pp/bin/python scripts/joule_mj1_cccv_interval.py \
  --cell-id 10 \
  --start-rpt "$RPT" \
  --end-rpt "$END" \
  --max-cycles 100 \
  --collect-m2-probes \
  --full-two-mode-rpt \
  --checkpoint-path "$CKPT" \
  --seven-d-mode cccv_model \
  --seven-d-model-dir "$M7D" \
  --eleven-d-mode conditional_sbi \
  --eleven-d-selection capacity_anchored \
  --eleven-d-count 1024 \
  --eleven-d-seed 0 \
  --model-dir "$MODEL_11D" \
  --capacity-surrogate "$SURR" \
  --output-dir "$OUT"
