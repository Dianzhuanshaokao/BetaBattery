#!/usr/bin/env bash
#SBATCH --job-name=stage_a_p3_closed
#SBATCH --partition=CPUcompute
#SBATCH --cpus-per-task=1
#SBATCH --time=06:00:00
#SBATCH --output=/home/zxsun/BetaBattery/slurm_logs/%x-%A_%a.out
#SBATCH --error=/home/zxsun/BetaBattery/slurm_logs/%x-%A_%a.err

set -euo pipefail

WORKTREE="/home/zxsun/BetaBattery/worktrees/stage_a_closed_loop"
PYTHON="/home/zxsun/miniconda3/envs/pp/bin/python"
DATA_DIR="/home/zxsun/BetaBattery/data"
RESULTS_DIR="/home/zxsun/BetaBattery/results"
MODEL_11D_DIR="${MODEL_11D_DIR:?MODEL_11D_DIR must be set}"
SURROGATE_PATH="${SURROGATE_PATH:?SURROGATE_PATH must be set}"
MANIFEST_JSON="/home/zxsun/BetaBattery/results/MSCC/joule_mj1_stage_a_closed_loop/slurm/phase3_12_manifest.json"
INTERVALS_ROOT="/home/zxsun/BetaBattery/results/MSCC/joule_mj1_stage_a_closed_loop/intervals"

cd "$WORKTREE"
export PYTHONPATH="src:."
export BETABATTERY_DATA_DIR="$DATA_DIR"
export BETABATTERY_RESULTS_DIR="$RESULTS_DIR"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

read -r GROUP CELL_ID START_RPT END_RPT CKPT_PATH SEVEN_D_DIR SCOPE < <("$PYTHON" - "$MANIFEST_JSON" "$SLURM_ARRAY_TASK_ID" <<'PY'
import json, sys
row = json.loads(open(sys.argv[1], encoding="utf-8").read())["rows"][int(sys.argv[2])]
print(row["group"], row["cell_id"], row["start_rpt"], row["end_rpt"], row["checkpoint"], row["seven_d_model_dir"], row["seven_d_model_scope"])
PY
)

OUT_DIR="${INTERVALS_ROOT}/${GROUP}_cell_${CELL_ID}_rpt_${START_RPT}"
echo "Phase 3 closed-loop task ${SLURM_ARRAY_TASK_ID}: ${GROUP} cell=${CELL_ID} rpt=${START_RPT}->${END_RPT} scope=${SCOPE}"

"$PYTHON" scripts/joule_mj1_cccv_interval.py \
  --cell-id "$CELL_ID" \
  --start-rpt "$START_RPT" \
  --end-rpt "$END_RPT" \
  --max-cycles 100 \
  --collect-m2-probes \
  --full-two-mode-rpt \
  --checkpoint-path "$CKPT_PATH" \
  --seven-d-mode cccv_model \
  --seven-d-model-dir "$SEVEN_D_DIR" \
  --eleven-d-mode conditional_sbi \
  --eleven-d-selection capacity_anchored \
  --eleven-d-count 256 \
  --eleven-d-seed 0 \
  --capacity-surrogate "$SURROGATE_PATH" \
  --model-dir "$MODEL_11D_DIR" \
  --data-dir "$DATA_DIR" \
  --results-dir "$RESULTS_DIR" \
  --output-dir "$OUT_DIR"
