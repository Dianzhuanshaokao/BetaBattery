#!/usr/bin/env bash
#SBATCH --job-name=stage_a_m1_anc
#SBATCH --partition=CPUcompute
#SBATCH --cpus-per-task=1
#SBATCH --time=02:00:00
#SBATCH --output=/home/zxsun/BetaBattery/slurm_logs/%x-%A_%a.out
#SBATCH --error=/home/zxsun/BetaBattery/slurm_logs/%x-%A_%a.err

set -euo pipefail

WORKTREE="/home/zxsun/BetaBattery/worktrees/stage_a_closed_loop"
PYTHON="/home/zxsun/miniconda3/envs/pp/bin/python"
DATA_DIR="/home/zxsun/BetaBattery/data"
RESULTS_DIR="/home/zxsun/BetaBattery/results"
MODEL_DIR="${MODEL_DIR:?MODEL_DIR must be set}"
SURROGATE_PATH="${SURROGATE_PATH:?SURROGATE_PATH must be set}"
TARGETS_JSON="${TARGETS_JSON:?TARGETS_JSON must be set}"
OUT_ROOT="${OUT_ROOT:?OUT_ROOT must be set}"

cd "$WORKTREE"
export PYTHONPATH="src:."
export BETABATTERY_DATA_DIR="$DATA_DIR"
export BETABATTERY_RESULTS_DIR="$RESULTS_DIR"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

read -r GROUP CELL_ID START_RPT END_RPT CKPT_PATH < <("$PYTHON" - "$TARGETS_JSON" "$SLURM_ARRAY_TASK_ID" <<'PY'
import json, sys
rows = json.loads(open(sys.argv[1], encoding="utf-8").read())
row = rows[int(sys.argv[2])]
print(row["group"], row["cell_id"], row["start_rpt"], row["end_rpt"], row["checkpoint"])
PY
)

OUT_DIR="${OUT_ROOT}/${GROUP}_cell_${CELL_ID}_rpt_${START_RPT}"
echo "Running M1 capacity_anchored replay: group=${GROUP} cell=${CELL_ID} rpt=${START_RPT}->${END_RPT} out=${OUT_DIR}"

"$PYTHON" scripts/joule_mj1_cccv_interval.py \
  --cell-id "$CELL_ID" \
  --start-rpt "$START_RPT" \
  --end-rpt "$END_RPT" \
  --max-cycles 1 \
  --m1-only \
  --checkpoint-path "$CKPT_PATH" \
  --seven-d-mode checkpoint \
  --eleven-d-mode conditional_sbi \
  --eleven-d-selection capacity_anchored \
  --eleven-d-count "${ELEVEN_D_COUNT:-256}" \
  --eleven-d-seed 0 \
  --capacity-surrogate "$SURROGATE_PATH" \
  --model-dir "$MODEL_DIR" \
  --data-dir "$DATA_DIR" \
  --results-dir "$RESULTS_DIR" \
  --output-dir "$OUT_DIR"
