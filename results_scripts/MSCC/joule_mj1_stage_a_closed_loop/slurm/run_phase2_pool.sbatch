#!/usr/bin/env bash
#SBATCH --job-name=stage_a_p2_7d_pool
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
MANIFEST_JSON="/home/zxsun/BetaBattery/results/MSCC/joule_mj1_stage_a_closed_loop/slurm/phase2_690_manifest.json"
POOL_ROOT="/home/zxsun/BetaBattery/results/MSCC/joule_mj1_stage_a_closed_loop/seven_d_pool"

cd "$WORKTREE"
export PYTHONPATH="src:."
export BETABATTERY_DATA_DIR="$DATA_DIR"
export BETABATTERY_RESULTS_DIR="$RESULTS_DIR"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

read -r GROUP CELL_ID START_RPT END_RPT CAND_IDX CKPT_PATH V0 V1 V2 V3 V4 V5 V6 < <("$PYTHON" - "$MANIFEST_JSON" "$SLURM_ARRAY_TASK_ID" <<'PY'
import json, sys
row = json.loads(open(sys.argv[1], encoding="utf-8").read())["rows"][int(sys.argv[2])]
vals = " ".join(repr(float(v)) for v in row["seven_d_log10"])
print(row["group"], row["cell_id"], row["start_rpt"], row["end_rpt"], row["candidate_index"], row["checkpoint"], vals)
PY
)

OUT_DIR="${POOL_ROOT}/${GROUP}_cell_${CELL_ID}_rpt_${START_RPT}_cand_${CAND_IDX}"
echo "Phase 2B 7D pool task ${SLURM_ARRAY_TASK_ID}: ${GROUP} cell=${CELL_ID} rpt=${START_RPT}->${END_RPT} cand=${CAND_IDX}"

"$PYTHON" scripts/joule_mj1_cccv_interval.py \
  --cell-id "$CELL_ID" \
  --start-rpt "$START_RPT" \
  --end-rpt "$END_RPT" \
  --max-cycles 100 \
  --probe-every 100 \
  --full-two-mode-rpt \
  --checkpoint-path "$CKPT_PATH" \
  --seven-d-mode explicit \
  --seven-d-log10 "$V0" "$V1" "$V2" "$V3" "$V4" "$V5" "$V6" \
  --eleven-d-mode conditional_sbi \
  --eleven-d-selection capacity_anchored \
  --eleven-d-count 256 \
  --eleven-d-seed 0 \
  --capacity-surrogate "$SURROGATE_PATH" \
  --model-dir "$MODEL_11D_DIR" \
  --data-dir "$DATA_DIR" \
  --results-dir "$RESULTS_DIR" \
  --output-dir "$OUT_DIR"
