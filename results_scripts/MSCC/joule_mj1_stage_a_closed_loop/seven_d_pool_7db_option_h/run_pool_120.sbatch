#!/bin/bash
#SBATCH --job-name=cccv_7db_pool120
#SBATCH --partition=CPUcompute
#SBATCH --cpus-per-task=1
#SBATCH --array=0-119%120
#SBATCH --output=/home/zxsun/BetaBattery/slurm_logs/%x-%A_%a.out
#SBATCH --error=/home/zxsun/BetaBattery/slurm_logs/%x-%A_%a.err

set -euo pipefail
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTHONPATH=src:.
export BETABATTERY_DATA_DIR=/home/zxsun/BetaBattery/data
export BETABATTERY_RESULTS_DIR=/home/zxsun/BetaBattery/results

MANIFEST="/home/zxsun/BetaBattery/results/MSCC/joule_mj1_stage_a_closed_loop/seven_d_pool_7db_option_h/pool_120_manifest.json"
MODEL_DIR="/home/zxsun/BetaBattery/worktrees/stage_a_closed_loop/model/11D/joule_mj1_stage_a_m1_conditional_11d_r1r2"
SURR="/home/zxsun/BetaBattery/results/MSCC/joule_mj1_cccv_stage_a_uniform_native/stage_a_m1/conditional_11d_r1r2/surrogate_train9/train9_q25_local_phys_mmse_cell_equal.joblib"

cd /home/zxsun/BetaBattery/worktrees/stage_a_closed_loop
read -r CID RPT END CKPT OUT V0 V1 V2 V3 V4 V5 V6 < <(
  /home/zxsun/miniconda3/envs/pp/bin/python - "$MANIFEST" "$SLURM_ARRAY_TASK_ID" <<'PY'
import json, sys
t = json.loads(open(sys.argv[1]).read())[int(sys.argv[2])]
vals = " ".join(repr(float(x)) for x in t["seven_d_log10"])
print(t["cell_id"], t["start_rpt"], t["end_rpt"], t["checkpoint_path"], t["output_dir"], vals)
PY
)

/home/zxsun/miniconda3/envs/pp/bin/python scripts/joule_mj1_cccv_interval.py \
  --cell-id "$CID" \
  --start-rpt "$RPT" \
  --end-rpt "$END" \
  --max-cycles 100 \
  --full-two-mode-rpt \
  --checkpoint-path "$CKPT" \
  --seven-d-mode explicit \
  --seven-d-values "$V0" "$V1" "$V2" "$V3" "$V4" "$V5" "$V6" \
  --eleven-d-mode conditional_sbi \
  --eleven-d-selection capacity_anchored \
  --eleven-d-count 1024 \
  --eleven-d-seed 0 \
  --model-dir "$MODEL_DIR" \
  --capacity-surrogate "$SURR" \
  --output-dir "$OUT"
