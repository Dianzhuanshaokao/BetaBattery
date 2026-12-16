#!/bin/bash
#SBATCH --job-name=w7_v7_dev15_b0fix
#SBATCH --partition=CPUcompute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --array=0-14%15
#SBATCH --time=24:00:00
#SBATCH --no-requeue
#SBATCH --output=/home/zxsun/BetaBattery/slurm_logs/%x-%A_%a.out
#SBATCH --error=/home/zxsun/BetaBattery/slurm_logs/%x-%A_%a.err

set -euo pipefail
code_root="/home/zxsun/.t3/worktrees/BetaBattery/t3-a5d4e3a2-a202b8c846849347"
cd "${code_root}"
export PYTHONPATH="${code_root}/src:${code_root}"
export BETABATTERY_DATA_DIR="/home/zxsun/BetaBattery/data"
export BETABATTERY_RESULTS_DIR="/home/zxsun/BetaBattery/results"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python_bin="${HOME}/miniconda3/envs/pp/bin/python"

MANIFEST="/home/zxsun/BetaBattery/results/CCCV/stage_a_wave7/dev15_dual_k20_k50_b0fix/wave7_dev15_b0fix_manifest.json"
MODEL_11D="/home/zxsun/BetaBattery/model/11D/joule_mj1_stage_a_m1_conditional_11d_r1r2"
SURR="/home/zxsun/BetaBattery/results/MSCC/joule_mj1_cccv_stage_a_uniform_native/stage_a_m1/conditional_11d_r1r2/surrogate_train9/train9_q25_local_phys_mmse_cell_equal.joblib"

read -r CID RPT END CKPT M7D OUT < <(
  "${python_bin}" - "$MANIFEST" "$SLURM_ARRAY_TASK_ID" <<'PY'
import json, sys
t = json.loads(open(sys.argv[1]).read())["tasks"][int(sys.argv[2])]
print(t["cell_id"], t["start_rpt"], t["end_rpt"], t["checkpoint_path"], t["seven_d_model_dir"], t["output_dir"])
PY
)

echo "Host: $(hostname)  Job: ${SLURM_JOB_ID}  ArrayTask: ${SLURM_ARRAY_TASK_ID}  cell=${CID} start=${RPT}"

exec "${python_bin}" scripts/joule_mj1_cccv_interval.py \
  --cell-id "$CID" \
  --start-rpt "$RPT" \
  --end-rpt "$END" \
  --max-cycles 100 \
  --collect-m2-probes \
  --full-two-mode-rpt \
  --checkpoint-path "$CKPT" \
  --seven-d-mode cccv_model \
  --seven-d-model-dir "$M7D" \
  --online-assimilation-schedule 20,50 \
  --allow-extended-7d-prior \
  --eleven-d-mode conditional_sbi \
  --eleven-d-selection capacity_anchored \
  --eleven-d-count 1024 \
  --eleven-d-seed 0 \
  --model-dir "$MODEL_11D" \
  --capacity-surrogate "$SURR" \
  --output-dir "$OUT"
