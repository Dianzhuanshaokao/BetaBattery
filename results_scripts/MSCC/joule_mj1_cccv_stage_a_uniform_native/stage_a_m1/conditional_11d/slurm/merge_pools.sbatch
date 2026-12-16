#!/bin/bash
#SBATCH --partition=CPUcompute
#SBATCH --cpus-per-task=1
#SBATCH --mail-type=END,FAIL
#SBATCH --output=/home/zxsun/BetaBattery/results/MSCC/joule_mj1_cccv_stage_a_uniform_native/stage_a_m1/conditional_11d/slurm_logs/merge-%j.out
#SBATCH --error=/home/zxsun/BetaBattery/results/MSCC/joule_mj1_cccv_stage_a_uniform_native/stage_a_m1/conditional_11d/slurm_logs/merge-%j.err
set -euo pipefail
cd /home/zxsun/.t3/worktrees/BetaBattery/t3-94ae48ff-c478f91b7695b2b4
export PYTHONPATH=src:.
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export BETABATTERY_DATA_DIR=/home/zxsun/BetaBattery/data
export BETABATTERY_RESULTS_DIR=/home/zxsun/BetaBattery/results
if command -v module >/dev/null 2>&1; then module load Miniforge/3; fi
if env | grep -q '^BETABATTERY_PYTHON='; then
    PYTHON_BIN="$(printenv BETABATTERY_PYTHON)"
else
    BETA_PP_PREFIX=$(conda env list --json | python -c 'import json,sys; print(next(p for p in json.load(sys.stdin)["envs"] if p.rstrip("/").endswith("/envs/pp")))')
    PYTHON_BIN="$BETA_PP_PREFIX/bin/python"
fi
if [[ ! -x "$PYTHON_BIN" ]]; then echo "pp environment Python is unavailable: $PYTHON_BIN" >&2; exit 2; fi
"$PYTHON_BIN" /home/zxsun/.t3/worktrees/BetaBattery/t3-94ae48ff-c478f91b7695b2b4/scripts/joule_mj1_endpoint_pool_shard.py merge --manifest /home/zxsun/BetaBattery/results/MSCC/joule_mj1_cccv_stage_a_uniform_native/stage_a_m1/conditional_11d/pool_manifest.json --shards-root /home/zxsun/BetaBattery/results/MSCC/joule_mj1_cccv_stage_a_uniform_native/stage_a_m1/conditional_11d/shards --pools-root /home/zxsun/BetaBattery/results/MSCC/joule_mj1_cccv_stage_a_uniform_native/stage_a_m1/conditional_11d/pools
