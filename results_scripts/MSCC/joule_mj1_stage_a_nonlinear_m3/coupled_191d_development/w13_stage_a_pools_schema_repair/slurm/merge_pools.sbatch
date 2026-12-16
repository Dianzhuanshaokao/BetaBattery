#!/bin/bash
#SBATCH --partition=CPUcompute
#SBATCH --cpus-per-task=1
#SBATCH --mail-type=END,FAIL
#SBATCH --output=/home/zxsun/BetaBattery/results/MSCC/joule_mj1_stage_a_nonlinear_m3/coupled_191d_development/w13_stage_a_pools_schema_repair/slurm_logs/merge-%j.out
#SBATCH --error=/home/zxsun/BetaBattery/results/MSCC/joule_mj1_stage_a_nonlinear_m3/coupled_191d_development/w13_stage_a_pools_schema_repair/slurm_logs/merge-%j.err
set -euo pipefail
cd /home/zxsun/BetaBattery/worktrees/stage_a_nonlinear_m3
export PYTHONPATH=src:.
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
if command -v module >/dev/null 2>&1; then module load Miniforge/3; fi
if env | grep -q '^BETABATTERY_PYTHON='; then
    PYTHON_BIN="$(printenv BETABATTERY_PYTHON)"
else
    BETA_PP_PREFIX=$(conda env list --json | python -c 'import json,sys; print(next(p for p in json.load(sys.stdin)["envs"] if p.rstrip("/").endswith("/envs/pp")))')
    PYTHON_BIN="$BETA_PP_PREFIX/bin/python"
fi
if [[ ! -x "$PYTHON_BIN" ]]; then echo "pp environment Python is unavailable: $PYTHON_BIN" >&2; exit 2; fi
export BETABATTERY_DATA_DIR=/home/zxsun/BetaBattery/data
export BETABATTERY_RESULTS_DIR=/home/zxsun/BetaBattery/results
"$PYTHON_BIN" /home/zxsun/BetaBattery/worktrees/stage_a_nonlinear_m3/scripts/joule_mj1_endpoint_pool_shard.py merge --manifest /home/zxsun/BetaBattery/results/MSCC/joule_mj1_stage_a_nonlinear_m3/coupled_191d_development/w13_stage_a_pools_schema_repair/pool_manifest.json --shards-root /home/zxsun/BetaBattery/results/MSCC/joule_mj1_stage_a_nonlinear_m3/coupled_191d_development/w13_stage_a_pools_schema_repair/shards --pools-root /home/zxsun/BetaBattery/results/MSCC/joule_mj1_stage_a_nonlinear_m3/coupled_191d_development/w13_stage_a_pools_schema_repair/pools
