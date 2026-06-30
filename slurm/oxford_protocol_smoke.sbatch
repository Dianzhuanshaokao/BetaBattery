#!/bin/bash
#SBATCH --job-name=oxford-smoke
#SBATCH --partition=CPUcompute
#SBATCH -w c11
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=0
#SBATCH --time=0
#SBATCH --output=/home/zxsun/BetaBattery/logs/%x-%j.out
#SBATCH --error=/home/zxsun/BetaBattery/logs/%x-%j.err

set -euo pipefail

module load gnu9

source /home/zxsun/miniconda3/etc/profile.d/conda.sh
conda activate pp

cd /home/zxsun/BetaBattery
export PYTHONPATH=src

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export MPLCONFIGDIR=/home/zxsun/.cache/codex-tmp/matplotlib-oxford-smoke-${SLURM_JOB_ID}

mkdir -p /home/zxsun/BetaBattery/logs "${MPLCONFIGDIR}"

echo "=== Oxford protocol smoke on ${SLURM_NODELIST} ==="
echo "Started at: $(date)"
echo "Working directory: $(pwd)"

if [ "${RUN_TESTS:-1}" = "1" ]; then
  PYTHONPATH=src pytest -q \
    tests/test_sbi.py \
    tests/test_single_comparison.py \
    tests/test_simulator.py \
    tests/test_surrogate_calibration.py \
    tests/test_surrogate_result_index.py \
    tests/test_process_oxford_kokam.py
fi

PYTHONPATH=src python - <<'PY'
from pathlib import Path

from degradation.simulator import CoupledDegradationSimulator, DegradationModelConfig, ProtocolConfig

model_config = DegradationModelConfig.from_config_file(Path("configs/degradation_config.json"))
protocol = ProtocolConfig(
    cycles_per_checkpoint=1,
    n_checkpoints=1,
    include_bol_rpt=True,
    rpt_config="short",
    ageing_cycle_steps=[
        "Charge at 2C for 3 hours or until 4.2 V",
        "Hold at 4.2 V until C/100",
        "Rest for 30 minutes",
        "Discharge at 1C for 3 hours or until 2.7 V",
        "Rest for 30 minutes",
    ],
)

summary, traces, features = CoupledDegradationSimulator(model_config, protocol).run()
cols = [
    col
    for col in [
        "checkpoint",
        "capacity_01c_ah",
        "soh_pct",
        "r50_ohm",
        "throughput_ah",
        "lli_pct",
        "lam_ne_pct",
        "lam_pe_pct",
    ]
    if col in summary.columns
]

print("=== Active Oxford CP0/CP1 smoke summary ===")
print(summary[cols].to_string(index=False))
print("summary_columns", list(summary.columns))
print("trace_roles", sorted(traces["trace_role"].unique().tolist()) if not traces.empty else [])
print("feature_rows", len(features), "trace_rows", len(traces))

if "r50_ohm" in summary.columns:
    raise SystemExit("Oxford smoke unexpectedly produced r50_ohm.")

cp0_capacity = float(summary.loc[summary["checkpoint"] == 0, "capacity_01c_ah"].iloc[0])
if not 0.70 <= cp0_capacity <= 0.78:
    raise SystemExit(f"CP0 capacity {cp0_capacity:.6f} Ah is outside the expected Oxford smoke range.")
PY

echo "Finished at: $(date)"
