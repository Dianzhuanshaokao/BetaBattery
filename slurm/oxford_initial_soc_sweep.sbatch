#!/bin/bash
#SBATCH --job-name=oxford-soc-sweep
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

mkdir -p /home/zxsun/BetaBattery/logs

PYTHONPATH=src python - <<'PY'
from pathlib import Path

from degradation.simulator import CoupledDegradationSimulator, DegradationModelConfig, ProtocolConfig

soc_values = [0.001, 0.002, 0.005, 0.01, 0.02]

for soc in soc_values:
    model_config = DegradationModelConfig.from_config_file(Path("configs/degradation_config.json"))
    model_config.initial_stoichiometry_soc = soc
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

    print(f"=== trying initial_stoichiometry_soc={soc} ===", flush=True)
    try:
        summary, traces, features = CoupledDegradationSimulator(model_config, protocol).run()
        print(summary[["checkpoint", "capacity_01c_ah", "soh_pct", "throughput_ah"]].to_string(index=False), flush=True)
        print("columns", list(summary.columns), flush=True)
    except Exception as exc:
        print(f"FAILED {type(exc).__name__}: {str(exc).splitlines()[0]}", flush=True)
PY
