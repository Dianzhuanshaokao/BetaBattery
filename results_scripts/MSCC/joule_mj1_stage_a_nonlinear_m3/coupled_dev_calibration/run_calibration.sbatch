#!/usr/bin/env bash
#SBATCH --job-name=cccv-dev-cal
#SBATCH --partition=CPUcompute
#SBATCH --exclude=c8
#SBATCH --array=0-69%24
#SBATCH --cpus-per-task=1
#SBATCH --time=06:00:00
set -euo pipefail
export PYTHONPATH=src:. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
: "${BETABATTERY_DATA_DIR:?set main-checkout data directory}"
: "${BETABATTERY_RESULTS_DIR:?set main-checkout results directory}"
exec "$2" - "$1" "${SLURM_ARRAY_TASK_ID:?missing array index}" "${3:-}" <<'PYTASK'
import csv
import json
import os
from pathlib import Path
import sys

manifest=Path(sys.argv[1]).resolve()
with manifest.open(newline="",encoding="utf-8") as f:
    rows=list(csv.DictReader(f))
index=int(sys.argv[2])
if len(rows)!=70 or index not in range(70):
    raise SystemExit("expected the 70 registered calibration runs")
row=rows[index]
destination=(manifest.parent/row["chain_summary"]).resolve().parent
if not destination.is_relative_to(manifest.parent) or destination==manifest.parent:
    raise SystemExit("invalid calibration output path")
args=[sys.executable,"scripts/joule_mj1_cccv_coupled_chain.py","chain",
      "--cell-id",row["cell_id"],"--alpha",row["alpha"],
      "--tau-f-h",row["tau_f_h"],"--tau-s-h",row["tau_s_h"],
      "--end-cycle",row["end_cycle"],"--no-run-final-rpt","--no-save-checkpoints",
      "--output-dir",str(destination)]
if sys.argv[3]=="--print-command":
    print(json.dumps(args))
else:
    os.execv(args[0],args)
PYTASK
