#!/usr/bin/env bash
#SBATCH --job-name=joule_endpoint_sbi_train
#SBATCH --partition=CPUcompute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=0
#SBATCH --time=24:00:00
#SBATCH --no-requeue
#SBATCH --output=slurm_logs/%x-%j.out
#SBATCH --error=slurm_logs/%x-%j.err

set -euo pipefail

code_root="${SLURM_SUBMIT_DIR:?submit from the BetaBattery checkout}"
source_root="${BETABATTERY_SOURCE_ROOT:-/home/zxsun/BetaBattery}"
cd "${code_root}"
mkdir -p slurm_logs

if command -v module &>/dev/null; then
    module purge 2>/dev/null || true
    module load gnu9/9.3.0
    module load Miniforge/3
fi

export PYTHONPATH="${code_root}/src:${code_root}"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
python_bin="${BETABATTERY_PYTHON:-${HOME}/miniconda3/envs/pp/bin/python}"
dataset="${BETABATTERY_ENDPOINT_SBI_DATASET:-${source_root}/results/MSCC/endpoint_sbi_prior_1000_47040}"
run_label="${BETABATTERY_ENDPOINT_SBI_RUN_LABEL:-two_thousand}"
epochs="${BETABATTERY_ENDPOINT_SBI_EPOCHS:-2000}"
seed="${BETABATTERY_ENDPOINT_SBI_SEED:-0}"
output_dir="${source_root}/model/11D/endpoint_sbi_epochs_${run_label}_${SLURM_JOB_ID:?Slurm job id is required}"

"${python_bin}" -u scripts/joule_mj1_endpoint_sbi_train.py \
    --dataset "${dataset}" \
    --output-dir "${output_dir}" \
    --epochs "${epochs}" \
    --device cpu \
    --seed "${seed}"

"${python_bin}" - "${output_dir}" "${dataset##*/}" <<'PY'
import json
from pathlib import Path
import sys

output_dir = Path(sys.argv[1])
dataset_name = sys.argv[2]
report = json.loads((output_dir / "training_report.json").read_text(encoding="utf-8"))
step_relation = (
    "epochs equal optimizer steps for this run"
    if report["epochs"] == report["optimizer_steps"]
    else "epochs are training-loop passes and optimizer_steps is the actual update count"
)
readme = f"""# Endpoint-conditioned SBI model

- Training data: `results/MSCC/{dataset_name}`.
- Device and seed: `{report['device']}`, `{report['seed']}`.
- Training count: `{report['epochs']}` epochs and `{report['optimizer_steps']}` optimizer steps (`steps_per_epoch={report['steps_per_epoch']}`); {step_relation}. This count does not promise that every training row was visited during each epoch; see `rows_per_epoch` and the complete `training_report.json`.
- Recipe: `configs/sbi_0p1c_posterior.json`; the training objective remains the registered round-0 SNPE-C conditional NLL.
- `estimator.pt` is the model state dict. `estimator_spec.json`, the complete `training_report.json`, and `manifest.json` record its architecture and run details.
- This artifact has no parameter truth and emits no scientific acceptance verdict.
"""
(output_dir / "README.md").write_text(readme, encoding="utf-8")
PY
