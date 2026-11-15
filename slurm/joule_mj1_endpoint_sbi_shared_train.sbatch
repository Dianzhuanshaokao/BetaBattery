#!/usr/bin/env bash
#SBATCH --job-name=endpoint_sbi_shared_train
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
shared_config="${BETABATTERY_ENDPOINT_SHARED_CONFIG:-${code_root}/configs/joule_mj1_endpoint_sbi_shared.json}"
pool_root="${BETABATTERY_ENDPOINT_SHARED_POOL_ROOT:-${source_root}/results/MSCC/endpoint_shared_prior_1000_spatial_product}"
native_root="${BETABATTERY_ENDPOINT_NATIVE_ROOT:-${source_root}/results/MSCC/endpoint_shared_native}"
model_dir="${BETABATTERY_ENDPOINT_SHARED_MODEL_DIR:-${source_root}/model/11D/endpoint_sbi_shared_cross_cell_12cell}"
output_dir="${BETABATTERY_ENDPOINT_SHARED_OUTPUT_DIR:-${source_root}/results/MSCC/endpoint_sbi_shared_cross_cell_12cell}"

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
shared_cli="${code_root}/scripts/joule_mj1_endpoint_sbi_shared.py"

if [[ ! -f "${shared_config}" ]]; then
    printf '%s\n' "shared endpoint config does not exist: ${shared_config}" >&2
    exit 2
fi
if [[ ! -f "${shared_cli}" ]]; then
    printf '%s\n' "shared endpoint training CLI does not exist: ${shared_cli}" >&2
    exit 2
fi
if [[ -e "${model_dir}" || -e "${output_dir}" ]]; then
    printf '%s\n' "refusing existing shared training output: model=${model_dir} results=${output_dir}" >&2
    exit 2
fi

pool_cells=""
if ! pool_cells="$("${python_bin}" - "${shared_config}" <<'PY'
import json
import sys

with open(sys.argv[1], encoding="utf-8") as stream:
    config = json.load(stream)
cells = config.get("cell_endpoints", [])
if not isinstance(cells, list):
    raise SystemExit(1)
for entry in cells:
    cell_id = entry.get("cell_id")
    if isinstance(cell_id, bool) or not isinstance(cell_id, int) or cell_id < 1:
        raise SystemExit(1)
    print(cell_id)
PY
)"; then
    printf '%s\n' "could not read cell IDs from shared config; CLI will receive the config and no source pairs" >&2
    pool_cells=""
fi

training_args=(
    --config "${shared_config}"
    --data-root "${source_root}/data"
    --model-dir "${model_dir}"
    --output-dir "${output_dir}"
    --train
)
while IFS= read -r cell_id; do
    [[ -n "${cell_id}" ]] || continue
    training_args+=(
        --pool "${cell_id}=${pool_root}/cell_${cell_id}"
        --native-checkpoint "${cell_id}=${native_root}/cell_${cell_id}/interval/endpoint_full_charge/endpoint_checkpoint.json"
    )
done <<< "${pool_cells}"

"${python_bin}" -u "${shared_cli}" "${training_args[@]}"
