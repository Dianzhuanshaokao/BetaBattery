#!/usr/bin/env bash
#SBATCH --job-name=endpoint_sbi_s1b
#SBATCH --partition=GPUcompute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=0
#SBATCH --time=24:00:00
#SBATCH --array=0-2
#SBATCH --no-requeue
#SBATCH --output=slurm_logs/%x-%A_%a.out
#SBATCH --error=slurm_logs/%x-%A_%a.err

set -euo pipefail

code_root="${SLURM_SUBMIT_DIR:?submit from the BetaBattery checkout}"
source_root="${BETABATTERY_SOURCE_ROOT:-/home/zxsun/BetaBattery}"
shared_config="${BETABATTERY_ENDPOINT_SHARED_CONFIG:-${code_root}/configs/joule_mj1_endpoint_sbi_shared.json}"
pool_root="${BETABATTERY_ENDPOINT_SHARED_POOL_ROOT:-${source_root}/results/MSCC/endpoint_shared_prior_1000_spatial_product}"
native_root="${BETABATTERY_ENDPOINT_NATIVE_ROOT:-${source_root}/results/MSCC/endpoint_shared_native}"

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
device=$("${python_bin}" -c "import torch; print('cuda' if torch.cuda.is_available() else 'cpu')")

pool_args=()
while IFS= read -r cell_id; do
    [[ -n "${cell_id}" ]] || continue
    pool_args+=(
        --pool "${cell_id}=${pool_root}/cell_${cell_id}"
        --native-checkpoint "${cell_id}=${native_root}/cell_${cell_id}/interval/endpoint_full_charge/endpoint_checkpoint.json"
    )
done < <("${python_bin}" - "${shared_config}" <<'PY'
import json
import sys

with open(sys.argv[1], encoding="utf-8") as stream:
    config = json.load(stream)
for entry in config.get("cell_endpoints", []):
    print(entry["cell_id"])
PY
)

run_stage1b_case() {
    local name="$1"
    shift
    local model_dir="${source_root}/model/11D/endpoint_sbi_deepened/${name}"
    local results_dir="${source_root}/results/MSCC/endpoint_sbi_deepened/${name}"
    if [[ -e "${model_dir}" || -e "${results_dir}" ]]; then
        printf 'Skipping existing %s\n' "${name}"
        return 0
    fi
    printf 'Running Stage-1b %s...\n' "${name}"
    "${python_bin}" -u "${shared_cli}" \
        --config "${shared_config}" \
        --data-root "${source_root}/data" \
        --near-constant-std-threshold 1e-10 \
        --device "${device}" \
        --model-dir "${model_dir}" \
        --output-dir "${results_dir}" \
        --train \
        "$@" \
        "${pool_args[@]}"
}

case "${SLURM_ARRAY_TASK_ID}" in
    0)
        run_stage1b_case stage1b_svd1_w --condition-mode svd --condition-rank 1 --condition-whiten
        run_stage1b_case stage1b_svd2_w_cos --condition-mode svd --condition-rank 2 --condition-whiten \
            --weight-decay 1e-4 --lr-schedule cosine
        ;;
    1)
        run_stage1b_case stage1b_svd2_w_n015_d01 --condition-mode svd --condition-rank 2 --condition-whiten \
            --condition-noise-std 0.15 --condition-dropout-prob 0.1 --weight-decay 1e-4 --lr-schedule cosine
        run_stage1b_case stage1b_svd2_w_n025_d02 --condition-mode svd --condition-rank 2 --condition-whiten \
            --condition-noise-std 0.25 --condition-dropout-prob 0.2 --weight-decay 1e-4 --lr-schedule cosine
        ;;
    2)
        run_stage1b_case stage1b_svd2_w_n010_d00 --condition-mode svd --condition-rank 2 --condition-whiten \
            --condition-noise-std 0.10 --weight-decay 1e-4 --lr-schedule cosine
        run_stage1b_case stage1b_svd1_w_n025_d02 --condition-mode svd --condition-rank 1 --condition-whiten \
            --condition-noise-std 0.25 --condition-dropout-prob 0.2 --weight-decay 1e-4 --lr-schedule cosine
        ;;
    *)
        echo "Unexpected SLURM_ARRAY_TASK_ID=${SLURM_ARRAY_TASK_ID}" >&2
        exit 2
        ;;
esac
