#!/usr/bin/env bash
#SBATCH --job-name=endpoint_sbi_ablation
#SBATCH --partition=GPUcompute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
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
printf 'Using device=%s for cached 12x1000 ablation + target-cell fine-tuning\n' "${device}"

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

noise_model="${source_root}/model/11D/endpoint_sbi_shared_ablation_noise_floor_188d"
noise_results="${source_root}/results/MSCC/endpoint_sbi_shared_ablation_noise_floor_188d"
if [[ ! -e "${noise_model}" && ! -e "${noise_results}" ]]; then
    "${python_bin}" -u "${shared_cli}" \
        --config "${shared_config}" \
        --data-root "${source_root}/data" \
        --condition-mode identity \
        --near-constant-std-threshold 1e-10 \
        --device "${device}" \
        --model-dir "${noise_model}" \
        --output-dir "${noise_results}" \
        --train \
        "${pool_args[@]}"
fi

svd_model="${source_root}/model/11D/endpoint_sbi_shared_ablation_svd_rank5"
svd_results="${source_root}/results/MSCC/endpoint_sbi_shared_ablation_svd_rank5"
if [[ ! -e "${svd_model}" && ! -e "${svd_results}" ]]; then
    "${python_bin}" -u "${shared_cli}" \
        --config "${shared_config}" \
        --data-root "${source_root}/data" \
        --condition-mode svd \
        --condition-rank 5 \
        --near-constant-std-threshold 1e-10 \
        --device "${device}" \
        --model-dir "${svd_model}" \
        --output-dir "${svd_results}" \
        --train \
        "${pool_args[@]}"
fi

for target_cell in 22 43 66; do
    ft_model="${source_root}/model/11D/endpoint_sbi_shared_ablation_svd_rank5_ft_cell_${target_cell}"
    ft_results="${source_root}/results/MSCC/endpoint_sbi_shared_ablation_svd_rank5_ft_cell_${target_cell}"
    if [[ ! -e "${ft_model}" && ! -e "${ft_results}" ]]; then
        "${python_bin}" -u "${shared_cli}" \
            --pool-root "${pool_root}" \
            --native-root "${native_root}" \
            --finetune-base-model "${svd_model}" \
            --target-cell-id "${target_cell}" \
            --adapt-budget 150 \
            --updates 80 \
            --batch-size 32 \
            --learning-rate 1e-4 \
            --weight-anchor 1e-3 \
            --device "${device}" \
            --model-dir "${ft_model}" \
            --output-dir "${ft_results}"
    fi
done
