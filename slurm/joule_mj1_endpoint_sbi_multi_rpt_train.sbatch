#!/usr/bin/env bash
#SBATCH --job-name=mj1_ep_multi_train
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
cd "${code_root}"
mkdir -p slurm_logs

if command -v module &>/dev/null; then
    module purge 2>/dev/null || true
    module load gnu9/9.3.0
    module load Miniforge/3
fi

export PYTHONPATH="${code_root}/src:${code_root}"
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export MKL_NUM_THREADS=4

python_bin="${BETABATTERY_PYTHON:-${HOME}/miniconda3/envs/pp/bin/python}"
cuda_ok=$("${python_bin}" -c "import torch; print('1' if torch.cuda.is_available() else '0')")
if [[ "${cuda_ok}" != "1" ]]; then
    echo "ERROR: torch.cuda.is_available() is False on $(hostname)" >&2
    exit 1
fi

config_path="${1:-${code_root}/configs/joule_mj1_endpoint_sbi_multi_rpt.json}"
model_dir="${2:-${code_root}/model/11D/endpoint_sbi_multi_rpt_deepened}"
output_dir="${3:-${code_root}/results/MSCC/endpoint_sbi_multi_rpt_deepened}"

echo "Host: $(hostname)"
echo "Job ID: ${SLURM_JOB_ID:-none}"
echo "Config: ${config_path}"
echo "Model dir: ${model_dir}"
echo "Output dir: ${output_dir}"

# Step 1: Preflight check first (fails fast if any of the 36 pools or checkpoints is incomplete).
"${python_bin}" "${code_root}/scripts/joule_mj1_endpoint_sbi_shared.py" \
    --config "${config_path}" \
    --pool-root "${code_root}/results/MSCC/endpoint_shared_prior_1000_spatial_product" \
    --native-root "${code_root}/results/MSCC/endpoint_shared_native" \
    --data-root "${code_root}/data" \
    > /dev/null

# Step 2: Train multi-RPT (200/300/400) deepened conditional 11D model on GPU.
exec "${python_bin}" "${code_root}/scripts/joule_mj1_endpoint_sbi_shared.py" \
    --config "${config_path}" \
    --pool-root "${code_root}/results/MSCC/endpoint_shared_prior_1000_spatial_product" \
    --native-root "${code_root}/results/MSCC/endpoint_shared_native" \
    --data-root "${code_root}/data" \
    --near-constant-std-threshold 1e-10 \
    --device cuda \
    --model-dir "${model_dir}" \
    --output-dir "${output_dir}" \
    --train \
    --condition-mode svd \
    --condition-rank 4 \
    --condition-whiten \
    --condition-noise-std 0.15 \
    --condition-dropout-prob 0.1 \
    --weight-decay 1e-4 \
    --lr-schedule cosine
