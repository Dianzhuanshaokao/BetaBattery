#!/usr/bin/env bash
#SBATCH --job-name=endpoint_sbi_s2b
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

val_cells=(12 38 73)
target_cell="${val_cells[${SLURM_ARRAY_TASK_ID}]}"
deep_base="${source_root}/model/11D/endpoint_sbi_deepened/stage1b_svd2_w_n015_d01"

run_adapt() {
    local tag="$1"
    local budget="$2"
    shift 2
    local run_id="stage2b_${tag}_n${budget}_cell_${target_cell}"
    local model_dir="${source_root}/model/11D/endpoint_sbi_deepened/${run_id}"
    local results_dir="${source_root}/results/MSCC/endpoint_sbi_deepened/${run_id}"
    if [[ -e "${model_dir}" || -e "${results_dir}" ]]; then
        printf 'Skipping existing %s\n' "${run_id}"
        return 0
    fi
    "${python_bin}" -u "${shared_cli}" \
        --pool-root "${pool_root}" \
        --native-root "${native_root}" \
        --finetune-base-model "${deep_base}" \
        --target-cell-id "${target_cell}" \
        --adapt-budget "${budget}" \
        --batch-size 32 \
        --seed 0 \
        --device "${device}" \
        --model-dir "${model_dir}" \
        --output-dir "${results_dir}" \
        --adapt-mode finetune \
        --adapt-layers embedding_only \
        --lr-schedule cosine \
        "$@"
}

for budget in 50 100 150; do
    run_adapt emb_es "${budget}" --updates 80 --learning-rate 1e-4 --weight-anchor 1e-3 --weight-decay 1e-4 --internal-val-fraction 0.2 --early-stopping-eval-interval 5
    run_adapt emb_es_gentle "${budget}" --updates 80 --learning-rate 5e-5 --weight-anchor 5e-3 --weight-decay 1e-4 --internal-val-fraction 0.2 --early-stopping-eval-interval 5
    run_adapt emb_full "${budget}" --updates 80 --learning-rate 1e-4 --weight-anchor 1e-3 --weight-decay 1e-4
    run_adapt emb_full_lr2 "${budget}" --updates 100 --learning-rate 2e-4 --weight-anchor 1e-3 --weight-decay 1e-4
done
