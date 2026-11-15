#!/usr/bin/env bash
#SBATCH --job-name=endpoint_p2d_s4a
#SBATCH --partition=CPUcompute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=0
#SBATCH --time=24:00:00
#SBATCH --array=0-11
#SBATCH --no-requeue
#SBATCH --output=slurm_logs/%x-%A_%a.out
#SBATCH --error=slurm_logs/%x-%A_%a.err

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
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python_bin="${BETABATTERY_PYTHON:-${HOME}/miniconda3/envs/pp/bin/python}"
replay_cli="${code_root}/scripts/joule_mj1_endpoint_posterior_replay.py"

models=(zeroshot_47605_svd5 zeroshot_deep)
model_dirs=(
    "${source_root}/model/11D/endpoint_sbi_shared_ablation_svd_rank5"
    "${source_root}/model/11D/endpoint_sbi_deepened/stage1b_svd2_w_n015_d01"
)
cells=(12 38 73 22 43 66)

idx="${SLURM_ARRAY_TASK_ID}"
m_idx=$(( idx / 6 ))
c_idx=$(( idx % 6 ))
tag="${models[${m_idx}]}"
mdir="${model_dirs[${m_idx}]}"
cell_id="${cells[${c_idx}]}"
out_dir="${source_root}/results/MSCC/endpoint_sbi_deepened/p2d_replay/${tag}_cell_${cell_id}"

if [[ -e "${out_dir}/replay_summary.json" ]]; then
    printf 'Skipping existing %s\n' "${out_dir}"
    exit 0
fi

"${python_bin}" -u "${replay_cli}" \
    --model-dir "${mdir}" \
    --cell-id "${cell_id}" \
    --output-dir "${out_dir}" \
    --draw-count 5 \
    --draw-seed 0
