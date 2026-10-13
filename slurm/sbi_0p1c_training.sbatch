#!/usr/bin/env bash
# Training the SBI_0.1C 200D -> 11D SNPE/NSF posterior. GPU only: the DFN lives on CPUcompute.
#
# --exclude=c1,c2 is an operational workaround, not a scientific choice. On 2026-10-09 c1 and
# c2 were up with healthy GPUs (driver 570.133.07) but had no /home mount, so neither the
# checkout nor the frozen dataset was readable from them. c3 carried both. Revisit this
# exclusion once the c1/c2 mounts are repaired; nothing in the recipe depends on the node.
#
# No `module load cuda/...`: torch 2.11.0+cu128 ships its own CUDA 12.8 runtime and the GPU
# nodes run driver 570.133.07, which supports it. Loading the site cuda/11.5 module would put
# CUDA 11.5 libraries ahead of torch's bundled ones on LD_LIBRARY_PATH.
#SBATCH --job-name=sbi01-train
#SBATCH --partition=GPUcompute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=0
#SBATCH --exclude=c1,c2
#SBATCH --time=12:00:00
#SBATCH --no-requeue
#SBATCH --output=slurm_logs/%x-%j.out
#SBATCH --error=slurm_logs/%x-%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
mkdir -p slurm_logs

if command -v module &>/dev/null; then
    module purge
    module load gnu9/9.3.0
    module load Miniforge/3
fi

export PYTHONPATH=src:.
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1

# Defaults are the registered recipe; a short verification run overrides all three from the
# sbatch command line (SBI_0P1C_TRAINING_EPOCHS) without editing this file, the same way the
# simulation array is steered by --array/--nodelist overrides.
training_config="${SBI_0P1C_TRAINING_CONFIG:-configs/sbi_0p1c_training.json}"
output_dir="${SBI_0P1C_TRAINING_OUTPUT:-results/SBI_0.1C}"
epoch_args=()
if [[ -n "${SBI_0P1C_TRAINING_EPOCHS:-}" ]]; then
    epoch_args=(--epochs "${SBI_0P1C_TRAINING_EPOCHS}")
fi

echo "Job ID:   ${SLURM_JOB_ID}"
echo "Node:     ${SLURMD_NODENAME:-$(hostname)}"
echo "Start:    $(date -Is)"
echo "Config:   ${training_config}"
echo "Output:   ${output_dir}"
echo "Epochs:   ${SBI_0P1C_TRAINING_EPOCHS:-registered max_num_epochs}"

# Preflight: the node must see the checkout and the frozen dataset before torch loads. The
# dataset path is read from the config so the check cannot drift from what will be trained on.
test -f "${training_config}" || { echo "FATAL: no checkout at ${SLURM_SUBMIT_DIR}"; exit 1; }

training_python="${BETABATTERY_PYTHON:-/home/zxsun/miniconda3/envs/pp/bin/python}"
dataset_manifest="$("${training_python}" -c 'import json,sys; print(json.load(open(sys.argv[1]))["dataset_root"] + "/manifest.json")' \
    "${training_config}")"
test -f "${dataset_manifest}" \
    || { echo "FATAL: frozen dataset unreachable from ${SLURMD_NODENAME:-$(hostname)}: ${dataset_manifest}"; exit 1; }

# GPU identity goes into the job log as well as into the report: device_identity carries the
# card, driver, cuDNN and the deterministic-algorithms flag, so the artifact says which card
# produced these weights instead of leaving that only in a log outside the run.
if command -v nvidia-smi &>/dev/null; then
    nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader || true
fi

"${training_python}" -u scripts/run_sbi_0p1c_training.py \
    --config configs/sbi_0p1c_physical_prior.json \
    --training-config "${training_config}" \
    --output-dir "${output_dir}" \
    "${epoch_args[@]+"${epoch_args[@]}"}"

echo "Finish:   $(date -Is)"
