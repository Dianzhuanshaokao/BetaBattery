#!/usr/bin/env bash
# Training the SBI_0.1C 200D -> 11D SNPE/NSF posterior. GPU only: the DFN lives on CPUcompute.
#
# No node exclusion. Which card runs this is not a scientific choice -- nothing in the recipe
# depends on it -- and the exclusion this file used to carry is gone rather than kept out of
# caution. Until 2026-10-13 it said --exclude=c1,c2, a 2026-10-09 workaround for c1/c2 having no
# /home mount, so neither the checkout nor the frozen dataset was readable from them. That is
# repaired: on 2026-10-13 all three nodes were checked live and each sees the frozen dataset
# manifest at the registered hash f313488c74f8cd69..., with /home 22T free and driver 570.133.07.
# Leaving the exclusion in place would have been worse than removing it, because c3 is IDLE+DRAIN
# since 2026-10-12 (a task/cgroup rollout, not a hardware fault) and was therefore the only
# non-excluded node -- so a submission would have queued forever instead of failing. The
# preflight below is what actually guards the node-local paths, on whichever node Slurm picks.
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
