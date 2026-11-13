#!/usr/bin/env bash
#SBATCH --job-name=joule_endpoint_validation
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

code_root="${SLURM_SUBMIT_DIR:?submit from the BetaBattery code checkout}"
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
stage="${BETABATTERY_ENDPOINT_STAGE:-continuation}"
endpoint_candidate="${BETABATTERY_ENDPOINT_CANDIDATE:-}"
checkpoint_path="${BETABATTERY_ENDPOINT_CHECKPOINT:-${source_root}/results/MSCC/endpoint_rpt200_interval_mean/interval/endpoint_full_charge/endpoint_checkpoint.json}"
cell_ids_csv="${BETABATTERY_ENDPOINT_CELL_IDS:-}"
array_mode=false
if [[ -n "${cell_ids_csv}" ]]; then
    if [[ "${stage}" != "interval" || -z "${SLURM_ARRAY_TASK_ID:-}" ]]; then
        printf '%s\n' "BETABATTERY_ENDPOINT_CELL_IDS requires an interval-stage Slurm array" >&2
        exit 2
    fi
    IFS=',' read -r -a cell_ids <<< "${cell_ids_csv}"
    task_id="${SLURM_ARRAY_TASK_ID}"
    if [[ ! "${task_id}" =~ ^[0-9]+$ ]] || (( task_id >= ${#cell_ids[@]} )); then
        printf '%s\n' "SLURM_ARRAY_TASK_ID is outside BETABATTERY_ENDPOINT_CELL_IDS" >&2
        exit 2
    fi
    cell_id="${cell_ids[task_id]}"
    if [[ ! "${cell_id}" =~ ^[1-9][0-9]*$ ]]; then
        printf '%s\n' "invalid cell ID in BETABATTERY_ENDPOINT_CELL_IDS: ${cell_id}" >&2
        exit 2
    fi
    if [[ -n "${BETABATTERY_ENDPOINT_CANDIDATE_SPEC:-}" ]]; then
        printf '%s\n' "array mode derives one candidate spec per cell; do not set BETABATTERY_ENDPOINT_CANDIDATE_SPEC" >&2
        exit 2
    fi
    candidate_spec="${source_root}/results/7D/interval_posterior/formal_seed7_corrected/selection/candidate_specs/cell_${cell_id}_rpt_100_200_draw_0.json"
    output_root="${BETABATTERY_ENDPOINT_OUTPUT_ROOT:-${source_root}/results/MSCC/endpoint_shared_native}"
    output_dir="${output_root}/cell_${cell_id}"
    array_mode=true
else
    candidate_spec="${BETABATTERY_ENDPOINT_CANDIDATE_SPEC:-${code_root}/configs/joule_mj1_endpoint_interval_candidate.json}"
    output_dir="${BETABATTERY_ENDPOINT_OUTPUT_DIR:-${source_root}/results/MSCC/endpoint_rpt200_endpoint_draw0_${SLURM_JOB_ID}}"
fi

case "${stage}" in
    continuation|all)
        if [[ -z "${endpoint_candidate}" ]]; then
            printf '%s\n' "BETABATTERY_ENDPOINT_CANDIDATE is required for stage=${stage}" >&2
            exit 2
        fi
        ;;
    interval)
        if [[ -n "${endpoint_candidate}" ]]; then
            printf '%s\n' "BETABATTERY_ENDPOINT_CANDIDATE is not used by stage=interval" >&2
            exit 2
        fi
        ;;
    *)
        printf '%s\n' "unsupported BETABATTERY_ENDPOINT_STAGE: ${stage}" >&2
        exit 2
        ;;
esac
if [[ ! -f "${candidate_spec}" ]]; then
    printf '%s\n' "candidate spec does not exist: ${candidate_spec}" >&2
    exit 2
fi
if [[ -e "${output_dir}" ]]; then
    printf '%s\n' "refusing existing cell/run output: ${output_dir}" >&2
    exit 2
fi

validation_args=(
    --config "${code_root}/configs/joule_mj1_7d_simulation.json"
    --candidate-spec "${candidate_spec}"
    --output-dir "${output_dir}"
    --data-root "${source_root}/data"
    --results-root "${source_root}/results"
    --stage "${stage}"
)
if [[ -n "${endpoint_candidate}" ]]; then
    validation_args+=(--endpoint-candidate "${endpoint_candidate}")
fi
if [[ "${stage}" == "continuation" ]]; then
    validation_args+=(--checkpoint "${checkpoint_path}")
fi

if [[ "${array_mode}" == "true" ]]; then
    finish_array_task() {
        local status=$?
        trap - EXIT
        set +e
        if [[ -d "${output_dir}" && ! -f "${output_dir}/README.md" ]]; then
            cat > "${output_dir}/README.md" <<EOF
# Cell ${cell_id} RPT200 native source run

This per-cell output is produced by one interval-stage task in the shared native checkpoint cohort. The candidate input is [cell_${cell_id}_rpt_100_200_draw_0.json](../../../7D/interval_posterior/formal_seed7_corrected/selection/candidate_specs/cell_${cell_id}_rpt_100_200_draw_0.json); the interval runner obtains this cell's RPT100 11D posterior-summary mean from the registered observation records and executes only this cell's trajectory.

The run records its terminal status in `summary.json` and full interval details under `interval/`. The target checkpoint, when the registered RPT200 0.1C full-charge CC/CV batch is accepted, is `interval/endpoint_full_charge/endpoint_checkpoint.json` with the sibling native state file. Missing checkpoint files mean the target full-charge callback was not reached; no candidate is retried or replaced.
EOF
        fi
        if [[ -d "${output_dir}/interval" && ! -f "${output_dir}/interval/README.md" ]]; then
            cat > "${output_dir}/interval/README.md" <<EOF
# Cell ${cell_id} RPT100→RPT200 interval execution

This directory contains the per-cell interval runner's inputs, accepted M-cycle/RPT batch records, trajectories, summary, and any saved target native checkpoint. Candidate role and 7D values are recorded in `inputs.json`; checkpoint identity and phase are recorded in `endpoint_full_charge/endpoint_checkpoint.json` when available. A single full-charge checkpoint remains a mid-RPT state with `full_rpt_protocol_complete=false`.
EOF
        fi
        if [[ -d "${output_dir}/interval/endpoint_full_charge" && ! -f "${output_dir}/interval/endpoint_full_charge/README.md" ]]; then
            cat > "${output_dir}/interval/endpoint_full_charge/README.md" <<EOF
# Cell ${cell_id} RPT200 full-charge checkpoint

This folder contains the accepted RPT200 0.1C full-charge checkpoint metadata and native state when the target CC/CV batch was reached. It preserves the cell/RPT event, fixed 7D values, boundary, handoff and mechanical LAM provenance. It does not declare the rest of the RPT200 protocol complete.
EOF
        fi
        if [[ -d "${output_dir}/interval/plots" && ! -f "${output_dir}/interval/plots/README.md" ]]; then
            cat > "${output_dir}/interval/plots/README.md" <<EOF
# Cell ${cell_id} interval diagnostics

Plots in this folder are descriptive outputs from the interval run; the JSON summaries and batch records remain the authoritative status and provenance.
EOF
        fi
        exit "${status}"
    }
    trap finish_array_task EXIT
fi

"${python_bin}" -u scripts/joule_mj1_endpoint_validation.py \
    "${validation_args[@]}"
