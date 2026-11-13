#!/usr/bin/env bash
#SBATCH --job-name=joule_endpoint_handoff_diag
#SBATCH --partition=CPUcompute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=0
#SBATCH --time=24:00:00
#SBATCH --no-requeue
#SBATCH --array=0-11%12
#SBATCH --output=slurm_logs/%x-%A_%a.out
#SBATCH --error=slurm_logs/%x-%A_%a.err

set -euo pipefail

code_root="${SLURM_SUBMIT_DIR:?submit from the BetaBattery checkout}"
source_root="${BETABATTERY_SOURCE_ROOT:-/home/zxsun/BetaBattery}"
cohort_config="${BETABATTERY_ENDPOINT_SHARED_CONFIG:-${code_root}/configs/joule_mj1_endpoint_sbi_shared.json}"
native_root="${BETABATTERY_ENDPOINT_NATIVE_ROOT:-${source_root}/results/MSCC/endpoint_shared_native}"
output_root="${BETABATTERY_ENDPOINT_HANDOFF_DIAGNOSTIC_ROOT:-${source_root}/results/MSCC/endpoint_handoff_diagnostic}"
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
task_index="${SLURM_ARRAY_TASK_ID:?submit this worker as a Slurm array}"
candidate_count=2

mapfile -t endpoint_fields < <(
    "${python_bin}" - "${cohort_config}" "${task_index}" <<'PY'
import sys
from pathlib import Path

from scripts.joule_mj1_endpoint_sbi_dataset import _resolve_shared_endpoint_task

entry = _resolve_shared_endpoint_task(Path(sys.argv[1]), int(sys.argv[2]))
for key in (
    "cell_id", "group", "protocol_code", "protocol_history",
    "source_11d_role", "source_rpt_cycle", "source_7d_role",
    "source_7d_draw_index", "candidate_spec_path", "interval_index_path",
    "prior_seed", "rpt_cycle",
):
    print(entry[key])
PY
)
if [[ "${#endpoint_fields[@]}" -ne 12 ]]; then
    printf '%s\n' "could not resolve handoff diagnostic task ${task_index}" >&2
    exit 2
fi

cell_id="${endpoint_fields[0]}"
group="${endpoint_fields[1]}"
protocol_code="${endpoint_fields[2]}"
protocol_history="${endpoint_fields[3]}"
source_11d_role="${endpoint_fields[4]}"
source_rpt_cycle="${endpoint_fields[5]}"
source_7d_role="${endpoint_fields[6]}"
source_7d_draw_index="${endpoint_fields[7]}"
candidate_spec="${endpoint_fields[8]}"
interval_index="${endpoint_fields[9]}"
prior_seed="${endpoint_fields[10]}"
rpt_cycle="${endpoint_fields[11]}"

if [[ "${prior_seed}" != "$((1000 + cell_id))" || "${source_rpt_cycle}" != "100" \
    || "${rpt_cycle}" != "200" || "${source_7d_role}" != "posterior_validation_draw" \
    || "${source_7d_draw_index}" != "0" ]]; then
    printf '%s\n' "cell ${cell_id} differs from the registered diagnostic sources or seed" >&2
    exit 2
fi

output_dir="${output_root}/cell_${cell_id}"
progress_dir="${output_dir}.progress"
checkpoint_path="${native_root}/cell_${cell_id}/interval/endpoint_full_charge/endpoint_checkpoint.json"
native_state_path="${native_root}/cell_${cell_id}/interval/endpoint_full_charge/native_state.pkl"
observation_path="${source_root}/data/LG_MJ1/observations/cell_${cell_id}/rpt_${rpt_cycle}/observation_qv.npy"

write_case_readme() {
    local rc="$?"
    local target=""
    if [[ -d "${output_dir}" ]]; then
        target="${output_dir}"
    elif [[ -d "${progress_dir}" ]]; then
        target="${progress_dir}"
    fi
    if [[ -n "${target}" ]]; then
        cat > "${target}/README.md" <<EOF
# Endpoint handoff diagnostic: cell ${cell_id}

- Status: diagnostic-only; never collect this pool into shared training or use it for model selection.
- Fixed scope: two prior candidates (IDs 0 and 1), no retry, replacement, refill, or source regeneration.
- Sampling: registered prior; seed ${prior_seed} (1000 + cell ID).
- Endpoint: RPT${rpt_cycle}; 11D source role ${source_11d_role}; 7D role ${source_7d_role}, draw ${source_7d_draw_index}.
- Protocol: ${protocol_code} / ${protocol_history}; the fixed 0.1C full-discharge batch contains two named CC/CV steps.
- Native checkpoint: ${checkpoint_path}
- Candidate spec: ${candidate_spec}
- Interval index: ${interval_index}
- Dataset CLI exit code: ${rc}. A nonzero exit preserves its progress journal and failure report; a started ID without a terminal row remains unknown.
- See attempts.json/manifest.json/smoke_summary.json for a published dataset, or attempts.jsonl/failure_report.json for an unpublished run.

Initialization semantics and the source→accepted-handoff→candidate-projection ledger are recorded only when the actual producer returns those fields. No expected value is backfilled into a failed or incomplete candidate.
EOF
    fi
    return "${rc}"
}
trap write_case_readme EXIT
trap 'exit 143' TERM
trap 'exit 130' INT

for source_path in \
    "${candidate_spec}" \
    "${interval_index}" \
    "${checkpoint_path}" \
    "${native_state_path}" \
    "${observation_path}"; do
    if [[ ! -f "${source_path}" ]]; then
        printf 'missing required source for cell %s: %s\n' "${cell_id}" "${source_path}" >&2
        exit 2
    fi
done

if [[ -e "${output_dir}" || -e "${progress_dir}" ]]; then
    printf 'refusing existing diagnostic target for cell %s: %s\n' "${cell_id}" "${output_dir}" >&2
    exit 2
fi

"${python_bin}" - "${cohort_config}" "${task_index}" "${candidate_spec}" <<'PY'
import sys
from pathlib import Path

from scripts.joule_mj1_endpoint_sbi_dataset import (
    _load_json,
    _resolve_shared_endpoint_task,
    _validate_shared_endpoint_candidate_spec,
)

entry = _resolve_shared_endpoint_task(Path(sys.argv[1]), int(sys.argv[2]))
spec = _load_json(Path(sys.argv[3]))
_validate_shared_endpoint_candidate_spec(entry, spec)
PY

printf 'diagnostic_start cell=%s task=%s candidates=%s prior_seed=%s output=%s\n' \
    "${cell_id}" "${task_index}" "${candidate_count}" "${prior_seed}" "${output_dir}"

"${python_bin}" -u scripts/joule_mj1_endpoint_sbi_dataset.py \
    --config "${code_root}/configs/joule_mj1_7d_simulation.json" \
    --candidate-spec "${candidate_spec}" \
    --checkpoint "${checkpoint_path}" \
    --interval-index "${interval_index}" \
    --output-dir "${output_dir}" \
    --data-root "${source_root}/data" \
    --results-root "${source_root}/results" \
    --candidate-count "${candidate_count}" \
    --sampling-mode prior \
    --prior-seed "${prior_seed}"
