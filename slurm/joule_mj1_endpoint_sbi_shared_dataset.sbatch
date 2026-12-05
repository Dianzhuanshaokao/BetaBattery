#!/usr/bin/env bash
#SBATCH --job-name=joule_endpoint_sbi_shared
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
pool_root="${BETABATTERY_ENDPOINT_SHARED_OUTPUT_ROOT:-${source_root}/results/CCCV/endpoint_shared_prior_1000_spatial_product}"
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
    "candidate_count", "sampling_mode", "prior_seed", "rpt_cycle",
):
    print(entry[key])
PY
)
if [[ "${#endpoint_fields[@]}" -ne 14 ]]; then
    printf '%s\n' "could not resolve shared endpoint array task ${task_index}" >&2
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
candidate_count="${endpoint_fields[10]}"
sampling_mode="${endpoint_fields[11]}"
prior_seed="${endpoint_fields[12]}"
rpt_cycle="${endpoint_fields[13]}"

if [[ "${sampling_mode}" != "prior" || "${candidate_count}" != "1000" || ! "${rpt_cycle}" =~ ^(200|300|400|500)$ ]]; then
    printf '%s\n' "shared endpoint task differs from the fixed RPT>=200/1000/prior contract" >&2
    exit 2
fi

if [[ "${rpt_cycle}" == "200" ]]; then
    output_dir="${pool_root}/cell_${cell_id}"
    checkpoint_path="${native_root}/cell_${cell_id}/interval/endpoint_full_charge/endpoint_checkpoint.json"
    native_state_path="${native_root}/cell_${cell_id}/interval/endpoint_full_charge/native_state.pkl"
else
    output_dir="${pool_root}/multi_rpt/rpt_${rpt_cycle}/cell_${cell_id}"
    checkpoint_path="${native_root}/multi_rpt/rpt_${rpt_cycle}/cell_${cell_id}/interval/endpoint_full_charge/endpoint_checkpoint.json"
    native_state_path="${native_root}/multi_rpt/rpt_${rpt_cycle}/cell_${cell_id}/interval/endpoint_full_charge/native_state.pkl"
fi
observation_path="${source_root}/data/LG_MJ1/observations/cell_${cell_id}/rpt_${rpt_cycle}/observation_qv.npy"
if [[ -e "${output_dir}" ]]; then
    printf '%s\n' "refusing existing shared endpoint pool: ${output_dir}" >&2
    exit 2
fi
mkdir -p "$(dirname "${output_dir}")"

"${python_bin}" - "${pool_root}" "${cohort_config}" <<'PY'
import json
from pathlib import Path
import sys

output_root = Path(sys.argv[1])
config_path = Path(sys.argv[2])
config = json.loads(config_path.read_text(encoding="utf-8"))
readme = output_root / "README.md"
try:
    with readme.open("x", encoding="utf-8") as stream:
        groups = json.dumps(config["cell_groups"], sort_keys=True)
        stream.write(
            "# Shared endpoint prior pools\n\n"
            "Each cell directory is an independent fixed-endpoint dataset from 1,000 "
            "registered-prior attempts. A cell's group (train, validation, or test) "
            "comes from the shared cohort config; per-dataset 90/10 ID arrays are schema "
            "fields and do not define the shared model split. Missing source files produce "
            "a not_attempted record with zero attempted candidates.\n\n"
            f"Groups: {groups}.\n\n"
            "Configuration: configs/joule_mj1_endpoint_sbi_shared.json.\n"
        )
except FileExistsError:
    pass
PY

missing_sources=()
for source_path in \
    "${candidate_spec}" \
    "${interval_index}" \
    "${checkpoint_path}" \
    "${native_state_path}" \
    "${observation_path}"; do
    if [[ ! -f "${source_path}" ]]; then
        missing_sources+=("${source_path}")
    fi
done

if [[ "${#missing_sources[@]}" -gt 0 ]]; then
    mkdir -p "${output_dir}"
    "${python_bin}" - \
        "${output_dir}" "${cell_id}" "${group}" "${candidate_count}" \
        "${sampling_mode}" "${prior_seed}" "${rpt_cycle}" \
        "${source_11d_role}" "${source_7d_role}" "${source_7d_draw_index}" \
        "${candidate_spec}" "${checkpoint_path}" "${native_state_path}" \
        "${interval_index}" "${observation_path}" "${missing_sources[@]}" <<'PY'
import json
from pathlib import Path
import sys

(output_dir, cell_id, group, candidate_count, sampling_mode, prior_seed,
 rpt_cycle, source_11d_role, source_7d_role, source_7d_draw_index,
 candidate_spec, checkpoint, native_state, interval_index,
 observation, *missing) = sys.argv[1:]
output = Path(output_dir)
record = {
    "status": "not_attempted",
    "cell_id": int(cell_id),
    "group": group,
    "rpt_cycle": int(rpt_cycle),
    "expected_attempt_count": int(candidate_count),
    "actual_attempt_count": 0,
    "sampling_mode": sampling_mode,
    "prior_seed": int(prior_seed),
    "source_11d_role": source_11d_role,
    "source_7d_role": source_7d_role,
    "source_7d_draw_index": int(source_7d_draw_index),
    "source_paths": {
        "candidate_spec": candidate_spec,
        "checkpoint": checkpoint,
        "native_state": native_state,
        "interval_index": interval_index,
        "observation_qv": observation,
    },
    "missing_source_paths": missing,
    "attempts_created": False,
    "note": "No candidate was sampled or forwarded because required source input was unavailable.",
}
(output / "not_attempted.json").write_text(
    json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
)
(output / "README.md").write_text(
    f"# Endpoint shared pool: cell {cell_id}\n\n"
    f"- Group: {group}.\n"
    f"- Status: not_attempted; expected attempts: {candidate_count}; actual attempts: 0.\n"
    f"- Prior mode/seed: {sampling_mode} / {prior_seed}.\n"
    "- At least one required source file was unavailable. No candidate attempts or "
    "synthetic forward_failed rows were fabricated.\n"
    "- See not_attempted.json for exact source paths and missing inputs.\n",
    encoding="utf-8",
)
PY
    cat "${output_dir}/not_attempted.json"
    exit 0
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

recover_flag=()
max_crash_attempts=1
if [[ "${BETABATTERY_RECOVER_CRASHED_PROGRESS:-0}" == "1" ]]; then
    recover_flag=(--recover-crashed-progress)
    max_crash_attempts=3
fi

attempt_num=1
while true; do
    set +e
    "${python_bin}" -u scripts/joule_mj1_endpoint_sbi_dataset.py \
        --config "${code_root}/configs/joule_mj1_cccv_simulation.json" \
        --candidate-spec "${candidate_spec}" \
        --checkpoint "${checkpoint_path}" \
        --interval-index "${interval_index}" \
        --output-dir "${output_dir}" \
        --data-root "${source_root}/data" \
        --results-root "${source_root}/results" \
        --candidate-count "${candidate_count}" \
        --sampling-mode "${sampling_mode}" \
        --prior-seed "${prior_seed}" \
        "${recover_flag[@]}"
    dataset_rc=$?
    set -e
    if [[ "${dataset_rc}" -eq 0 ]]; then
        break
    fi
    if [[ "${BETABATTERY_RECOVER_CRASHED_PROGRESS:-0}" == "1" && "${dataset_rc}" -eq 139 && "${attempt_num}" -lt "${max_crash_attempts}" && ! -e "${output_dir}" && -f "${output_dir}.progress/attempts.jsonl" && ! -e "${output_dir}.progress/failure_report.json" ]]; then
        printf '%s\n' "crash recovery attempt ${attempt_num} hit SIGSEGV (139); reopening abrupt-crash ledger without retrying failed candidate" >&2
        attempt_num=$((attempt_num + 1))
        recover_flag=(--recover-crashed-progress)
        continue
    fi
    exit "${dataset_rc}"
done

"${python_bin}" - "${output_dir}" "${group}" "${candidate_spec}" \
    "${checkpoint_path}" "${native_state_path}" "${interval_index}" \
    "${source_11d_role}" "${source_7d_role}" "${source_7d_draw_index}" <<'PY'
import json
import os
from pathlib import Path
import sys

(output_dir, group, candidate_spec, checkpoint, native_state, interval_index,
 source_11d_role, source_7d_role, source_7d_draw_index) = sys.argv[1:]
output = Path(output_dir)
summary = json.loads((output / "smoke_summary.json").read_text(encoding="utf-8"))
manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
native = json.loads((output / "native_condition.json").read_text(encoding="utf-8"))
prior_report = summary["prior_report"]
relative = lambda path: os.path.relpath(path, output)
readme = f"""# Endpoint shared prior pool: cell {native['cell_id']}

- Group: {group}.
- Scope: RPT{native['rpt_cycle']}, registered p_phys prior, {summary['candidate_count_requested']} fixed attempts, prior seed {prior_report['seed']}.
- Outcome: {summary['success_count']} completed, {manifest['forward_failed_count']} forward failures, {manifest['state_mapping_failed_count']} state-mapping failures, {manifest['configuration_error_count']} configuration errors. No attempt was retried, refilled, or replaced.
- The dataset's stored 90/10 train_ids/validation_ids are schema-compatible fields only. Every successful row belongs to this cell's {group} endpoint group in the shared model split; do not train/select using a per-pool split.
- Source 11D role: {source_11d_role}; source 7D role/draw: {source_7d_role} / {source_7d_draw_index}. Fixed 7D coordinates: {native['seven_d_log10_values']}.
- Native context: native_condition.json; source checkpoint: {relative(checkpoint)}; source state: {relative(native_state)}; interval index: {relative(interval_index)}; candidate spec: {relative(candidate_spec)}.
- Source identity and measured Q=0 event remain unverified; source_matched remains false. This pool does not establish parameter truth or scientific acceptance.

Records: manifest.json, attempts.json, completed_samples.npz, smoke_summary.json, measured_condition_qv.npy, and sample_diagnostics.json.
"""
with (output / "README.md").open("x", encoding="utf-8") as stream:
    stream.write(readme)
PY
