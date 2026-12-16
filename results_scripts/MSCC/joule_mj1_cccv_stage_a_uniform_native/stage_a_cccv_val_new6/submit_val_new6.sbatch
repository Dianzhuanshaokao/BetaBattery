#!/usr/bin/env bash
#SBATCH --job-name=joule31_val_new6
#SBATCH --partition=CPUcompute
#SBATCH --exclude=c8
#SBATCH --array=0-5%6
#SBATCH --cpus-per-task=1
#SBATCH --time=48:00:00
#SBATCH --no-requeue
#SBATCH --mail-type=END,FAIL
#SBATCH --output=/home/zxsun/BetaBattery/results/MSCC/joule_mj1_cccv_stage_a_uniform_native/stage_a_cccv_val_new6/slurm_logs/%x-%A_%a.out
#SBATCH --error=/home/zxsun/BetaBattery/results/MSCC/joule_mj1_cccv_stage_a_uniform_native/stage_a_cccv_val_new6/slurm_logs/%x-%A_%a.err

set -euo pipefail
WORKTREE_DIR=/home/zxsun/.t3/worktrees/BetaBattery/t3-a9420d60-c75715fbde6410f0
DATA_ROOT=/home/zxsun/BetaBattery/data
RESULTS_ROOT=/home/zxsun/BetaBattery/results
ATTEMPT_ID=stage_a_cccv_val_new6
RUN_ROOT="${RESULTS_ROOT}/MSCC/joule_mj1_cccv_stage_a_uniform_native/${ATTEMPT_ID}"
export BETABATTERY_DATA_DIR="${DATA_ROOT}"
export BETABATTERY_RESULTS_DIR="${RESULTS_ROOT}"
export PYTHONPATH="${WORKTREE_DIR}/src:${WORKTREE_DIR}"
cd "${WORKTREE_DIR}"

CELL_INDEX="${SLURM_ARRAY_TASK_ID:?numeric Slurm array index required}"
CELL_ID="$(conda run -n pp python -c 'import json,sys; rows=json.load(open(sys.argv[1], encoding="utf-8"))["cell_roster"]; print(next(row["cell_id"] for row in rows if row["array_index"] == int(sys.argv[2])))' "${RUN_ROOT}/manifest.json" "${CELL_INDEX}")"
CELL_DIR="${RUN_ROOT}/cell_${CELL_ID}"
NO_PROGRESS_TIMEOUT_SECONDS=2700
WATCHDOG_POLL_SECONDS=60

run_segment() {
  local age="$1"
  local progress_file="${CELL_DIR}/segment_progress_rpt_${age}.jsonl"
  local stdout_file="${RUN_ROOT}/cell_${CELL_ID}_segment_rpt_${age}.log"
  local pending_dir="${CELL_DIR}/rpt_${age}_pending"
  local incomplete_dir="${CELL_DIR}/rpt_${age}_incomplete"
  local accepted_dir="${CELL_DIR}/rpt_${age}"
  if [[ -e "${stdout_file}" || -e "${accepted_dir}" || -e "${pending_dir}" || -e "${incomplete_dir}" ]]; then
    echo "RPT${age} output already exists; automatic retries are disabled" >&2
    return 73
  fi
  local now last_progress last_mtime current_mtime rc
  now="$(date +%s)"
  last_progress="${now}"
  last_mtime=0
  setsid conda run -n pp env PYTHONPATH="${PYTHONPATH}" python \
    "${RUN_ROOT}/run_one_stage_a_val_new6.py" \
    run-one \
    --attempt-id "${ATTEMPT_ID}" \
    --index "${CELL_INDEX}" \
    --rpt-age "${age}" \
    --data-dir "${BETABATTERY_DATA_DIR}" \
    --results-dir "${BETABATTERY_RESULTS_DIR}" \
    >"${stdout_file}" 2>&1 &
  local child_pid=$!
  while kill -0 "${child_pid}" 2>/dev/null; do
    sleep "${WATCHDOG_POLL_SECONDS}"
    now="$(date +%s)"
    current_mtime=0
    if [[ -f "${progress_file}" ]]; then
      current_mtime="$(stat -c %Y "${progress_file}" 2>/dev/null || echo 0)"
    fi
    if (( current_mtime > last_mtime )); then
      last_mtime="${current_mtime}"
      last_progress="${now}"
    fi
    if (( now - last_progress > NO_PROGRESS_TIMEOUT_SECONDS )); then
      echo "watchdog timeout: RPT${age} produced no progress for ${NO_PROGRESS_TIMEOUT_SECONDS}s" | tee -a "${stdout_file}" >&2
      kill -TERM -- "-${child_pid}" 2>/dev/null || true
      sleep 30
      kill -KILL -- "-${child_pid}" 2>/dev/null || true
      if wait "${child_pid}"; then rc=0; else rc=$?; fi
      if [[ -d "${pending_dir}" && ! -e "${incomplete_dir}" ]]; then mv "${pending_dir}" "${incomplete_dir}"; fi
      printf '{"status":"failed","rpt_age":%s,"reason":"no_progress_timeout","timeout_seconds":%s,"exit_code":%s}\n' "${age}" "${NO_PROGRESS_TIMEOUT_SECONDS}" "${rc}" > "${RUN_ROOT}/cell_${CELL_ID}_watchdog_rpt_${age}.json"
      return 124
    fi
  done
  if wait "${child_pid}"; then
    return 0
  else
    rc=$?
    if [[ -d "${pending_dir}" && ! -e "${incomplete_dir}" ]]; then mv "${pending_dir}" "${incomplete_dir}"; fi
    return "${rc}"
  fi
}

for age in 100 200 300 400; do
  run_segment "${age}"
done
