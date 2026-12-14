#!/usr/bin/env bash
set -euo pipefail

if [[ "${SLURM_CPUS_PER_TASK:-}" != "1" ]]; then
  echo "expected SLURM_CPUS_PER_TASK=1, got ${SLURM_CPUS_PER_TASK:-unset}" >&2
  exit 2
fi

: "${BETABATTERY_WORKTREE:?set BETABATTERY_WORKTREE to the reviewed worktree}"
: "${BETABATTERY_DATA_DIR:?set BETABATTERY_DATA_DIR}"
: "${BETABATTERY_RESULTS_DIR:?set BETABATTERY_RESULTS_DIR}"
: "${BETABATTERY_CONTROL_OUTPUT:?set BETABATTERY_CONTROL_OUTPUT}"
: "${BETABATTERY_PYTHON:?set BETABATTERY_PYTHON to the pp interpreter}"

usage() {
  echo "usage: $0 contrast1|contrast2|contrast2_matched [--skip-preflight]" >&2
  echo "       $0 [--skip-preflight] contrast1|contrast2|contrast2_matched" >&2
}

contrast=
skip_preflight=0
for arg in "$@"; do
  case "$arg" in
    contrast1|contrast2|contrast2_matched)
      if [[ -n "$contrast" ]]; then
        usage
        exit 2
      fi
      contrast=$arg
      ;;
    --skip-preflight)
      if [[ "$skip_preflight" -ne 0 ]]; then
        usage
        exit 2
      fi
      skip_preflight=1
      ;;
    *)
      usage
      exit 2
      ;;
  esac
done

if [[ -z "$contrast" ]]; then
  usage
  exit 2
fi

case "$contrast" in
  contrast1)
    preflight_flag=--preflight-contrast1
    run_flag=--run-contrast1
    plan_key=plan
    ;;
  contrast2)
    preflight_flag=--preflight-contrast2
    run_flag=--run-contrast2
    plan_key=pre_solve_fixed_plan
    ;;
  contrast2_matched)
    preflight_flag=--preflight-contrast2-matched
    run_flag=--run-contrast2-matched
    plan_key=pre_solve_fixed_plan
    ;;
esac

cd "$BETABATTERY_WORKTREE"
export PYTHONPATH=src:.
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

if [[ "$skip_preflight" -eq 1 ]]; then
  preflight_path="$BETABATTERY_CONTROL_OUTPUT/preflight.json"
  if [[ ! -f "$preflight_path" || ! -r "$preflight_path" || ! -s "$preflight_path" ]]; then
    echo "--skip-preflight requires a readable, non-empty preflight.json: $preflight_path" >&2
    exit 2
  fi
  if ! "$BETABATTERY_PYTHON" -c 'import json, sys; p=json.load(open(sys.argv[1], encoding="utf-8")); key=sys.argv[2]; sys.exit(0 if isinstance(p, dict) and p.get("status") == "passed" and p.get("cell_id") == 8 and isinstance(p.get(key), dict) else 1)' "$preflight_path" "$plan_key"; then
    echo "--skip-preflight requires valid preflight.json with status=passed, cell_id=8, and a $plan_key object: $preflight_path" >&2
    exit 2
  fi
else
  "$BETABATTERY_PYTHON" scripts/joule_mj1_round5_controls.py \
    "$preflight_flag" \
    --data-root "$BETABATTERY_DATA_DIR" \
    --results-root "$BETABATTERY_RESULTS_DIR" \
    --output-dir "$BETABATTERY_CONTROL_OUTPUT"
fi

exec "$BETABATTERY_PYTHON" scripts/joule_mj1_round5_controls.py \
  "$run_flag" \
  --data-root "$BETABATTERY_DATA_DIR" \
  --results-root "$BETABATTERY_RESULTS_DIR" \
  --output-dir "$BETABATTERY_CONTROL_OUTPUT"
