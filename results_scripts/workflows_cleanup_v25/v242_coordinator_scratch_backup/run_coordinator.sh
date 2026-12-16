#!/usr/bin/env bash
set -euo pipefail

# Dedicated V2.4.2 coordinator entry wrapper.
# Run ONLY inside a dedicated T3 coordinator thread or T3 schedule_task
# with supported T3_ACP_MCP_* environment variables (never the research main session).

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
V242_REPO="/home/zxsun/.t3/worktrees/BetaBattery/fix-t3-v241-autohandoff-e7497b5861a84f4f"
COORD_SCRIPT="${V242_REPO}/scripts/t3_team_coordinator.ts"
BRIDGE_SCRIPT="${V242_REPO}/scripts/t3_receipt_bridge.ts"
CONFIG_FILE="${SCRIPT_DIR}/coordinator_config.json"
VALIDATOR="${SCRIPT_DIR}/validate_v242_readiness.mjs"

usage() {
  cat <<'EOF'
Usage:
  run_coordinator.sh --check
  run_coordinator.sh --run <runId> [--once | --watch] [--state-dir <dir>] [--extra-args...]
EOF
}

if [[ "${1:-}" == "--check" ]]; then
  exec node "${VALIDATOR}"
fi

if [[ "${1:-}" != "--run" || -z "${2:-}" ]]; then
  usage >&2
  exit 2
fi

RUN_ID="$2"
shift 2

if [[ -z "${T3_ACP_MCP_NODE:-}" || -z "${T3_ACP_MCP_ENDPOINT:-}" || -z "${T3_ACP_MCP_AUTHORIZATION:-}" ]]; then
  echo "ERROR: Missing T3_ACP_MCP_NODE/ENDPOINT/AUTHORIZATION. Must run in a supported T3 coordinator context." >&2
  exit 3
fi

if [[ ! -f "${COORD_SCRIPT}" || ! -f "${BRIDGE_SCRIPT}" ]]; then
  echo "ERROR: V2.4.2 coordinator/bridge scripts not found under ${V242_REPO}" >&2
  exit 4
fi

exec node "${COORD_SCRIPT}" \
  --run "${RUN_ID}" \
  --config "${CONFIG_FILE}" \
  --json \
  "$@"
