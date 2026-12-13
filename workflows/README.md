# BetaBattery T3 team workflows

Supported deploy variants are `betabattery-team-v242` and `betabattery-team-v25`. Both are
manual-only (`resumeAfter: []`). Deploy bundles pure TypeScript sources into a self-contained
workflow because T3 loads every top-level `.ts` file in its workflow directory as a workflow.

```sh
node workflows/deploy.mjs --variant=v25 --check
node workflows/deploy.mjs --variant=v25
node workflows/deploy.mjs --variant=v242 --check
```

`--check` bundles sources and runs `node --check`; it writes no deployed file or manifest. V2.5
uses its own workflow name and store namespace, so it does not replace the V2.4.2 workflow entry.

## V2.5 architecture

`research-team-v25.ts` is the workflow entry. Deploy inlines the contract, model policy, quota,
Slurm, and coordinator-core helpers.

- **Frozen dispatch contract**: Advisor initial advice → Leader JSON `TaskContract` + `RoundPlan` →
  Advisor alignment → Leader signoff. The workflow validates both, including canonical worktree
  collision checks. A bounded divergence loop can revise them; invalid alignment stops before any
  Worker call. The accepted contract/digest is stored at `betabattery/team-v25/<runId>/contract/<round>`.
  Worker briefs are rendered only from the frozen contract with `renderFrozenWorkerBrief`.
- **Live model-call binding**: every model turn first waits for a bound receipt produced by
  `t3_thread_configure` plus `t3_thread_read`. V2.5 requires non-empty `runId`, `round`, `gate`, and
  `seatId`, exact thread/worktree/model options, a non-snoozed thread, and `0 <= age < maxFreshMinutes`.
  Missing identity fields are rejected rather than filled in.
- **Failure inspection**: failed `agent.try` calls wait at
  `failure-inspect/<round>/<index>/<threadId>`. The coordinator reads live thread errors/messages
  and binds the attempt, run, round, gate, seat, instance, billing pool, thread, worktree, wrapper
  reason, raw error, timestamp, and source. Only `provider_quota` enters same-thread recovery.
  Disk/resource quota, test failure, stale attempt, wrong instance, and disconnect park at failure
  evidence with zero model migrations and zero extra paid calls.
- **Quota recovery**: worker recovery keeps the same thread/worktree and requires exact
  configure/readback plus fresh availability evidence. Leader reset `<=5h` uses durable sleep;
  `>5h` follows the configured seat policy; unknown reset waits for an external availability
  signal. Advisor can route Sol to Neon or park. Reviewer waits or parks without an unauthorized
  replacement. API turns need an atomic run-scoped reservation; defaults are `paidRun:false` and
  `paidCallAllowance:0`.
- **Watcher and durable delivery**: `scripts/t3_team_coordinator.ts` polls T3 run/store state on a
  local short cycle (`--poll-ms` default `1000`). `<runId>.lease.json` has a heartbeat and monotonically
  increasing fencing epoch; takeover is allowed only after expiry. `<runId>.outbox.json` persists
  the exact signal ID and payload before calling T3. Restart replay uses those stored values. The
  coordinator ACKs only after `runShow` reports the wait step completed. Events append to
  `<runId>.events.ndjson` with emitted/ACK times, latency, lease epoch, and contract digest.
  `--benchmark-summary` reports p50/p95/max latency, ACK count, timeouts, and missed events.
- **Receipt bridge**: `scripts/t3_receipt_bridge.ts` makes read-only ACP-MCP calls, stores bound
  receipts locally, and publishes to the workflow store. Failed publication leaves
  `publishedToStore:false`; a later pass republishes the exact cached receipt and marks it true
  only after success.
- **Slurm boundary**: a frozen contract/request is checked against `sinfo`, `sacctmgr`, and
  `squeue`. The coordinator persists a `SlurmSubmissionRecord` intent before `sbatch`, pins
  `CPUcompute`, one node/task/core, `--no-requeue`, single-thread environment variables, job/time
  budgets, output uniqueness, atomic completion, and non-sealed paths/aliases. Uncertain submission
  results are reconciled by exact name/comment matches and are never resubmitted automatically.
  Terminal polls are rate-limited by `--slurm-poll-seconds` (default `600`) and require a top-level
  successful `sacct` row plus a non-empty completed artifact. The workflow makes no LLM calls while
  waiting at `slurm-terminal/<round>/<jobKey>`.
- **Review and closure**: the coordinator checks the Reviewer worktree is clean and pins review to
  the verified integration commit. Scope-classified findings preserve `out_of_scope_pending` items
  and block closure while any remain; P0/P1 in-round findings block advancement. Closure requires
  a completed issue state, explicit authorization, matching `repo-verified`, and a non-force
  `push-receipt` for the reviewed commit. `autoCommentEnabled` defaults to false.
- **Smoke**: `mode:"smoke"` makes zero LLM, GitHub, or paid calls. It defaults to 20 rounds and
  five real T3 machine-wait transitions per round. Optional Slurm, wrapper-failure, scripted-turn,
  and review-finding fixtures add transitions without invoking Slurm or agents.

## Runtime limits

The local T3 CLI v0.1.15 has no `t3 thread configure` command. This implementation makes no webhook
claim: the watcher is a local process, not a serverless callback. Model configuration is read-only
through ACP-MCP when the T3-provided `T3_ACP_MCP_*` environment is present; without it the
coordinator fails closed. A `schedule_task` lease-watchdog can be configured to relaunch/renew the
watcher, but this code does not create that schedule automatically or guarantee remote notification.

## Start and watch

Start a new run with explicit thread/worktree bindings and the task's full payload:

```sh
t3 workflow start betabattery-team-v25 --key <task>-<round> --input '<payload JSON>' --json
node scripts/t3_team_coordinator.ts --run <runId> --watch --config <coordinator-config.json> --json --benchmark-summary
```

When running inside an ACP-MCP-capable T3 thread, the bridge may run separately:

```sh
node scripts/t3_receipt_bridge.ts --run <runId> --watch --json
```

The coordinator config may provide verification commands, an isolated integration worktree,
receipts, approval receipts, and `slurmBinDir` (fake CLI directory for tests or an approved real
Slurm path). This implementation task submits no real Slurm jobs.

## Migration and rollback

1. Run both deploy checks. V2.5 deploys to `betabattery-team-v25.ts`; V2.4.2 remains a separate
   target and active runs stay bound to their original workflow.
2. Start V2.5 with a new run ID. Its workflow state, paid counters, receipt keys, outbox, event log,
   and Slurm ledger are isolated by namespace/run ID.
3. To roll back, stop the V2.5 watcher and preserve its outbox, event log, lease, paid counter, and
   Slurm job IDs for later reconciliation. Start a separate V2.4.2 run if needed; do not switch an
   existing run across versions or replay V2.5 events into V2.4.2.
4. Deploying V2.4.2 does not remove the V2.5 target. Restore retired source entry points only from
   Git history after checking their original contracts; they are no longer deploy variants.

## Single-Leader Multi-Issue Architecture (V2.5 Slice 3)

Slice 3 replaces flat pre-created role slots and external coordinator polling with a **tree topology (`1 GitHub Issue = 1 Independent Worktree = 1 Top-Level Leader Thread`)**:

- **Leader = Top-Level Thread**: Launched via `t3_thread_launch` (`antigravity/gemini-4-neon`, `thought_level: "high"`) on `feat/issue-<N>` branched from `targetDevBranch` (e.g. `feat/digital-twin`).
- **Native Subagents (`relationshipToParent: "subagent"`)**: Leader spawns Advisor (`codex/gpt-6.2-sol`, `reasoningEffort: "xhigh"`), `N` parallel write-isolated Workers (`codex/gpt-6-luna`, `reasoningEffort: "max"`), and cross-family Reviewer (`claudeAgent/deepseek-v4-flash`, `effort: "high"`) directly via `delegate_task`. T3 Code natively wakes Leader on child completion.
- **Durable Ledger & Watchdog**: `betabattery-team-v25` runs in `mode: "leader-ledger"` bound to the single Leader `threadId`, enforcing `validateTaskContract` (`subtasks` write isolation), `validateProtocolAlignment`, `validateSingleLeaderSubagentTree`, `SlurmSubmissionRecord` preauthorization/idempotency (`CPUcompute`, 1 core, `--no-requeue`, single-thread env, non-sealed targets), cross-family `validateScopeClassifiedReview`, `round-checkpoint/<N>` every 3 rounds, structured GitHub Issue stage summaries, checkpoint resume via `priorRunId`, and `validateMergeAndCloseGate` (non-force merge back to `targetDevBranch`).

### Web Gemini / ChatGPT T3 MCP Parallel Multi-Issue Launch Templates

Paste/invoke one `t3_thread_launch` call per GitHub Issue from the Web MCP client to spin up parallel autonomous teams with zero shared-worktree collisions:

```json
// Launch Issue #N (e.g. Issue #35)
{
  "tool": "t3_thread_launch",
  "arguments": {
    "projectId": "<BetaBattery projectId>",
    "title": "Issue #35 · <short title> (Leader Neon High)",
    "runtimeMode": "full-access",
    "modelSelection": {
      "provider": "antigravity",
      "instanceId": "antigravity",
      "model": "gemini-4-neon",
      "options": { "thought_level": "high" }
    },
    "workspaceStrategy": {
      "type": "worktree",
      "branch": "feat/issue-35",
      "baseRef": "feat/digital-twin",
      "startFromOrigin": false
    },
    "message": "You are the Top-Level Leader for BetaBattery Issue #35 on branch feat/issue-35 (targetDevBranch=feat/digital-twin).\n1) Keep paidRun=false (paidCallAllowance=0) and NEVER touch test48, heldout 6 cells, sac, /home/zxsun/BetaBattery, or active V2.4.2 run 2fa9a96e.\n2) Start durable ledger run: t3 workflow start betabattery-team-v25 --key issue-35-leader --json --input '{\"payloadVersion\":1,\"taskId\":\"issue-35\",\"mode\":\"leader-ledger\",\"baseSha\":\"<HEAD_SHA>\",\"branch\":\"feat/issue-35\",\"targetDevBranch\":\"feat/digital-twin\",\"issueKey\":\"35\",\"autoCommentEnabled\":true,\"leader\":{\"seat\":\"neonHigh\",\"threadId\":\"<THIS_THREAD_ID>\",\"worktree\":\"<THIS_WORKTREE>\"}}'.\n3) Per round: delegate_task Advisor (codex/gpt-6.2-sol reasoningEffort=xhigh) for protocol alignment -> freeze TaskContract with write-isolated subtasks[] (carrying any unresolved pendingOverallItems) -> signal leader-contract/<round> -> delegate_task N parallel Workers (codex/gpt-6-luna reasoningEffort=max) to implement, unit-test, run solver-free preflight, submit pre-authorized single-core CPUcompute Slurm (--cpus-per-task=1 --no-requeue, OMP/OPENBLAS/MKL_NUM_THREADS=1), monitor squeue/sacct, and verify atomic outputs -> signal leader-slurm/<round> -> integrate Worker commits cleanly in feat/issue-35 and run regressions -> delegate_task cross-family Reviewer (claudeAgent/deepseek-v4-flash effort=high, isolation=\"worktree\", read-only) returning findings + resolvedPendingItems -> signal leader-review/<round> (including mergeVerifiedJson after non-force merge onto feat/digital-twin when closing) to post GitHub stage summary and close Issue #35.\n4) Repeat while out_of_scope_pending or P0/P1 remain; pause every 3 rounds at round-checkpoint/<round>."
  }
}
```

```json
// Launch Issue #M in parallel (e.g. Issue #36 — completely isolated worktree & Leader thread)
{
  "tool": "t3_thread_launch",
  "arguments": {
    "projectId": "<BetaBattery projectId>",
    "title": "Issue #36 · <short title> (Leader Neon High)",
    "runtimeMode": "full-access",
    "modelSelection": {
      "provider": "antigravity",
      "instanceId": "antigravity",
      "model": "gemini-4-neon",
      "options": { "thought_level": "high" }
    },
    "workspaceStrategy": {
      "type": "worktree",
      "branch": "feat/issue-36",
      "baseRef": "feat/digital-twin",
      "startFromOrigin": false
    },
    "message": "<Same single-Leader prompt with issueKey=36, branch=feat/issue-36, key=issue-36-leader>"
  }
}
```

## Verification

```sh
node --test tests/test_t3_team_workflows.ts
node workflows/deploy.mjs --variant=v25 --check
node workflows/deploy.mjs --variant=v242 --check
git diff --check
```

Tests use isolated temporary repositories and mock T3/ACP/Slurm CLIs. They do not run real model
calls, write to GitHub, invoke webhooks, or submit/cancel real Slurm jobs.
