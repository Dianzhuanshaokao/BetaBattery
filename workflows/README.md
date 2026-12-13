# T3 durable team workflow (V2)

Manual-only, five-seat closed loop for BetaBattery. It coordinates T3 threads; it does not
run science, submit Slurm jobs, configure models by itself, read issues by itself, or push.
Those actions remain explicit controller gates with evidence. No triggers, no fallback models.

## Files

| File | Role |
|---|---|
| `model-policy.ts` | **Single source of truth** for the five seats, worker priority, quota thresholds, advisor rules, reviewer check, final-push gate. Pure functions. |
| `team-loop.ts` | Pure validation of worker evidence, review evidence, issue state, repo state, round transitions, push request. |
| `research-team.ts` | T3 durable workflow `betabattery-team-v2`; manual-only, `resumeAfter: []`. |
| `slurm-bridge.ts` | Pure planner/parser for an **existing** Slurm job id; never submits or cancels. |
| `deploy.mjs` | Inlines the three workflow modules into one self-contained file under `~/.t3/workflows`, refusing to overwrite a different file. |

## Allowed seats (exact)

| Seat id | instanceId | model | options |
|---|---|---|---|
| `solXhigh` | `codex` | `gpt-6.2-sol` | `reasoningEffort=xhigh` |
| `neonHigh` | `antigravity` | `gemini-4-neon` | `thought_level=high` |
| `lunaMax` | `codex` | `gpt-6-luna` | `reasoningEffort=max` |
| `hydrogenHigh` | `antigravity` | `gemini-4-hydrogen` | `thought_level=high` |
| `deepseekFlashHigh` | `claudeAgent` | `deepseek-v4-flash` | `effort=high` |

Default Leader `neonHigh`; replacement `solXhigh`; Advisor `solXhigh` (fallback `neonHigh`).
Worker order `lunaMax > hydrogenHigh > deepseekFlashHigh`. Reviewer model must differ from the
current Leader model. Invalid/missing options fail closed.

## Deploy

```sh
node workflows/deploy.mjs --check   # build + node --check, print hashes, write nothing
node workflows/deploy.mjs           # write ~/.t3/workflows/betabattery-team-v2.ts
```

The deployed file is generated because every top-level `.ts` in `~/.t3/workflows` is loaded as a
workflow definition; helper modules there would be rejected. A manifest with source/output
SHA-256 is written next to it. Existing smoke workflows are never overwritten.

## Manual start (do not run in this task)

```sh
t3 workflow start betabattery-team-v2 --key <task>-<round> --input '<payload JSON>'
```

`dryRun: true` performs policy self-checks with no agent, wait or model call. Real mode requires
the controller gates below.

## Runtime boundaries (verified locally)

- **Model configuration is not available inside `agent.try`.** Continuation accepts only
  `{thread, brief, timeout}`; changing a thread's model requires the T3 connector
  `t3_thread_configure` (the `t3 thread` CLI in v0.1.15 has no configure subcommand). The
  workflow therefore waits for a verification event after the controller configures each thread.
  It never claims to migrate a model automatically.
- **Issue state is read by the connector** (`read_issue`, `comment_on_issue`, `set_issue_state`).
  The workflow accepts only `source: "connector:read_issue"` and never a model claim. Direct
  in-workflow issue access was not verified, so it is not used.
- **Git operations and the final push are controller actions.** The workflow emits a
  `finalPushRequest` (`force:false`, stable key); the controller verifies clean tree/ancestry and
  performs exactly one non-force push. It never pushes before closure, authorization and review.
- **`squeue --wait`** is used only if the controller has confirmed local support; terminal state
  always comes from `sacct`. Neither command is executed by the workflow.

## Controller gates (signal with `t3 workflow signal`)

All verification events must be produced by `t3_thread_configure`/`t3_thread_read` or a
connector read, not by the model. Shape:

```json
{"threadId":"...","worktree":"/abs/path","modelSelection":{"instanceId":"...","model":"...","options":[{"id":"...","value":"..."}]},"checkedAt":"2026-12-10T12:00:00Z","source":"t3_thread_configure:read"}
```

| Wait name | Payload |
|---|---|
| `verify/leader/<round>` | verification event for the Leader thread (seat `neonHigh`/`solXhigh`) |
| `leader-plan/<round>` | answer from the Leader agent (JSON plan) — not a signal |
| `verify/worker/<round>/<i>` | verification event for that worker seat/thread/worktree |
| `worker-evidence/<round>` | `{"workers":[{"seat","threadId","worktree","commitSha","tests":[{"command","exitCode"}],"changedFiles":[],"note":""}]}` from real worktrees/tests |
| `integration/<round>` | `{"commitSha":"<40 hex>","threadId":"optional"}` after Leader integrates writes |
| `verify/reviewer/<round>` | verification event for the separate read-only reviewer thread |
| `verify/advisor/<round>` | verification event for the Advisor thread |
| `issue-state/<round>` | `{"source":"connector:read_issue","key":"...","state":"open|closed","observedAt":"ISO","url":"..."}` |
| `final-authorization` | `{"authorized":true,"issueKey":"...","commitSha":"<40 hex>","branch":"feat/t3-team-workflow"}` |
| `repo-verified` | `{"branch":"...","headSha":"<40 hex>","clean":true,"ancestryOk":true,"uncommitted":0}` |

Worker quota handling is a controller loop: keep the same thread and worktree, verify actual
quota failure, configure the next allowed worker model with `t3_thread_configure`, read it back,
then resume with a new agent step. Do not retry the blocked model and do not create a replacement
thread. Leader/Advisor quota rules are encoded in `model-policy.ts` (≤5h durable sleep, >5h routing
heuristic switch, unknown reset waits; Advisor Sol-blocked falls back to Neon High and is labelled
non-independent when it matches the Leader model).

## Slurm bridge

```ts
terminalVerificationPlan(jobId, {sacct: true, squeueWait: false})
// => ["sacct","-n","-P","-j",jobId,"--format=JobIDRaw,State,ExitCode"]
parseSacctOutput(stdout)      // terminal only from COMPLETED/FAILED/CANCELLED/TIMEOUT/...
bridgeSignalPayload({...})   // throws for non-terminal state
signalCommand({runId, waitName, payload})
```

No submission, cancellation or high-frequency polling is implemented. If `sacct` or local
`squeue --wait` support cannot be verified, the bridge fails closed and the documented global
wait rule applies.

## V2.1 (`betabattery-team-v21`)

V2 remains deployed unchanged. V2.1 adds `quota-evidence.ts` and
`research-team-v21.ts`; deploy it with:

```sh
node workflows/deploy.mjs --variant=v21 --check
node workflows/deploy.mjs --variant=v21
```

- **Preflight before every agent call**: a fresh `preflight/<label>` event must name the exact
  seat, threadId, worktree, raw provider error, explicit verified/unknown reset and be ≤15 min old.
  No seat is assumed available from a catalog.
- **Blocked path** (`blockedPath: true`): requires both `neonHigh` and `solXhigh` blocked with raw
  errors; stores preflight, roles, threads and worktrees; consumes the existing Slurm terminal
  proof; posts one deduped issue comment (native `T3.issues.comment`, otherwise a stored request +
  `issue-comment-receipt`), then waits on `quota-ready` until the earliest **verified** reset. On
  timeout it waits for fresh `quota-evidence-recheck`; it never assumes restoration. No agent is
  called while blocked.
- **Same-thread recovery**: a quota failure waits on `recovery/<round>/<index>` with a different
  allowed worker's available evidence plus a configure/readback verification of the SAME thread and
  worktree, then makes one bounded retry. Generic failures wait for thread-activity evidence.
- **Review**: pinned commit, reviewer model differs from current leader; P0/P1 stays blocking and
  prevents close/push. Advisor is called before the first plan and after review; `nextTasks` is
  persisted and passed to the next round.
- **Closure/push**: issue state comes from a real `T3.issues.read`, never a model claim. Final
  authorization must name the exact last reviewed commit; `repo-verified` must match it; a final
  `push-receipt` (non-force, remote SHA equal) is required before the run completes. No fixed
  three-round stop; a `round-checkpoint/<n>` pause is used for long loops.

V2.1 payload adds `issueProjectId/tracker/host/scope`, `preflight`, `blockedPath`, optional
`previousRunId`, `slurmJob`, `maxRounds`. See the start command in the run report.

## V2.2 (`betabattery-team-v22`)

Adds the API-billed `codex_2` seats without changing V2/V2.1 deployments:

| Seat | instance | model | options | pool |
|---|---|---|---|---|
| `solXhigh` | `codex` | `gpt-6.2-sol` | `reasoningEffort=xhigh` | subscription |
| `solApiXhigh` | `codex_2` | `gpt-6.2-sol` | `reasoningEffort=xhigh` (+ optional `serviceTier=default`) | API |
| `neonHigh` | `antigravity` | `gemini-4-neon` | `thought_level=high` | managed |
| `lunaMax` | `codex` | `gpt-6-luna` | `reasoningEffort=max` | subscription |
| `lunaApiMax` | `codex_2` | `gpt-6-luna` | `reasoningEffort=max` (+ optional `serviceTier=default`) | API |
| `hydrogenHigh` | `antigravity` | `gemini-4-hydrogen` | `thought_level=high` | managed |
| `deepseekFlashHigh` | `claudeAgent` | `deepseek-v4-flash` | `effort=high` | managed |

- Leader order `neonHigh > solXhigh > solApiXhigh`; the API leader requires both subscription
  routes blocked, real `available` API evidence, `paidRun:true` and a bounded
  `paidCallAllowance`. API existence alone is never availability.
- Workers `lunaMax > lunaApiMax (paid opt-in) > hydrogenHigh > deepseekFlashHigh`; when paid is
  disabled the API route is omitted, not treated as a mandatory fallback.
- Every API agent call is wrapped by `paid-check/<name>` and `paid-record/<name>`; no allowance
  means fail closed. Costs are call-bounded, not USD-metered. Engine built-in retry still exists.
- Reviewer distinctness is by **model**, so `solApiXhigh` vs `solXhigh` is not independent.
- `paidRun`/`paidCallAllowance` are payload fields; no automatic spend and no default paid launch.

```sh
node workflows/deploy.mjs --variant=v22 --check
node workflows/deploy.mjs --variant=v22
```

Dry run (no agent/wait/issue):

```sh
t3 workflow start betabattery-team-v22 --key <smoke-key> --input '<payload with dryRun:true>'
```

## V2.3 (`betabattery-team-v23`)

V2.3 fixes the real V2.2 replay defect: freshness is now evaluated only inside a
per-gate persisted step (`freshness/<gate>`), so a completed accepted gate is replayed from its
stored decision and is never invalidated by later wall-clock time. A **new** call uses a new gate
name; if its evidence is stale it waits for `preflight/<gate>/refresh/1` (bounded, unique) instead
of stopping.

- **Atomic paid reservation**: one store key holds `{used, calls}`; `store.entry(...).update`
  performs the read-modify-write in a store transaction. The update callback receives an `Option`,
  so V2.3 unwraps it before parsing and fails closed on malformed state. Reservation is idempotent
  per call label, so replay/engine retry cannot double-count. V2.3 starts from the resume checkpoint
  (3 of 5 for #34); reviewer DeepSeek High is unpaid.
- **Resume-at-review** (`mode:"resume-review"`, **experimental/resume-only**): requires the exact
  known #34 checkpoint (`previousRunId 2f2909b...`, commit `b03e075...`, project/scope/branch,
  consumed=3, matching provenance, and non-empty prior advisor/leader/worker evidence). A stable
  store lock rejects a second competing resume for the same checkpoint. It skips
  advisor-initial/leader-plan/worker, enters at `verify/reviewer`, then review → post-review
  advisor → leader decision → `closure-authorization` → **`repo-verified` before issue close** →
  native `issues.setState` + `issues.read` → deduped review/closure comments → `push-receipt`.
  V2.2 remains the general multi-round workflow; V2.3 normal mode is not claimed as a complete
  replacement.
- **Closure order**: leader decision first (prompt asks for a recommendation, not an action); close
  only with approve + no P0/P1 + explicit `closure-authorization` naming the exact reviewed commit
  and branch; verify repo clean/ancestry **before** close; verify closed via `issues.read`; no push
  on reject. The decision/advisor prompts receive task, issue, reviewed SHA and the prior checkpoint
  evidence.
- Deploy: `node workflows/deploy.mjs --variant=v23`.
- Actual model-free dry run: run `20bdbfb8e44e38c68a544a159cd64de3` completed; replay accepted,
  new gate stale, budget atomic, provenance valid/limited, closure gate, seven seats all true.
- Actual store/freshness runtime test: run `b8effeb57f147b17457bf66eba868711` completed after
  `rt/wake` with an artificial later timestamp; persisted freshness stayed accepted, a later new
  decision was stale, real `store.entry.update` reservations went 4 → 4 (duplicate) → 5, extra was
  denied, malformed state failed closed, and the resume lock rejected the second owner.

Resume gates for a live #34 continuation: `verify/reviewer`, `preflight/reviewer`,
`verify/advisor-review`, `preflight/advisor-review`, `verify/leader-decision`,
`preflight/leader-decision`, `closure-authorization`, `repo-verified`, `push-receipt` (plus
`preflight/<gate>/refresh/1` only if stale). Reviewer thread/worktree must be real and separate;
listener/payload identities must match the prior V2.2 worker/leader/advisor threads.

## #34 finalizer (`betabattery-issue34-finalize`)

The real V2.3 run `f96310395a40a01bf18152d42fd4f42b` stopped only at native
`issues.setState` with `WorkflowForgeError: Could not change issue's state`. Review was approve
(one P3), advisor and leader recommended close, paid 5/5, `closure-authorization` and
`repo-verified` had completed. The finalizer is a compact manual-only fallback:

- No agent/model calls. Accepts only the exact claim: prior run `f96310395…`, reviewed
  `b03e075…`, #34/project/scope/branch, consumed=5, approve/no P0-P1, closure authorized.
- Stable finalizer lock rejects a duplicate run; stable comment marker
  `<!-- t3-team-v23:issue-34:final-close:1 -->` dedupes.
- Reads the native issue. If open, attempts native close once; on
  `WorkflowForgeError`/permission failure it records the error and waits for
  `external-closure-receipt` from the authorized GitHub connector, then confirms with native
  `issues.read` (bounded 30 s/60 s retries + `closure-readback`; no bypass).
- Posts the deduped final comment with 24/24 tests, quota raw text/uncertain reset, Slurm 61411,
  5 formal calls plus probes, independent review, V2.3 stop and this fallback.
- Requires `repo-verified` for the exact SHA and `push-receipt` (non-force, remote SHA equal)
  before completion. It never pushes.

Deploy: `node workflows/deploy.mjs --variant=finalize`. The patched V2.3 close path also waits on
`external-closure-receipt` instead of stopping on native close failure.

## V2.4 (`betabattery-team-v24`, general)

V2.4 merges the V2.2 multi-round loop with V2.3 replay/paid safety and the finalizer's external
closure path. No #34 run/commit/scope is hardcoded in the V2.4 source.

- **Freshness replay**: every gate evaluates time only in `freshness/<gate>` persisted steps; a new
  call uses a new gate, and stale evidence waits for `preflight/<gate>/refresh/1`.
- **Evidence precedence**: for each seat, only the newest `observedAt` evidence counts. A newer
  verified `available` supersedes an older blocked/future reset; a newer failure supersedes an
  older success. Pool identity (`codex` vs `codex_2`) is checked; old evidence never grants
  availability by timestamp alone.
- **Paid budget**: one store key (`{used,calls}`) via `store.entry.update`, idempotent per call
  label, across all rounds. No paid call without `paidRun` + bounded allowance.
- **Snooze/config**: same-thread recovery can require an `unsnooze/<thread>` receipt from
  `t3_thread_organize` (`action=unsnooze`, authorized, verified, readback). Model configuration
  remains a controller action; the workflow never claims automatic model switching.
- **Cycle**: initial advisor → Leader plan (roster/concurrency/7-field briefs, pendingTasks and
  prior evidence) → workers (independent threads/worktrees; quota recovery same thread) → evidence
  + integration receipt → separate reviewer (model differs Leader) → post-review advisor → Leader
  decision → nextTasks into the next round. No artificial three-round stop (checkpoint every 3).
- **Closure/push**: explicit `closure-authorization`; native `issues.read` includes the actual
  `states` list, and native close uses the actual closed state name (observed #34: `Done`), not a
  literal `closed`. If no documented closed state or native close fails, wait for an authorized
  `external-closure-receipt`, then confirm via native read. `repo-verified` and `push-receipt`
  (non-force, exact remote SHA) precede completion.
- **Model-free modes**: `mode:"fixture"` runs the two-round/evidence/replay/budget checks and waits
  on `fixture/wake`; `mode:"issue-probe"` reads an issue without mutation.

Deploy: `node workflows/deploy.mjs --variant=v24`.

Actual T3 checks: fixture run `c64de2175258756db39917bc0258b938` completed (newer available wins,
newer blocked wins, freshness accepted, later decision stale, P0 blocks, reviewer distinct, paid
disabled denied; store reservations 1 → 2 → deny). Read-only probe run
`b9b8cced61330332d12480632be77289` returned #34 `state={category:"closed",name:"Done"}` and closed
states `[Done, Not planned, Duplicate]` with `viewerPermissions.setState=true`.

## V2.4.1 (`betabattery-team-v241`, safe repair)

V2.4.1 keeps V2.4 intact and fixes the audited gate flaws:

- Worker recovery now requires a **different allowed worker seat**, verifies the readback with
  `seatId == preflight.seatId`, same thread and worktree, fresh availability (persisted
  `recovery-freshness` step), correct paid-pool gate, and unique recovery/unsnooze gate names.
  The active roster seat is updated for worker evidence and later plans; successful workers are
  never restarted.
- Generic worker failure requires raw `source` evidence and an actual validated retry; `resolved`
  alone is not success. Otherwise the run holds.
- Blocked/stale preflight awaits `preflight/<gate>/park` instead of terminating on historical
  blocked evidence. Latest evidence is persisted per seat/instance; older evidence and same-time
  conflicts are rejected with `Date.parse`, and older errors cannot override newer success.
- Plan prompts include the actual issue detail; initial advisor advice is persisted and read back
  before the Leader's new call. Reviewer must equal the plan's `reviewSeat`, differ in actual model
  from the Leader, and use a distinct thread/worktree.
- Resume lock is scoped by issue scope/key/prior run/commit, not `taskId`; provenance must match
  the supplied prior identity and consumed count.
- Native close is **after** `repo-verified` clean/exact SHA and authorization; only the completed
  closed state is used (`Done`), never `Not planned`/`Duplicate`. Issue scope/key is checked.
- Added `controller-actions.ts`: durable request envelope, receipt validation, and a dry-run-safe
  `git push` plan. Local T3 v0.1.15 still has **no `t3 thread configure`** (`t3 thread --help`
  shows only list/start/send/show); the documented CLI configure in newer docs requires a T3
  upgrade, which was not performed. Controller must use the supported MCP
  `t3_thread_configure`/`t3_thread_read` and signal the readback receipts.

Deploy: `node workflows/deploy.mjs --variant=v241`.

Actual model-free fixture: run `ffaba2f71151929dab3d98d14d677298` completed; newer available/blocked,
freshness, P0, reviewer distinct and paid-disabled checks true; store reservations 1 → 2 → deny.

## V2.4.2 (`betabattery-team-v242`, auto-handoff + standalone durable coordinator)

V2.4.2 keeps V2.4.1 deployed unchanged and adds automatic closed-loop handoff via a single
independent durable coordinator (`scripts/t3_team_coordinator.ts` + `workflows/coordinator-core.ts`)
instead of relying on the user's main session to signal every wait gate.

- **Workflow state & binding (`research-team-v242.ts`)**:
  - Persists structured state at `betabattery/team-v242/<runId>/state` (round, phase, `pendingWait`,
    `activeRoster`, `currentPlan`, `baseSha`, `verifiedWorkerCommits`, `integratedCommitSha`, `holdReason`).
  - Binds `verify`, `preflight`, `worker-evidence`, and `integration` payloads to `runId`, `round`,
    thread, worktree, branch, and verified source; rejects untrusted/model-claim sources, dirty
    worktrees, and non-zero test exit codes.
  - Routes failed/dirty worker evidence or integration conflicts/failures to durable `hold/*` gates
    (`paused-hold`) instead of silently passing or losing resumability.
  - Guards GitHub comments behind `autoCommentEnabled: true` (default `false`; disabled in
    `smoke`/`dryRun`).
  - Adds `mode: "smoke"` (forbids `smokeScript` in `normal`/`resume-review`, makes zero agent/GitHub/paid
    calls) to exercise the real `t3 workflow` engine + coordinator end-to-end.
- **Standalone durable coordinator & ACP-MCP receipt bridge (`scripts/t3_team_coordinator.ts`, `scripts/t3_receipt_bridge.ts`)**:
  - Single-instance PID lockfile per run (`<stateDir>/<runId>.lock`, recovers stale dead-PID locks)
    and atomic checkpoint (`<stateDir>/<runId>.json`) with `t3 workflow signal --id` deduplication.
  - Cross-checks live `t3 thread show --json` (`threadId`, `worktreePath`, `providerInstanceId`,
    `model`, `snoozed`, `error`) against bound receipts (`runId`, `round`, `gate`, `seatId`,
    `threadId`, `worktree`, `options`, freshness).
  - When `T3_ACP_MCP_NODE` + `T3_ACP_MCP_ENDPOINT` + `T3_ACP_MCP_AUTHORIZATION` are present (e.g.
    inside a dedicated T3 coordinator thread or `schedule_task`, never the research main session),
    the coordinator invokes `t3_receipt_bridge.ts` on demand via official `acp-mcp-call` read-only
    `t3_thread_configure` + `t3_thread_read`, deduplicates in `<runId>.bridge.json`, and publishes
    valid receipts to `betabattery/team-v242/<runId>/receipts/verify/<round>/<gate>`.
  - Still fails closed (`paused_hold` + `thread-configure` action request) if `t3_thread_configure`
    readback omits `options`, drifts, is `snoozed`, or if ACP-MCP bridge env is absent outside T3.
  - Runs real `git` checks and non-shell test commands (`spawnSync`) in worker worktrees and an
    isolated integration worktree (refusing `mainWorktree`).
  - Pauses cleanly (`paused_hold`) at `closure-authorization`, `push-receipt`, `round-checkpoint/*`,
    `preflight/.../park`, `failure-evidence/*`, and `hold/*` gates.

Parallel deploy (leaves `betabattery-team-v241` untouched):

```sh
node workflows/deploy.mjs --variant=v242 --check
node workflows/deploy.mjs --variant=v242
```

Bind a new session/run:

```sh
# 1. Start run (autoCommentEnabled defaults to false)
t3 workflow start betabattery-team-v242 --key <task>-<round> --input '<payload JSON>' --json

# 2a. Inside a dedicated T3 coordinator thread or T3 schedule_task (has T3_ACP_MCP_* env):
node scripts/t3_team_coordinator.ts --run <runId> --watch --config <coord-config.json> --json

# 2b. Or split: external shell coordinator + narrow T3-hosted receipt bridge publishing to store:
node scripts/t3_receipt_bridge.ts --run <runId> --watch --json   # inside T3 thread / schedule_task
node scripts/t3_team_coordinator.ts --run <runId> --watch --config <coord-config.json> --json
```

Model-free real T3 smoke runs (isolated temp git worktrees, `autoCommentEnabled: false`, zero LLM/GitHub writes):
- Auto-handoff 2 rounds (`P0` -> `continue` -> `round 1` -> `approve` -> `closure-authorization`): run `127722e2a1952dd728535b64d4443d2e` (`completed`, 26 coordinator signals).
- Strict bound `verify`/`preflight` check on updated V2.4.2: run `2271c24510cc92814e6c3204595ef30a` (`completed`, 14 coordinator signals).
- Dirty-tree hold + `--id` dedupe: run `74213bf73b1e417789122c8cacb23d8f` (`stopped` after verifying `hold/worker-evidence/0/1` and duplicate signal idempotency).
- Quota recovery (`lunaMax` -> `thread-configure` pause -> `hydrogenHigh` same-thread completion): run `9cb2a5cbf5aaa3312041e31146871459` (`completed`).

## Remaining gaps (explicit, not invented)

- **No in-workflow model migration.** `agent.try` continuation cannot set a model. On a
  worker/leader/advisor failure the workflow stops with the exact thread and reason; the
  controller applies `model-policy.ts` (same thread, same worktree, verified configure read)
  and starts the next round or a resumed run. It never silently retries with the blocked model
  and never opens a replacement thread.
- **Leader/Advisor quota decisions are encoded but not auto-executed.** The controller selects
  durable sleep vs. routing-heuristic switch from the policy; the workflow itself has no
  scheduler that can reconfigure a thread.
- **Issue read, git integration, repo checks and push are controller actions.** The workflow only
  validates their evidence. Direct issue access from the workflow was not verified locally.
- **No real Slurm or model execution is performed by the tests.** The bridge is a planner/parser;
  terminal verification must be run by the controller against an existing job id.

## Tests

```sh
node --test tests/test_t3_team_workflows.ts
```

Covers exact seat enforcement (including rejected Low/xhigh mismatches), worker priority and
no-paid-fallback, 5h threshold and unknown reset, Leader/Advisor switches, same thread/worktree
invariants, Leader-selected concurrency, reviewer differing from Leader, evidence/issue/push
gates, idempotency, bounded retries, and Slurm terminal verification. No real model, quota,
network, HPC, issue or workflow execution.

## Actual blocked-path run (2026-12-10)

- Workflow `betabattery-team-v21`, run `052e599e1e17cfbc59b27b708a1e7555`, key `issue34-v21-blocked-1`.
- Preflight parked with both leader candidates blocked; earliest **verified** reset `2026-12-13T03:31:57.000Z`; Sol raw text kept as unknown.
- Existing Slurm job `61411` terminal proof (`COMPLETED`, `0:0`) was signaled, not re-run.
- Native `T3.issues.comment` posted one deduped #34 status comment: https://github.com/Dianzhuanshaokao/BetaBattery/issues/34#issuecomment-7586632920 (comment id `7586632920`); readback via `gh` confirmed.
- Run is **waiting** on `quota-ready`, not stopped/completed, with no agent call. Next signal is a fresh quota-evidence array after a real reset; `quota-evidence-recheck` is the timeout fallback.

## Actual V2.2 model-free validation (2026-12-11)

- Workflow `betabattery-team-v22`, run `ee3d2a5dcfb15ada708e4399f2684f1e`, key `v22-dry-20261211-1`.
- `dryRun:true`: **completed** with no agent, wait, issue comment or paid call.
- Checks all true: API disabled rejected, budget required, allowed within allowance, exhausted
  rejected, `codex_2` seat recognized, `serviceTier=default` accepted, `priority` rejected, third
  Leader only with paid opt-in + real evidence, no API evidence means park, Sol API vs Sol
  subscription not distinct for review, worker API route requires paid.
- The V2.1 blocked run `052e599e1e17cfbc59b27b708a1e7555` remains waiting on `quota-ready`; it
  cannot read V2.2 and must not be signaled with fake availability.
