// Manual-only V2.5 workflow. Every model turn is preceded by a live bound
// thread receipt; all mutable repository and Slurm evidence comes from the
// local coordinator, not model claims.
const { workflow, step, wait, sleep, store, stop, within, agent, issues, title, tags } = T3;

import {
  SEAT_IDS,
  billingPoolOf,
  canonicalWorktree,
  isApiSeat,
  leaderQuotaDecision,
  advisorPlan,
  paidCallAllowed,
  reviewerAllowed,
  resolveRoleDefaults,
  modelSelectionFor,
  validateRoundPlan,
  verifyThreadEvent,
  workerMigration,
} from "./model-policy.ts";
import {
  closureAllowedWithContract,
  contractDigest,
  renderFrozenWorkerBrief,
  validateProtocolAlignment,
  validateScopeClassifiedReview,
  validateTaskContract,
  type TaskContract,
  type ProtocolAlignmentRecord,
  type LeaderProtocolSignoff,
} from "./task-contract.ts";
import {
  classifyFailureError,
  validateRawAgentFailureEvidence,
  validateQuotaEvidence,
  type RawAgentFailureEvidence,
} from "./quota-evidence.ts";
import { freshnessDecision, validateExternalClosureReceiptFor, workflowNamespace } from "./team-runtime.ts";
import { validateBoundVerifyMetadataV25, validateVerifiedWorkerEvidence } from "./team-loop.ts";
import { validateBoundThreadReceiptV25, type CoordinatorStateSnapshot } from "./coordinator-core.ts";

const ModeSchema = Schema.Literals(["normal", "resume-review", "smoke", "issue-probe", "fixture"]);
const RoleSeatOverrideSchema = Schema.Union([
  Schema.String,
  Schema.Struct({
    instanceId: Schema.String,
    model: Schema.String,
    options: Schema.Array(Schema.Struct({ id: Schema.String, value: Schema.String })),
  }),
]);
const RosterSchema = Schema.Struct({
  seat: Schema.String,
  threadId: Schema.String,
  worktree: Schema.String,
});
const TaskContractSchema = Schema.Struct({
  contractVersion: Schema.Number,
  taskId: Schema.String,
  round: Schema.Number,
  roundGoal: Schema.String,
  overallGoal: Schema.String,
  roundInputs: Schema.Array(Schema.String),
  roundOutputs: Schema.Array(Schema.String),
  allowedWritePaths: Schema.Array(Schema.String),
  forbiddenPaths: Schema.Array(Schema.String),
  baseSha: Schema.String,
  protocolConstraints: Schema.Array(Schema.String),
  dataManifest: Schema.Struct({
    allowedDatasets: Schema.Array(Schema.String),
    sealedDatasets: Schema.Array(Schema.String),
    sealedCellIds: Schema.Array(Schema.Number),
  }),
  machineVerifiableTests: Schema.Array(Schema.String),
  roundAcceptance: Schema.Array(Schema.String),
  overallGoalAcceptance: Schema.Array(Schema.String),
  pendingOverallItems: Schema.Array(Schema.String),
  resourceBudget: Schema.Struct({
    paidRun: Schema.Boolean,
    paidCallAllowance: Schema.Number,
    slurmMaxJobs: Schema.Number,
    slurmMaxWallMinutes: Schema.Number,
  }),
});
const RoundPlanSchema = Schema.Struct({
  leaderSeat: Schema.String,
  workers: Schema.Array(Schema.Struct({ seat: Schema.String, threadId: Schema.String, worktree: Schema.String, brief: Schema.String })),
  concurrency: Schema.Number,
  reviewSeat: Schema.String,
});
const BoundVerifySchema = Schema.Struct({
  runId: Schema.String,
  round: Schema.Number,
  gate: Schema.String,
  seatId: Schema.String,
  threadId: Schema.String,
  worktree: Schema.String,
  modelSelection: Schema.Struct({
    instanceId: Schema.String,
    model: Schema.String,
    options: Schema.Array(Schema.Struct({ id: Schema.String, value: Schema.String })),
  }),
  snoozed: Schema.optional(Schema.Boolean),
  checkedAt: Schema.String,
  source: Schema.String,
});
const RawFailureSchema = Schema.Struct({
  attempt: Schema.Number,
  runId: Schema.String,
  round: Schema.Number,
  gate: Schema.String,
  seatId: Schema.String,
  instanceId: Schema.String,
  billingPool: Schema.String,
  threadId: Schema.String,
  worktree: Schema.String,
  wrapperReason: Schema.String,
  rawThreadError: Schema.String,
  observedAt: Schema.String,
  source: Schema.String,
  failureKind: Schema.optional(Schema.String),
  classificationReason: Schema.optional(Schema.String),
});
const BoundQuotaSchema = Schema.Struct({
  runId: Schema.String,
  round: Schema.Number,
  gate: Schema.String,
  seatId: Schema.String,
  family: Schema.String,
  instanceId: Schema.String,
  threadId: Schema.String,
  worktree: Schema.String,
  observedAt: Schema.String,
  rawError: Schema.String,
  reset: Schema.Union([
    Schema.Struct({ kind: Schema.Literal("verified"), at: Schema.String, raw: Schema.String }),
    Schema.Struct({ kind: Schema.Literal("unknown"), raw: Schema.String, timezoneAbsent: Schema.optional(Schema.Boolean) }),
  ]),
  status: Schema.String,
  source: Schema.String,
});
const WorkerEvidenceSchema = Schema.Struct({
  runId: Schema.String,
  round: Schema.Number,
  status: Schema.Literals(["ok", "hold"]),
  holdReason: Schema.optional(Schema.String),
  workers: Schema.Array(Schema.Struct({
    seat: Schema.String,
    threadId: Schema.String,
    worktree: Schema.String,
    baseSha: Schema.String,
    commitSha: Schema.String,
    clean: Schema.Boolean,
    ancestryOk: Schema.Boolean,
    uncommitted: Schema.Number,
    changedFiles: Schema.Array(Schema.String),
    tests: Schema.Array(Schema.Struct({ command: Schema.String, exitCode: Schema.Number, observedAt: Schema.String })),
    source: Schema.String,
    observedAt: Schema.String,
  })),
  observedAt: Schema.String,
  source: Schema.String,
});
const IntegrationSchema = Schema.Struct({
  runId: Schema.String,
  round: Schema.Number,
  status: Schema.Literals(["ok", "hold"]),
  holdReason: Schema.optional(Schema.String),
  branch: Schema.String,
  baseSha: Schema.String,
  commitSha: Schema.String,
  worktree: Schema.String,
  workerCommits: Schema.Array(Schema.Struct({ threadId: Schema.String, commitSha: Schema.String })),
  tests: Schema.Array(Schema.Struct({ command: Schema.String, exitCode: Schema.Number, observedAt: Schema.String })),
  clean: Schema.Boolean,
  ancestryOk: Schema.Boolean,
  uncommitted: Schema.Number,
  observedAt: Schema.String,
  source: Schema.String,
});
const ReviewGateSchema = Schema.Struct({
  runId: Schema.String,
  round: Schema.Number,
  gate: Schema.String,
  reviewerWorktreeClean: Schema.Boolean,
  reviewedCommitSha: Schema.String,
  verifiedIntegrationCommit: Schema.String,
  worktree: Schema.String,
  observedAt: Schema.String,
  source: Schema.String,
});
const ExternalClosureReceiptSchema = Schema.Struct({
  closed: Schema.Boolean,
  issueKey: Schema.String,
  commitSha: Schema.String,
  closedBy: Schema.String,
  closedAt: Schema.String,
  source: Schema.String,
});
const SlurmSubmitResultSchema = Schema.Struct({
  event: Schema.String,
  submissionKey: Schema.String,
  jobId: Schema.optional(Schema.String),
  status: Schema.String,
  round: Schema.Number,
  contractDigest: Schema.String,
  source: Schema.String,
  reason: Schema.optional(Schema.String),
});
const SlurmTerminalSchema = Schema.Struct({
  event: Schema.String,
  submissionKey: Schema.String,
  contractDigest: Schema.String,
  runId: Schema.String,
  round: Schema.Number,
  jobId: Schema.String,
  state: Schema.String,
  exitCode: Schema.String,
  outputPath: Schema.String,
  observedAt: Schema.String,
  source: Schema.String,
});
const SmokeScriptSchema = Schema.Struct({
  smokeRounds: Schema.optional(Schema.Number),
  skipAgentTurns: Schema.optional(Schema.Boolean),
  scriptedTurns: Schema.optional(Schema.Array(Schema.Struct({ step: Schema.String, value: Schema.String, outcome: Schema.optional(Schema.String) }))),
  slurmWait: Schema.optional(Schema.Boolean),
  agentFailedWrapper: Schema.optional(Schema.String),
  reviewFindings: Schema.optional(Schema.Array(Schema.Struct({ severity: Schema.String, scope: Schema.String, clauseRef: Schema.String, summary: Schema.String, evidence: Schema.String }))),
});
const GATE_TIMEOUT = "2 minutes";
const MAX_MACHINE_REFRESHES = 3;

function extractJson(text: string): unknown {
  const trimmed = String(text).trim();
  const fenced = /```(?:json)?\s*([\s\S]*?)```/i.exec(trimmed);
  const body = fenced ? fenced[1].trim() : trimmed;
  const start = body.indexOf("{");
  const end = body.lastIndexOf("}");
  if (start < 0 || end <= start) throw new Error("agent response contains no JSON object");
  return JSON.parse(body.slice(start, end + 1));
}

workflow("betabattery-team-v25", {
  version: 1,
  payload: Schema.Struct({
    payloadVersion: Schema.optional(Schema.Number),
    taskId: Schema.String,
    mode: ModeSchema,
    baseSha: Schema.String,
    branch: Schema.String,
    issueProjectId: Schema.optional(Schema.String),
    issueTracker: Schema.optional(Schema.String),
    issueHost: Schema.optional(Schema.String),
    issueScope: Schema.optional(Schema.String),
    issueKey: Schema.optional(Schema.String),
    leader: Schema.optional(RosterSchema),
    advisor: Schema.optional(RosterSchema),
    reviewer: Schema.optional(RosterSchema),
    workers: Schema.optional(Schema.Array(RosterSchema)),
    roleDefaultsOverrides: Schema.optional(Schema.Struct({
      leader: Schema.optional(RoleSeatOverrideSchema),
      worker: Schema.optional(RoleSeatOverrideSchema),
      advisor: Schema.optional(RoleSeatOverrideSchema),
      reviewer: Schema.optional(RoleSeatOverrideSchema),
      leaderSeat: Schema.optional(RoleSeatOverrideSchema),
      workerSeat: Schema.optional(RoleSeatOverrideSchema),
      advisorSeat: Schema.optional(RoleSeatOverrideSchema),
      reviewerSeat: Schema.optional(RoleSeatOverrideSchema),
      paidRun: Schema.optional(Schema.Boolean),
      paidCallAllowance: Schema.optional(Schema.Number),
    })),
    initialContract: Schema.optional(TaskContractSchema),
    slurmPolicy: Schema.optional(Schema.Struct({
      maxJobsPerRound: Schema.Number,
      maxWallMinutes: Schema.Number,
      sealedDatasets: Schema.Array(Schema.String),
      sealedCellIds: Schema.Array(Schema.Number),
    })),
    slurmRequestJson: Schema.optional(Schema.String),
    autoCommentEnabled: Schema.optional(Schema.Boolean),
    paidRun: Schema.optional(Schema.Boolean),
    paidCallAllowance: Schema.optional(Schema.Number),
    maxRounds: Schema.optional(Schema.Number),
    smokeRounds: Schema.optional(Schema.Number),
    smokeScript: Schema.optional(SmokeScriptSchema),
    priorRunId: Schema.optional(Schema.String),
    priorContractDigest: Schema.optional(Schema.String),
  }),
  concurrency: 1,
  resumeAfter: [],
}, Effect.fn(function* (p, run) {
  yield* title(`betabattery-team-v25 ${p.taskId}`);
  yield* tags(["betabattery", "v25", p.mode]);

  if (p.payloadVersion !== undefined && p.payloadVersion !== 1) return yield* stop("payloadVersion must be 1");
  const roleDefaults = resolveRoleDefaults({
    ...(p.roleDefaultsOverrides ?? {}),
    ...(p.paidRun !== undefined ? { paidRun: p.paidRun } : {}),
    ...(p.paidCallAllowance !== undefined ? { paidCallAllowance: p.paidCallAllowance } : {}),
  });
  if (!roleDefaults.ok || !roleDefaults.value) return yield* stop(`role defaults rejected: ${roleDefaults.error}`);
  const defaults = roleDefaults.value;
  const paidRun = p.paidRun ?? defaults.paidRun;
  const paidCallAllowance = p.paidCallAllowance ?? defaults.paidCallAllowance;
  if (!paidRun && paidCallAllowance !== 0) return yield* stop("paidCallAllowance must be zero when paidRun is false");
  if (paidRun && (!Number.isInteger(paidCallAllowance) || paidCallAllowance < 1)) return yield* stop("paidRun requires a positive bounded paidCallAllowance");
  if (p.mode === "smoke" && (paidRun || paidCallAllowance !== 0)) return yield* stop("smoke mode forbids paid calls");
  if (p.mode !== "smoke" && p.smokeScript !== undefined) return yield* stop("smokeScript is permitted only in smoke mode");

  const address = {
    projectId: p.issueProjectId ?? "",
    tracker: p.issueTracker ?? "",
    host: p.issueHost ?? "",
    scope: p.issueScope ?? "",
    key: p.issueKey ?? "",
  };
  const storeKey = (suffix: string) => `${workflowNamespace("betabattery-team-v25")}/${run.id}/${suffix}`;
  const unwrapStore = (value: unknown): string | undefined => {
    if (value && typeof value === "object" && "_tag" in (value as Record<string, unknown>)) {
      const option = value as { _tag?: string; value?: unknown };
      return option._tag === "Some" && typeof option.value === "string" ? option.value : undefined;
    }
    return typeof value === "string" ? value : undefined;
  };

  const applySlurmPolicy = (contract: TaskContract): TaskContract => {
    if (p.slurmPolicy && (!Number.isInteger(p.slurmPolicy.maxJobsPerRound) || p.slurmPolicy.maxJobsPerRound < 1
      || !Number.isInteger(p.slurmPolicy.maxWallMinutes) || p.slurmPolicy.maxWallMinutes < 1)) {
      throw new Error("slurmPolicy limits must be positive integers");
    }
    return {
      ...contract,
      resourceBudget: {
        ...contract.resourceBudget,
        paidRun,
        paidCallAllowance,
        ...(p.slurmPolicy ? { slurmMaxJobs: p.slurmPolicy.maxJobsPerRound, slurmMaxWallMinutes: p.slurmPolicy.maxWallMinutes } : {}),
      },
      dataManifest: {
        ...contract.dataManifest,
        ...(p.slurmPolicy ? {
          sealedDatasets: [...new Set([...contract.dataManifest.sealedDatasets, ...p.slurmPolicy.sealedDatasets])],
          sealedCellIds: [...new Set([...contract.dataManifest.sealedCellIds, ...p.slurmPolicy.sealedCellIds])],
        } : {}),
      },
    };
  };

  const leader = p.leader ?? { seat: defaults.leaderSeat, threadId: "", worktree: "" };
  const advisor = p.advisor ?? { seat: defaults.advisorSeat, threadId: "", worktree: "" };
  const reviewer = p.reviewer ?? { seat: defaults.reviewerSeat, threadId: "", worktree: "" };
  let activeRoster = (p.workers ?? []).map((worker) => ({ ...worker }));
  let round = 0;
  let phase = "initializing";
  let currentContract: TaskContract | undefined = p.initialContract;
  let currentPlan: CoordinatorStateSnapshot["currentPlan"];
  let integratedCommitSha: string | undefined;
  let verifiedWorkerCommits: CoordinatorStateSnapshot["verifiedWorkerCommits"];
  let pendingOverallItems = [...(p.initialContract?.pendingOverallItems ?? [])];
  let inRoundBlocking: unknown[] = [];
  let holdReason: string | undefined;

  const publishState = function* (tag: string, nextPhase: string, pendingWait?: CoordinatorStateSnapshot["pendingWait"]) {
    phase = nextPhase;
    const snapshot: CoordinatorStateSnapshot = {
      runId: run.id,
      workflow: "betabattery-team-v25",
      taskId: p.taskId,
      mode: p.mode,
      issueKey: address.key,
      issueScope: address.scope,
      branch: p.branch,
      baseSha: p.baseSha,
      contractDigest: currentContract ? contractDigest(currentContract) : undefined,
      round,
      phase,
      ...(pendingWait ? { pendingWait } : {}),
      leader: { ...leader },
      advisor: { ...advisor },
      reviewer: { ...reviewer },
      activeRoster: activeRoster.map((worker) => ({ ...worker })),
      ...(currentPlan ? { currentPlan } : {}),
      ...(verifiedWorkerCommits ? { verifiedWorkerCommits: [...verifiedWorkerCommits] } : {}),
      ...(integratedCommitSha ? { integratedCommitSha } : {}),
      pendingTasks: [],
      ...(holdReason ? { holdReason } : {}),
      updatedAt: new Date().toISOString(),
    };
    return yield* step(`state/${tag}`, { returns: Schema.String }, Effect.gen(function* () {
      yield* store.entry(storeKey("state"), Schema.String).set(JSON.stringify(snapshot));
      return phase;
    }));
  };

  const reservePaid = function* (label: string, seatId: string) {
    if (!isApiSeat(seatId)) return true;
    const check = paidCallAllowed({ seatId, paidRunEnabled: paidRun, allowance: paidCallAllowance, used: 0 });
    if (!check.ok) return false;
    const key = storeKey("paid-state");
    const reservation = yield* step(`paid-reserve/${label}`, {
      returns: Schema.Struct({ reserved: Schema.Boolean, used: Schema.Number }),
    }, Effect.gen(function* () {
      const updated = yield* store.entry(key, Schema.String).update((raw) => {
        const state = raw && typeof raw === "object" && "_tag" in (raw as Record<string, unknown>)
          ? ((raw as { _tag?: string; value?: string })._tag === "Some" ? (raw as { value: string }).value : undefined)
          : (typeof raw === "string" ? raw : undefined);
        let parsed = { used: 0, calls: {} as Record<string, true> };
        if (state) {
          try {
            const candidate = JSON.parse(state) as { used?: unknown; calls?: unknown };
            if (!Number.isInteger(candidate.used) || (candidate.used as number) < 0 || !candidate.calls || typeof candidate.calls !== "object") return JSON.stringify({ used: paidCallAllowance, calls: {} });
            parsed = { used: candidate.used as number, calls: candidate.calls as Record<string, true> };
          } catch { return JSON.stringify({ used: paidCallAllowance, calls: {} }); }
        }
        if (parsed.calls[label]) return JSON.stringify(parsed);
        if (parsed.used >= paidCallAllowance) return JSON.stringify(parsed);
        parsed.used += 1;
        parsed.calls[label] = true;
        return JSON.stringify(parsed);
      });
      const state = Option.isNone(updated) ? undefined : JSON.parse(updated.value) as { used: number; calls: Record<string, true> };
      return { reserved: state?.calls[label] === true, used: state?.used ?? 0 };
    }));
    return reservation.reserved;
  };

  const verifyBeforeCall = function* (label: string, seatId: string, threadId: string, worktree: string) {
    let roleLabel: string;
    const suffix = label.replace(/[^A-Za-z0-9._-]+/g, "-");
    if (threadId === leader.threadId) roleLabel = `leader/${round}/${suffix}`;
    else if (threadId === advisor.threadId) roleLabel = `advisor-initial/${round}/${suffix}`;
    else if (threadId === reviewer.threadId) roleLabel = `reviewer/${round}/${suffix}`;
    else {
      const workerIndex = currentPlan?.workers.findIndex((worker) => worker.threadId === threadId) ?? -1;
      if (workerIndex < 0) return yield* stop(`cannot bind verification role for thread ${threadId}`);
      roleLabel = `worker/${round}/${workerIndex}/${suffix}`;
    }
    for (let refresh = 0; refresh < MAX_MACHINE_REFRESHES; refresh += 1) {
      const gate = `verify/${roleLabel}${refresh === 0 ? "" : `/refresh/${refresh}`}`;
      yield* publishState(`pre-${label}-${refresh}`, `verify-${label}`, {
        waitName: gate,
        kind: "verify",
        expectedSeat: seatId,
        expectedThreadId: threadId,
        expectedWorktree: worktree,
        requestKey: `${run.id}/${gate}`,
        createdAt: new Date().toISOString(),
      });
      const event = yield* wait(gate, { returns: BoundVerifySchema, timeout: GATE_TIMEOUT });
      if (Option.isNone(event)) continue;
      const binding = validateBoundVerifyMetadataV25(event.value, { runId: run.id, round, gate, seatId });
      if (!binding.ok) return yield* stop(`thread receipt rejected at ${gate}: ${binding.error}`);
      const verified = verifyThreadEvent(event.value, { seatId: seatId as never, threadId, worktree });
      if (!verified.ok) return yield* stop(`thread receipt rejected at ${gate}: ${verified.error}`);
      return event.value;
    }
    return yield* stop(`ordinary machine-gate timeout exhausted bounded refreshes at verify/${label}`);
  };

  const agentTurn = function* (label: string, seatId: string, threadId: string, worktree: string, brief: string, timeout: string) {
    if (p.mode === "smoke") {
      const scripted = p.smokeScript?.scriptedTurns?.find((turn) => turn.step === label);
      return { outcome: scripted?.outcome === "failed" ? "failed" : "done", value: scripted?.value ?? `{}`, reason: "smoke scripted turn", thread: { threadId } };
    }
    yield* verifyBeforeCall(label, seatId, threadId, worktree);
    if (!(yield* reservePaid(label, seatId))) return yield* stop(`paid call denied for ${label}; no call was made`);
    return yield* within(`team-agent/${label}`, { limit: 1 }, agent.try(label, { thread: { threadId }, brief, timeout }));
  };

  const inspectFailure = function* (
    label: string,
    seatId: string,
    threadId: string,
    worktree: string,
    wrapperReason: string,
    attempt: number,
    index: number,
  ) {
    const instanceId = modelSelectionFor(seatId as never).instanceId;
    const billingPool = billingPoolOf(seatId) ?? "";
    for (let refresh = 0; refresh < MAX_MACHINE_REFRESHES; refresh += 1) {
      const gate = `failure-inspect/${round}/${index}/${threadId}${refresh === 0 ? "" : `/refresh/${refresh}`}`;
      yield* publishState(`pre-${label}-failure-${refresh}`, `failure-inspect-${label}`, {
        waitName: gate,
        kind: "failure-inspect",
        expectedSeat: seatId,
        expectedThreadId: threadId,
        expectedWorktree: worktree,
        attempt,
        wrapperReason,
        requestKey: `${run.id}/${gate}`,
        createdAt: new Date().toISOString(),
      });
      const event = yield* wait(gate, { returns: RawFailureSchema, timeout: GATE_TIMEOUT });
      if (Option.isNone(event)) continue;
      const expected = { attempt, runId: run.id, round, gate, seatId, instanceId, billingPool, threadId, worktree };
      const checked = validateRawAgentFailureEvidence(event.value, expected);
      if (!checked.ok) return yield* stop(`raw failure evidence rejected at ${gate}: ${checked.error}`);
      const kind = classifyFailureError(event.value.rawThreadError).kind;
      return { evidence: event.value as RawAgentFailureEvidence, kind };
    }
    return yield* stop(`failure inspection timed out after bounded refreshes for ${label}`);
  };

  const parkFailureEvidence = function* (label: string, threadId: string, index: number) {
    const gate = `failure-evidence/${round}/${index}/${threadId}`;
    yield* publishState(`failure-evidence-${index}`, `failure-evidence-${label}`, {
      waitName: gate,
      kind: "failure-evidence",
      expectedThreadId: threadId,
      requestKey: `${run.id}/${gate}`,
      createdAt: new Date().toISOString(),
    });
    yield* wait(gate, { returns: Schema.Struct({ resolved: Schema.Boolean, source: Schema.String }), timeout: "14 days" });
  };

  const requireQuotaRecovery = function* (label: string, seatId: string, threadId: string, worktree: string, index: number) {
    const gate = `preflight/${label}/${round}/quota-recovery`;
    yield* publishState(`quota-preflight-${label}-${round}`, `preflight-${label}`, {
      waitName: gate,
      kind: "preflight",
      expectedSeat: seatId,
      expectedThreadId: threadId,
      expectedWorktree: worktree,
      requestKey: `${run.id}/${gate}`,
      createdAt: new Date().toISOString(),
    });
    const event = yield* wait(gate, { returns: BoundQuotaSchema, timeout: "14 days" });
    if (Option.isNone(event)) return yield* stop(`${label} quota recovery availability wait expired`);
    const checked = validateQuotaEvidence(event.value, seatId);
    if (!checked.ok || event.value.runId !== run.id || event.value.round !== round || event.value.gate !== gate || event.value.status !== "available"
      || event.value.threadId !== threadId || event.value.worktree !== worktree || event.value.instanceId !== modelSelectionFor(seatId as never).instanceId
      || !freshnessDecision(event.value.observedAt, new Date().toISOString(), 60).fresh) {
      return yield* stop(`${label} quota recovery evidence is stale, unavailable, or not bound to the same thread/worktree/options`);
    }
    return event.value;
  };

  const recoverLeaderQuota = function* (failure: RawAgentFailureEvidence, label: string) {
    const reset = /(?:in|after)\s+(\d+(?:\.\d+)?)\s*(?:hours?|h)\b/i.exec(failure.rawThreadError);
    const resetHours = reset ? Number(reset[1]) : undefined;
    const decision = leaderQuotaDecision(leader.seat as never, {
      kind: "quota", resetKnown: resetHours !== undefined, ...(resetHours !== undefined ? { resetHours } : {}),
    }, { paidRunEnabled: paidRun });
    if (decision.action === "durable-sleep" && decision.seconds !== undefined) {
      yield* sleep(`leader-quota-sleep/${round}/${label.replace(/[^A-Za-z0-9._-]+/g, "-")}`, `${decision.seconds} seconds`);
    } else if (decision.action === "switch-model" && decision.replacement) {
      leader.seat = decision.replacement;
    } else {
      const gate = `leader-quota-ready/${round}`;
      const ready = yield* wait(gate, { returns: BoundVerifySchema, timeout: "14 days" });
      if (Option.isNone(ready)) return yield* stop("Leader reset is unknown; awaiting an external availability signal");
      const receipt = validateBoundThreadReceiptV25(ready.value, { runId: run.id, round, gate, seatId: leader.seat, threadId: leader.threadId, worktree: leader.worktree, nowIso: new Date().toISOString(), maxFreshMinutes: 60 });
      if (!receipt.ok) return yield* stop(`Leader availability receipt rejected: ${receipt.error}`);
    }
    yield* requireQuotaRecovery("leader", leader.seat, leader.threadId, leader.worktree, 50);
    return true;
  };

  const recoverAdvisorQuota = function* (label: string) {
    const decision = advisorPlan({ solWeeklyBlocked: true, neonAvailable: true, leaderSeat: leader.seat as never, paidRunEnabled: paidRun, apiSolAvailable: false });
    if (decision.action !== "use" || !decision.seatId) return yield* stop(`Advisor quota park: ${decision.reason ?? "no permitted fallback"}`);
    advisor.seat = decision.seatId;
    yield* requireQuotaRecovery(`advisor-initial`, advisor.seat, advisor.threadId, advisor.worktree, 0);
    return true;
  };

  if (p.mode === "issue-probe") {
    if (!address.projectId || !address.tracker || !address.host || !address.scope || !address.key) return yield* stop("issue-probe requires a complete issue address");
    const read = yield* step("probe/issue-read", { returns: Schema.Struct({ ok: Schema.Boolean, detail: Schema.String }) }, Effect.gen(function* () {
      return yield* Effect.match(issues.read(address), {
        onFailure: () => ({ ok: false, detail: "issue read failed" }),
        onSuccess: (detail) => ({ ok: true, detail: JSON.stringify(detail) }),
      });
    }));
    return yield* step("probe/finish", { returns: Schema.Struct({ ok: Schema.Boolean, detail: Schema.String }) }, Effect.succeed(read));
  }

  if (p.mode === "smoke") {
    const rounds = Math.max(1, Math.floor(p.smokeScript?.smokeRounds ?? p.smokeRounds ?? 20));
    const skipAgentTurns = p.smokeScript?.skipAgentTurns !== false;
    let transitions = 0;
    for (round = 0; round < rounds; round += 1) {
      for (let gateIndex = 0; gateIndex < 5; gateIndex += 1) {
        let accepted = false;
        for (let refresh = 0; refresh < MAX_MACHINE_REFRESHES; refresh += 1) {
          const gate = `smoke-machine/${round}/${gateIndex}${refresh === 0 ? "" : `/refresh/${refresh}`}`;
          yield* publishState(`smoke-${round}-${gateIndex}-${refresh}`, "smoke-machine", {
            waitName: gate, kind: "smoke-machine", requestKey: `${run.id}/${gate}`, createdAt: new Date().toISOString(),
          });
          const event = yield* wait(gate, {
            returns: Schema.Struct({ runId: Schema.String, round: Schema.Number, gate: Schema.String, accepted: Schema.Boolean, observedAt: Schema.String, source: Schema.String }),
            timeout: GATE_TIMEOUT,
          });
          if (Option.isNone(event)) continue;
          if (event.value.runId !== run.id || event.value.round !== round || event.value.gate !== gate || event.value.accepted !== true || event.value.source !== "coordinator:smoke-machine") {
            return yield* stop(`smoke machine gate binding rejected: ${gate}`);
          }
          accepted = true;
          transitions += 1;
          break;
        }
        if (!accepted) return yield* stop(`smoke machine gate timed out after bounded refreshes: ${round}/${gateIndex}`);
      }
      if (p.smokeScript?.slurmWait === true) {
        const gate = `smoke-machine/${round}/5`;
        yield* publishState(`smoke-${round}-slurm`, "smoke-slurm-wait", { waitName: gate, kind: "smoke-machine", requestKey: `${run.id}/${gate}`, createdAt: new Date().toISOString() });
        const event = yield* wait(gate, { returns: Schema.Struct({ runId: Schema.String, round: Schema.Number, gate: Schema.String, accepted: Schema.Boolean, observedAt: Schema.String, source: Schema.String }), timeout: GATE_TIMEOUT });
        if (Option.isNone(event) || event.value.runId !== run.id || event.value.round !== round || event.value.gate !== gate || event.value.accepted !== true) return yield* stop("smoke Slurm wait fixture failed");
        transitions += 1;
      }
      if (p.smokeScript?.agentFailedWrapper) {
        const gate = `smoke-machine/${round}/6`;
        yield* publishState(`smoke-${round}-failure-fixture`, "smoke-failure-fixture", { waitName: gate, kind: "smoke-machine", requestKey: `${run.id}/${gate}`, createdAt: new Date().toISOString() });
        const event = yield* wait(gate, { returns: Schema.Struct({ runId: Schema.String, round: Schema.Number, gate: Schema.String, accepted: Schema.Boolean, observedAt: Schema.String, source: Schema.String }), timeout: GATE_TIMEOUT });
        if (Option.isNone(event) || event.value.runId !== run.id || event.value.round !== round || event.value.gate !== gate || event.value.accepted !== true) return yield* stop("smoke simulated wrapper failure gate failed");
        yield* step(`smoke/simulated-wrapper/${round}`, { returns: Schema.Struct({ wrapper: Schema.String, llmCalls: Schema.Number, migrations: Schema.Number, paidCalls: Schema.Number }) }, Effect.succeed({ wrapper: p.smokeScript.agentFailedWrapper, llmCalls: 0, migrations: 0, paidCalls: 0 }));
        transitions += 1;
      }
      if ((p.smokeScript?.reviewFindings?.length ?? 0) > 0) {
        const gate = `smoke-machine/${round}/7`;
        yield* publishState(`smoke-${round}-review-fixture`, "smoke-review-fixture", { waitName: gate, kind: "smoke-machine", requestKey: `${run.id}/${gate}`, createdAt: new Date().toISOString() });
        const event = yield* wait(gate, { returns: Schema.Struct({ runId: Schema.String, round: Schema.Number, gate: Schema.String, accepted: Schema.Boolean, observedAt: Schema.String, source: Schema.String }), timeout: GATE_TIMEOUT });
        if (Option.isNone(event) || event.value.runId !== run.id || event.value.round !== round || event.value.gate !== gate || event.value.accepted !== true) return yield* stop("smoke simulated review finding gate failed");
        yield* step(`smoke/review-findings/${round}`, { returns: Schema.Struct({ findings: Schema.Number }) }, Effect.succeed({ findings: p.smokeScript.reviewFindings!.length }));
        transitions += 1;
      }
      if (!skipAgentTurns) {
        yield* step(`smoke/scripted-turns/${round}`, { returns: Schema.Struct({ skipped: Schema.Boolean, failedWrapper: Schema.String, reviewFindings: Schema.Number }) }, Effect.succeed({
          skipped: false,
          failedWrapper: p.smokeScript?.agentFailedWrapper ?? "",
          reviewFindings: p.smokeScript?.reviewFindings?.length ?? 0,
        }));
      }
    }
    return yield* step("smoke/finish", { returns: Schema.Struct({ smoke: Schema.Boolean, rounds: Schema.Number, transitions: Schema.Number, llmCalls: Schema.Number, paidCalls: Schema.Number }) }, Effect.succeed({
      smoke: true, rounds, transitions, llmCalls: 0, paidCalls: 0,
    }));
  }

  if (p.mode === "fixture") {
    const contractCheck = currentContract ? validateTaskContract(currentContract) : { ok: false, errors: ["initialContract is required for fixture mode"] };
    if (!contractCheck.ok) return yield* stop(`fixture contract rejected: ${contractCheck.errors.join("; ")}`);
    const digest = contractDigest(currentContract!);
    yield* store.entry(storeKey(`contract/${round}`), Schema.String).set(JSON.stringify(currentContract));
    yield* store.entry(storeKey(`contractDigest/${round}`), Schema.String).set(digest);
    yield* publishState("fixture", "fixture-contract");
    return yield* step("fixture/finish", { returns: Schema.Struct({ ok: Schema.Boolean, contractDigest: Schema.String }) }, Effect.succeed({ ok: true, contractDigest: digest }));
  }

  if (!leader.threadId || !leader.worktree || !advisor.threadId || !advisor.worktree || !reviewer.threadId || !reviewer.worktree) {
    return yield* stop("normal/resume-review requires bound Leader, Advisor, and Reviewer thread/worktree identities");
  }
  const roleThreads = [leader.threadId, advisor.threadId, reviewer.threadId];
  const roleWorktrees = [canonicalWorktree(leader.worktree), canonicalWorktree(advisor.worktree), canonicalWorktree(reviewer.worktree)];
  if (new Set(roleThreads).size !== roleThreads.length) {
    return yield* stop("Leader, Advisor, and Reviewer must use distinct T3 threads");
  }
  if (new Set(roleWorktrees).size !== roleWorktrees.length) {
    return yield* stop("Leader, Advisor, and Reviewer must use distinct canonical worktrees");
  }
  for (const w of activeRoster) {
    if (w.threadId === reviewer.threadId || canonicalWorktree(w.worktree) === canonicalWorktree(reviewer.worktree)) {
      return yield* stop("Reviewer thread and worktree must be isolated from workers");
    }
  }
  if (p.mode === "resume-review" && (!p.priorRunId || !p.priorContractDigest || !currentContract)) {
    return yield* stop("resume-review requires priorRunId, priorContractDigest, and initialContract");
  }
  if (p.mode === "resume-review" && currentContract && contractDigest(currentContract) !== p.priorContractDigest) {
    return yield* stop("resume-review contract digest does not match the supplied prior checkpoint");
  }
  if (p.mode === "resume-review") integratedCommitSha = p.baseSha;

  let finalResult: { closed: boolean; round: number; contractDigest: string; integratedCommitSha: string } | undefined;
  const maxRounds = p.maxRounds ?? 10;
  while (round < maxRounds) {
    yield* publishState(`round-${round}-start`, "contract-alignment");
    if (currentContract) {
      try { currentContract = applySlurmPolicy({ ...currentContract, round }); }
      catch (error) { return yield* stop(String(error)); }
      if (!validateTaskContract(currentContract).ok) return yield* stop("initial/revised task contract is invalid");
      pendingOverallItems = [...new Set([...pendingOverallItems, ...(currentContract.pendingOverallItems ?? [])])];
    }
    if (!currentContract) currentContract = p.initialContract;

    let frozenDigest = currentContract ? contractDigest(currentContract) : "";
    if (p.mode === "resume-review" && round === 0) {
      frozenDigest = p.priorContractDigest!;
      yield* step("resume-review/frozen-contract", { returns: Schema.String }, Effect.gen(function* () {
        yield* store.entry(storeKey(`contract/${round}`), Schema.String).set(JSON.stringify(currentContract));
        yield* store.entry(storeKey(`contractDigest/${round}`), Schema.String).set(frozenDigest);
        return frozenDigest;
      }));
      yield* publishState("resume-review", "review-preflight");
    } else {

    let advisorReply = yield* agentTurn(`advisor-initial/${round}`, advisor.seat, advisor.threadId, advisor.worktree, [
      "You are the Advisor. Identify protocol risks and propose measurable acceptance for this round.",
      `Task ${p.taskId}; branch ${p.branch}; base SHA ${p.baseSha}; seed contract ${JSON.stringify(currentContract ?? {})}`,
      "Return concise advice. Do not dispatch workers or claim tests passed.",
    ].join("\n"), "30 minutes");
    if (advisorReply.outcome !== "done") {
      const inspected = yield* inspectFailure(`advisor-initial/${round}`, advisor.seat, advisor.threadId, advisor.worktree, advisorReply.reason ?? "agent.try failed", 1, 0);
      if (inspected.kind !== "provider_quota") {
        yield* parkFailureEvidence(`advisor-initial/${round}`, advisor.threadId, 0);
        return yield* stop("Advisor failure is not provider quota; no model migration or paid call was attempted");
      }
      yield* recoverAdvisorQuota(`advisor-initial/${round}`);
      advisorReply = yield* agentTurn(`advisor-initial/${round}/quota-retry`, advisor.seat, advisor.threadId, advisor.worktree, [
        "Continue the Advisor task on the same thread and worktree after the verified quota route.",
        `Task ${p.taskId}; contract seed ${JSON.stringify(currentContract ?? {})}`,
      ].join("\n"), "30 minutes");
      if (advisorReply.outcome !== "done") {
        const retryFailure = yield* inspectFailure(`advisor-initial/${round}/quota-retry`, advisor.seat, advisor.threadId, advisor.worktree, advisorReply.reason ?? "agent.try failed", 2, 2);
        if (retryFailure.kind !== "provider_quota") yield* parkFailureEvidence(`advisor-initial/${round}/quota-retry`, advisor.threadId, 2);
        return yield* stop("Advisor fallback remains unavailable; no further model migration was attempted");
      }
    }

    let draft = yield* agentTurn(`leader-contract-draft/${round}`, leader.seat, leader.threadId, leader.worktree, [
      "Draft a JSON TaskContract and RoundPlan for this task. Treat the supplied contract as frozen context to revise explicitly.",
      `Task ${p.taskId}; round ${round}; branch ${p.branch}; base ${p.baseSha}; advisor note ${String(advisorReply.value ?? "")}`,
      `Initial contract: ${JSON.stringify(currentContract ?? {})}`,
      'Return only JSON: {"contract":<TaskContract>,"roundPlan":<RoundPlan>}. Worker brief values are placeholders; the workflow will replace them with generated frozen briefs.',
    ].join("\n"), "1 hour");
    if (draft.outcome !== "done") {
      const inspected = yield* inspectFailure(`leader-contract-draft/${round}`, leader.seat, leader.threadId, leader.worktree, draft.reason ?? "agent.try failed", 1, 1);
      if (inspected.kind !== "provider_quota") {
        yield* parkFailureEvidence(`leader-contract-draft/${round}`, leader.threadId, 1);
        return yield* stop("Leader failure is not provider quota; no model migration or paid call was attempted");
      }
      yield* recoverLeaderQuota(inspected.evidence, `leader-contract-draft/${round}`);
      draft = yield* agentTurn(`leader-contract-draft/${round}/quota-retry`, leader.seat, leader.threadId, leader.worktree, [
        "Resume the same Leader contract draft on the same thread/worktree after the verified quota route.",
        `Task ${p.taskId}; round ${round}; base ${p.baseSha}; contract seed ${JSON.stringify(currentContract ?? {})}`,
      ].join("\n"), "1 hour");
      if (draft.outcome !== "done") {
        const retryFailure = yield* inspectFailure(`leader-contract-draft/${round}/quota-retry`, leader.seat, leader.threadId, leader.worktree, draft.reason ?? "agent.try failed", 2, 2);
        if (retryFailure.kind !== "provider_quota") yield* parkFailureEvidence(`leader-contract-draft/${round}/quota-retry`, leader.threadId, 2);
        return yield* stop("Leader quota retry failed after one bounded same-thread retry");
      }
    }
    let draftValue: { contract?: TaskContract; roundPlan?: unknown };
    try { draftValue = extractJson(String(draft.value)) as { contract?: TaskContract; roundPlan?: unknown }; }
    catch (error) { return yield* stop(`Leader contract draft is not valid JSON: ${String(error)}`); }
    if (!draftValue.contract || !draftValue.roundPlan) return yield* stop("Leader draft must include both TaskContract and RoundPlan");
    const expectedBaseSha = round === 0 ? p.baseSha : (integratedCommitSha ?? p.baseSha);
    if (draftValue.contract.baseSha !== expectedBaseSha) {
      return yield* stop(`Leader draft TaskContract baseSha (${draftValue.contract.baseSha}) must equal ${expectedBaseSha}`);
    }
    try { currentContract = applySlurmPolicy({ ...draftValue.contract, round }); }
    catch (error) { return yield* stop(String(error)); }
    const validContract = validateTaskContract(currentContract);
    if (!validContract.ok) return yield* stop(`TaskContract rejected: ${validContract.errors.join("; ")}`);
    pendingOverallItems = [...new Set([...pendingOverallItems, ...(currentContract.pendingOverallItems ?? [])])];
    const planCheck = validateRoundPlan(draftValue.roundPlan, SEAT_IDS, {
      paidRunEnabled: paidRun,
      contextWorktrees: { leader: leader.worktree, advisor: advisor.worktree, reviewer: reviewer.worktree },
    });
    if (!planCheck.ok || !planCheck.value) return yield* stop(`RoundPlan rejected: ${planCheck.error}`);
    const plan = planCheck.value;
    if (plan.leaderSeat !== leader.seat || plan.reviewSeat !== reviewer.seat) return yield* stop("RoundPlan leader/reviewer seats must match the bound Leader and Reviewer threads");
    for (const worker of plan.workers) {
      if (worker.threadId === leader.threadId || worker.threadId === advisor.threadId || worker.threadId === reviewer.threadId) {
        return yield* stop(`Worker thread ${worker.threadId} cannot collide with Leader, Advisor, or Reviewer`);
      }
    }
    let frozenPlan = {
      ...plan,
      workers: plan.workers.map((worker) => ({
        ...worker,
        brief: renderFrozenWorkerBrief(currentContract!, {
          role: `Worker ${worker.seat}`,
          goal: worker.brief.trim() ? `${currentContract!.roundGoal} — Slice: ${worker.brief.trim()}` : currentContract!.roundGoal,
          allowedWritePaths: currentContract!.allowedWritePaths,
          reportFormat: "Return JSON with outcome, commitSha, summary, and tests.",
        }),
      })),
    };
    currentPlan = frozenPlan;

    let aligned = false;
    let advisorAlignment: ProtocolAlignmentRecord | undefined;
    let leaderSignoff: LeaderProtocolSignoff | undefined;
    let digest = contractDigest(currentContract);
    for (let alignmentAttempt = 0; alignmentAttempt < 3; alignmentAttempt += 1) {
      let alignReply = yield* agentTurn(`advisor-contract-align/${round}/${alignmentAttempt}`, advisor.seat, advisor.threadId, advisor.worktree, [
        "Check the frozen TaskContract for protocol, sealed-data, acceptance, and resource-budget drift.",
        `Contract digest ${digest}; contract ${JSON.stringify(currentContract)}`,
        'Return JSON ProtocolAlignmentRecord with status aligned/diverged, contractVersion, contractDigest, diffs, advisorSeat, observedAt.',
      ].join("\n"), "30 minutes");
      if (alignReply.outcome !== "done") {
        const inspected = yield* inspectFailure(`advisor-contract-align/${round}/${alignmentAttempt}`, advisor.seat, advisor.threadId, advisor.worktree, alignReply.reason ?? "agent.try failed", 1, 10 + alignmentAttempt);
        if (inspected.kind !== "provider_quota") {
          yield* parkFailureEvidence(`advisor-contract-align/${round}/${alignmentAttempt}`, advisor.threadId, 10 + alignmentAttempt);
          return yield* stop("Advisor alignment failed without provider quota; 0 Worker calls were dispatched");
        }
        yield* recoverAdvisorQuota(`advisor-contract-align/${round}/${alignmentAttempt}`);
        alignReply = yield* agentTurn(`advisor-contract-align/${round}/${alignmentAttempt}/quota-retry`, advisor.seat, advisor.threadId, advisor.worktree, [
          "Retry protocol alignment on the same Advisor thread/worktree after verified quota recovery.",
          `Frozen contract digest ${digest}; contract ${JSON.stringify(currentContract)}`,
        ].join("\n"), "30 minutes");
        if (alignReply.outcome !== "done") {
          const retryFailure = yield* inspectFailure(`advisor-contract-align/${round}/${alignmentAttempt}/quota-retry`, advisor.seat, advisor.threadId, advisor.worktree, alignReply.reason ?? "agent.try failed", 2, 12 + alignmentAttempt);
          if (retryFailure.kind !== "provider_quota") yield* parkFailureEvidence(`advisor-contract-align/${round}/${alignmentAttempt}/quota-retry`, advisor.threadId, 12 + alignmentAttempt);
          return yield* stop("Advisor alignment remains blocked after one verified same-thread fallback");
        }
      }
      let signReply = yield* agentTurn(`leader-contract-signoff/${round}/${alignmentAttempt}`, leader.seat, leader.threadId, leader.worktree, [
        "Sign off only if this exact contract digest and protocol are acceptable. Do not alter the contract in the signoff response.",
        `Contract digest ${digest}; advisor alignment ${String(alignReply.value)}`,
        'Return JSON LeaderProtocolSignoff with leaderSeat, contractVersion, contractDigest, signedAt.',
      ].join("\n"), "30 minutes");
      if (signReply.outcome !== "done") {
        const inspected = yield* inspectFailure(`leader-contract-signoff/${round}/${alignmentAttempt}`, leader.seat, leader.threadId, leader.worktree, signReply.reason ?? "agent.try failed", 1, 20 + alignmentAttempt);
        if (inspected.kind !== "provider_quota") {
          yield* parkFailureEvidence(`leader-contract-signoff/${round}/${alignmentAttempt}`, leader.threadId, 20 + alignmentAttempt);
          return yield* stop("Leader signoff failed without provider quota; 0 Worker calls were dispatched");
        }
        yield* recoverLeaderQuota(inspected.evidence, `leader-contract-signoff/${round}/${alignmentAttempt}`);
        signReply = yield* agentTurn(`leader-contract-signoff/${round}/${alignmentAttempt}/quota-retry`, leader.seat, leader.threadId, leader.worktree, [
          "Retry the exact protocol signoff on the same Leader thread/worktree after verified quota recovery.",
          `Contract digest ${digest}; alignment ${String(alignReply.value)}`,
        ].join("\n"), "30 minutes");
        if (signReply.outcome !== "done") {
          const retryFailure = yield* inspectFailure(`leader-contract-signoff/${round}/${alignmentAttempt}/quota-retry`, leader.seat, leader.threadId, leader.worktree, signReply.reason ?? "agent.try failed", 2, 22 + alignmentAttempt);
          if (retryFailure.kind !== "provider_quota") yield* parkFailureEvidence(`leader-contract-signoff/${round}/${alignmentAttempt}/quota-retry`, leader.threadId, 22 + alignmentAttempt);
          return yield* stop("Leader signoff remains blocked after one bounded same-thread retry");
        }
      }
      try {
        advisorAlignment = extractJson(String(alignReply.value)) as ProtocolAlignmentRecord;
        leaderSignoff = extractJson(String(signReply.value)) as LeaderProtocolSignoff;
      } catch (error) { return yield* stop(`protocol alignment records are not valid JSON: ${String(error)}`); }
      const validation = validateProtocolAlignment(currentContract, advisorAlignment, leaderSignoff);
      const seatsMatch = advisorAlignment.advisorSeat === advisor.seat && leaderSignoff.leaderSeat === leader.seat;
      if (validation.ok && validation.dispatchAllowed && validation.workerDispatches === 1 && seatsMatch) { aligned = true; break; }
      if (alignmentAttempt < 2) {
        let revised = yield* agentTurn(`leader-contract-draft/${round}/revise/${alignmentAttempt + 1}`, leader.seat, leader.threadId, leader.worktree, [
          "Revise the contract to resolve the listed protocol differences. Return a new JSON TaskContract and RoundPlan.",
          `Current contract: ${JSON.stringify(currentContract)}`,
          `Alignment/signoff validation: ${validation.error ?? (seatsMatch ? "diverged" : "Advisor/Leader signature seat mismatch")}`,
          'Return only JSON: {"contract":<TaskContract>,"roundPlan":<RoundPlan>}.',
        ].join("\n"), "1 hour");
        if (revised.outcome !== "done") {
          const inspected = yield* inspectFailure(`leader-contract-draft/${round}/revise/${alignmentAttempt + 1}`, leader.seat, leader.threadId, leader.worktree, revised.reason ?? "agent.try failed", 1, 30 + alignmentAttempt);
          if (inspected.kind !== "provider_quota") {
            yield* parkFailureEvidence(`leader-contract-draft/${round}/revise/${alignmentAttempt + 1}`, leader.threadId, 30 + alignmentAttempt);
            return yield* stop("contract revision failed without provider quota; 0 Worker calls were dispatched");
          }
          yield* recoverLeaderQuota(inspected.evidence, `leader-contract-draft/${round}/revise/${alignmentAttempt + 1}`);
          revised = yield* agentTurn(`leader-contract-draft/${round}/revise/${alignmentAttempt + 1}/quota-retry`, leader.seat, leader.threadId, leader.worktree, [
            "Retry the contract revision on the same Leader thread/worktree after verified quota recovery.",
            `Current contract: ${JSON.stringify(currentContract)}; alignment issue: ${validation.error ?? "diverged"}`,
          ].join("\n"), "1 hour");
          if (revised.outcome !== "done") {
            const retryFailure = yield* inspectFailure(`leader-contract-draft/${round}/revise/${alignmentAttempt + 1}/quota-retry`, leader.seat, leader.threadId, leader.worktree, revised.reason ?? "agent.try failed", 2, 32 + alignmentAttempt);
            if (retryFailure.kind !== "provider_quota") yield* parkFailureEvidence(`leader-contract-draft/${round}/revise/${alignmentAttempt + 1}/quota-retry`, leader.threadId, 32 + alignmentAttempt);
            return yield* stop("contract revision remains blocked; 0 Worker calls were dispatched");
          }
        }
        try { draftValue = extractJson(String(revised.value)) as { contract?: TaskContract; roundPlan?: unknown }; }
        catch (error) { return yield* stop(`revised contract is invalid JSON; 0 Worker calls were dispatched: ${String(error)}`); }
        if (!draftValue.contract || !draftValue.roundPlan || !validateTaskContract(draftValue.contract).ok) return yield* stop("revised contract/plan invalid; 0 Worker calls were dispatched");
        try { currentContract = applySlurmPolicy({ ...draftValue.contract, round }); }
        catch (error) { return yield* stop(String(error)); }
        const revisedPlan = validateRoundPlan(draftValue.roundPlan, SEAT_IDS, { paidRunEnabled: paidRun, contextWorktrees: { leader: leader.worktree, advisor: advisor.worktree, reviewer: reviewer.worktree } });
        if (!revisedPlan.ok || !revisedPlan.value) return yield* stop(`revised plan invalid; 0 Worker calls were dispatched: ${revisedPlan.error}`);
        if (revisedPlan.value.leaderSeat !== leader.seat || revisedPlan.value.reviewSeat !== reviewer.seat) return yield* stop("revised plan leader/reviewer seats do not match bound threads; 0 Worker calls were dispatched");
        frozenPlan = {
          ...revisedPlan.value,
          workers: revisedPlan.value.workers.map((worker) => ({ ...worker, brief: renderFrozenWorkerBrief(currentContract!, { role: `Worker ${worker.seat}`, goal: currentContract!.roundGoal, allowedWritePaths: currentContract!.allowedWritePaths }) })),
        };
        currentPlan = frozenPlan;
        digest = contractDigest(currentContract);
      }
    }
    if (!aligned || !advisorAlignment || !leaderSignoff) {
      holdReason = "protocol alignment did not converge within the bounded attempts; zero Worker calls were dispatched";
      yield* publishState(`alignment-held-${round}`, "paused-contract-alignment");
      return yield* stop(holdReason);
    }

    if (frozenPlan.leaderSeat !== leader.seat) {
      const finalPlanCheck = validateRoundPlan({ ...frozenPlan, leaderSeat: leader.seat }, SEAT_IDS, {
        paidRunEnabled: paidRun,
        contextWorktrees: { leader: leader.worktree, advisor: advisor.worktree, reviewer: reviewer.worktree },
      });
      if (!finalPlanCheck.ok || !finalPlanCheck.value) return yield* stop(`quota-routed Leader plan rejected before Worker dispatch: ${finalPlanCheck.error}`);
      frozenPlan = { ...frozenPlan, leaderSeat: leader.seat };
      currentPlan = frozenPlan;
    }

    frozenDigest = contractDigest(currentContract);
    yield* step(`freeze-contract/${round}`, { returns: Schema.String }, Effect.gen(function* () {
      yield* store.entry(storeKey(`contract/${round}`), Schema.String).set(JSON.stringify(currentContract));
      yield* store.entry(storeKey(`contractDigest/${round}`), Schema.String).set(frozenDigest);
      return frozenDigest;
    }));
    yield* publishState(`contract-frozen-${round}`, "workers-ready");

    if (p.slurmRequestJson) {
      if (!p.slurmPolicy) return yield* stop("Slurm request requires an explicit frozen slurmPolicy");
      let request: Record<string, unknown>;
      try { request = JSON.parse(p.slurmRequestJson) as Record<string, unknown>; }
      catch (error) { return yield* stop(`slurmRequestJson is invalid: ${String(error)}`); }
      const jobKey = typeof request.jobKey === "string" ? request.jobKey : String(request.jobName ?? "");
      if (!/^[A-Za-z0-9._-]+$/.test(jobKey) || typeof request.jobName !== "string" || typeof request.outputPath !== "string") return yield* stop("Slurm request needs safe jobKey, jobName, and outputPath");
      const submissionKey = `${run.id}/round/${round}/${jobKey}`;
      const normalizedRequest = { ...request, comment: submissionKey, jobKey };
      yield* store.entry(storeKey(`slurm-request/${round}/${jobKey}`), Schema.String).set(JSON.stringify(normalizedRequest));
      let submitted: any;
      for (let refresh = 0; refresh < MAX_MACHINE_REFRESHES; refresh += 1) {
        const gate = refresh === 0 ? `slurm-submit/${round}/${jobKey}` : `slurm-submit/${round}/${jobKey}/refresh/${refresh}`;
        yield* publishState(`slurm-submit-${round}-${refresh}`, "slurm-submit", { waitName: gate, kind: "slurm-submit", requestKey: `${run.id}/${gate}`, createdAt: new Date().toISOString() });
        submitted = yield* wait(gate, { returns: SlurmSubmitResultSchema, timeout: GATE_TIMEOUT });
        if (!Option.isNone(submitted)) break;
      }
      if (Option.isNone(submitted)) return yield* stop("Slurm submission gate timed out after bounded machine refreshes");
      if (submitted.value.status === "approval-required") {
        const approvalGate = `approval-escalation/${round}/slurm-${jobKey}`;
        yield* publishState(`slurm-approval-${round}`, "approval-escalation", { waitName: approvalGate, kind: "approval-escalation", requestKey: `${run.id}/${approvalGate}`, createdAt: new Date().toISOString() });
        const approval = yield* wait(approvalGate, { returns: Schema.Struct({ runId: Schema.String, round: Schema.Number, gate: Schema.String, label: Schema.String, authorized: Schema.Boolean, actor: Schema.String, observedAt: Schema.String, source: Schema.String }), timeout: "14 days" });
        if (Option.isNone(approval) || approval.value.runId !== run.id || approval.value.round !== round || approval.value.gate !== approvalGate || approval.value.label !== `slurm-${jobKey}` || approval.value.authorized !== true || approval.value.source !== "user-approval") return yield* stop("Slurm escalation approval is missing or mismatched");
        return yield* stop("Slurm authorization changes require a revised TaskContract and a new frozen dispatch round");
      }
      if (submitted.value.event !== "slurm-submit" || submitted.value.status !== "submitted" || submitted.value.submissionKey !== submissionKey || submitted.value.round !== round || submitted.value.contractDigest !== frozenDigest || !submitted.value.jobId) return yield* stop("Slurm submission receipt is not bound to the frozen request/contract");
      const terminalGate = `slurm-terminal/${round}/${jobKey}`;
      yield* publishState(`slurm-terminal-${round}`, "slurm-terminal", { waitName: terminalGate, kind: "slurm-terminal", requestKey: `${run.id}/${terminalGate}`, createdAt: new Date().toISOString() });
      const terminal = yield* wait(terminalGate, { returns: SlurmTerminalSchema, timeout: "14 days" });
      if (Option.isNone(terminal) || terminal.value.event !== "slurm-terminal" || terminal.value.runId !== run.id || terminal.value.round !== round || terminal.value.jobId !== submitted.value.jobId || terminal.value.submissionKey !== submissionKey || terminal.value.contractDigest !== frozenDigest || terminal.value.state.split(" ")[0] !== "COMPLETED" || terminal.value.exitCode !== "0:0") return yield* stop("Slurm terminal event failed top-level job/artifact verification");
    }

    activeRoster = frozenPlan.workers.map((worker) => ({ seat: worker.seat, threadId: worker.threadId, worktree: worker.worktree }));
    const workerCommits: { threadId: string; commitSha: string }[] = [];
    for (let index = 0; index < frozenPlan.workers.length; index += 1) {
      const worker = frozenPlan.workers[index];
      let effectiveSeat = worker.seat;
      const brief = worker.brief;
      const callLabel = `worker/${round}/${index}`;
      let reply = yield* agentTurn(callLabel, effectiveSeat, worker.threadId, worker.worktree, brief, "2 hours");
      if (reply.outcome !== "done") {
        const inspected = yield* inspectFailure(callLabel, effectiveSeat, worker.threadId, worker.worktree, reply.reason ?? "agent.try failed", 1, index);
        if (inspected.kind !== "provider_quota") {
          yield* wait(`failure-evidence/${round}/${index}/${worker.threadId}`, { returns: Schema.Struct({ resolved: Schema.Boolean, source: Schema.String }), timeout: "14 days" });
          return yield* stop("Worker failure is not provider quota; failure-evidence parked with zero migrations and zero paid calls");
        }
        const recoveryGate = `recovery/${round}/${index}/${worker.threadId}`;
        const recovery = yield* wait(recoveryGate, {
          returns: Schema.Struct({
            preflight: BoundQuotaSchema,
            verification: BoundVerifySchema,
            snoozed: Schema.optional(Schema.Boolean),
          }),
          timeout: "14 days",
        });
        if (Option.isNone(recovery)) return yield* stop("Worker quota recovery parked until an authorized same-thread migration is available");
        const migratedSeat = recovery.value.preflight.seatId;
        if (!workerMigration(effectiveSeat, [migratedSeat], { paidRunEnabled: paidRun }).seatId) return yield* stop("Worker quota recovery proposed an unauthorized seat");
        const preflightValid = validateQuotaEvidence(recovery.value.preflight, migratedSeat);
        if (!preflightValid.ok || recovery.value.preflight.runId !== run.id || recovery.value.preflight.round !== round || recovery.value.preflight.gate !== recoveryGate
          || recovery.value.preflight.status !== "available" || recovery.value.preflight.threadId !== worker.threadId || recovery.value.preflight.worktree !== worker.worktree
          || recovery.value.preflight.instanceId !== modelSelectionFor(migratedSeat as never).instanceId) return yield* stop("Worker recovery quota evidence changed seat, thread, worktree, or run binding");
        const verified = validateBoundVerifyMetadataV25(recovery.value.verification, { runId: run.id, round, gate: recoveryGate, seatId: migratedSeat });
        if (!verified.ok || !verifyThreadEvent(recovery.value.verification, { seatId: migratedSeat as never, threadId: worker.threadId, worktree: worker.worktree }).ok) return yield* stop("Worker recovery configure/readback failed exact thread/options binding");
        if (!(yield* reservePaid(`${callLabel}/recovery`, migratedSeat))) return yield* stop("Paid recovery call denied; no retry was made");
        effectiveSeat = migratedSeat;
        activeRoster[index] = { ...activeRoster[index], seat: migratedSeat };
        frozenPlan.workers[index] = { ...frozenPlan.workers[index], seat: migratedSeat };
        reply = yield* within(`team-agent/${callLabel}/retry`, { limit: 1 }, agent.try(callLabel, { thread: { threadId: worker.threadId }, brief, timeout: "2 hours" }));
        if (reply.outcome !== "done") {
          const retryFailure = yield* inspectFailure(`${callLabel}/retry`, effectiveSeat, worker.threadId, worker.worktree, reply.reason ?? "agent.try failed", 2, 100 + index);
          if (retryFailure.kind !== "provider_quota") yield* parkFailureEvidence(`${callLabel}/retry`, worker.threadId, 100 + index);
          return yield* stop(`same-thread worker retry failed: ${reply.reason ?? "unknown failure"}`);
        }
      }
      if (reply.thread?.threadId !== worker.threadId) return yield* stop(`worker ${index} returned a different thread identity`);
      let report: { commitSha?: string; summary?: string };
      try { report = extractJson(String(reply.value)) as { commitSha?: string; summary?: string }; }
      catch (error) { return yield* stop(`worker ${index} report is not valid JSON: ${String(error)}`); }
      if (typeof report.commitSha !== "string" || !/^[0-9a-f]{40}$/i.test(report.commitSha)) return yield* stop(`worker ${index} omitted a full commit SHA`);
      workerCommits.push({ threadId: worker.threadId, commitSha: report.commitSha });
    }
    let workerEvidence: any;
    for (let refresh = 0; refresh < MAX_MACHINE_REFRESHES; refresh += 1) {
      const gate = refresh === 0 ? `worker-evidence/${round}` : `worker-evidence/${round}/retry/${refresh}`;
      yield* publishState(`workers-done-${round}-${refresh}`, "worker-evidence", { waitName: gate, kind: "worker-evidence", requestKey: `${run.id}/${gate}`, createdAt: new Date().toISOString() });
      workerEvidence = yield* wait(gate, { returns: WorkerEvidenceSchema, timeout: GATE_TIMEOUT });
      if (!Option.isNone(workerEvidence)) break;
    }
    if (Option.isNone(workerEvidence)) return yield* stop("worker-evidence ordinary gate timed out after bounded refreshes");
    const evidenceCheck = validateVerifiedWorkerEvidence(workerEvidence.value, {
      runId: run.id,
      round,
      baseSha: p.baseSha,
      workers: frozenPlan.workers,
    });
    if (!evidenceCheck.ok) return yield* stop(`worker evidence rejected: ${evidenceCheck.error ?? workerEvidence.value.holdReason ?? "binding/status mismatch"}`);
    for (const verifiedWorker of workerEvidence.value.workers as { threadId: string; commitSha: string }[]) {
      const reported = workerCommits.find((item) => item.threadId === verifiedWorker.threadId);
      if (!reported || reported.commitSha.toLowerCase() !== verifiedWorker.commitSha.toLowerCase()) {
        return yield* stop(`worker self-reported commit (${reported?.commitSha ?? "missing"}) does not match coordinator-verified HEAD (${verifiedWorker.commitSha}) for ${verifiedWorker.threadId}`);
      }
    }
    verifiedWorkerCommits = (workerEvidence.value.workers as { threadId: string; commitSha: string }[]).map((entry) => ({
      threadId: entry.threadId,
      commitSha: entry.commitSha,
    }));

    let integration: any;
    for (let refresh = 0; refresh < MAX_MACHINE_REFRESHES; refresh += 1) {
      const gate = refresh === 0 ? `integration/${round}` : `integration/${round}/retry/${refresh}`;
      yield* publishState(`integration-start-${round}-${refresh}`, "integration", { waitName: gate, kind: "integration", requestKey: `${run.id}/${gate}`, createdAt: new Date().toISOString() });
      integration = yield* wait(gate, { returns: IntegrationSchema, timeout: GATE_TIMEOUT });
      if (!Option.isNone(integration)) break;
    }
    if (Option.isNone(integration)) return yield* stop("integration ordinary gate timed out after bounded refreshes");
    if (integration.value.runId !== run.id || integration.value.round !== round || integration.value.status !== "ok" || integration.value.clean !== true || integration.value.ancestryOk !== true || integration.value.uncommitted !== 0 || integration.value.tests.some((test) => test.exitCode !== 0)) return yield* stop(`integration evidence rejected: ${integration.value.holdReason ?? "dirty, stale, or failing integration"}`);
    integratedCommitSha = integration.value.commitSha;

    }

    let reviewGate: any;
    for (let refresh = 0; refresh < MAX_MACHINE_REFRESHES; refresh += 1) {
      const gate = refresh === 0 ? `review/${round}` : `review/${round}/refresh/${refresh}`;
      yield* publishState(`review-gate-${round}-${refresh}`, "review-preflight", { waitName: gate, kind: "review", expectedCommitSha: integratedCommitSha, requestKey: `${run.id}/${gate}`, createdAt: new Date().toISOString() });
      reviewGate = yield* wait(gate, { returns: ReviewGateSchema, timeout: GATE_TIMEOUT });
      if (!Option.isNone(reviewGate)) break;
    }
    if (Option.isNone(reviewGate)) return yield* stop("review machine gate timed out after bounded coordinator recovery");
    if (reviewGate.value.runId !== run.id || reviewGate.value.round !== round || reviewGate.value.reviewerWorktreeClean !== true || reviewGate.value.reviewedCommitSha !== integratedCommitSha || reviewGate.value.verifiedIntegrationCommit !== integratedCommitSha || reviewGate.value.source !== "coordinator:reviewer-git-check") return yield* stop("review gate is dirty or not pinned to the verified integration commit");

    const reviewerCheck = reviewerAllowed(reviewer.seat, leader.seat);
    if (!reviewerCheck.ok) return yield* stop(`Reviewer seat rejected: ${reviewerCheck.error}`);
    const reviewReply = yield* agentTurn(`review/${round}`, reviewer.seat, reviewer.threadId, reviewer.worktree, [
      "You are a read-only reviewer on a clean, separate worktree. Do not edit.",
      `Task ${p.taskId}; contract digest ${frozenDigest}; reviewed commit ${integratedCommitSha}.`,
      `Round acceptance: ${JSON.stringify(currentContract.roundAcceptance)}.`,
      `Overall goal: ${currentContract.overallGoal}; overall acceptance: ${JSON.stringify(currentContract.overallGoalAcceptance)}; pending overall items: ${JSON.stringify(pendingOverallItems)}.`,
      'Return only JSON: {"reviewedCommitSha":"...","reviewerWorktreeClean":true,"readOnly":true,"findings":[{"severity":"P0|P1|P2|P3","scope":"in_round|out_of_scope_pending","clauseRef":"...","summary":"...","evidence":"..."}]}',
    ].join("\n"), "1 hour");
    let finalReviewReply = reviewReply;
    if (reviewReply.outcome !== "done") {
      const inspected = yield* inspectFailure(`review/${round}`, reviewer.seat, reviewer.threadId, reviewer.worktree, reviewReply.reason ?? "agent.try failed", 1, 50);
      if (inspected.kind !== "provider_quota") {
        yield* parkFailureEvidence(`review/${round}`, reviewer.threadId, 50);
        return yield* stop("Reviewer failure is not provider quota; no migration or paid call was attempted");
      }
      yield* requireQuotaRecovery("reviewer", reviewer.seat, reviewer.threadId, reviewer.worktree, 51);
      finalReviewReply = yield* agentTurn(`review/${round}/quota-retry`, reviewer.seat, reviewer.threadId, reviewer.worktree, [
        "Retry the same read-only review on the same Reviewer thread and worktree after quota recovery.",
        `Pinned integration commit: ${integratedCommitSha}; task ${p.taskId}.`,
      ].join("\n"), "1 hour");
      if (finalReviewReply.outcome !== "done") {
        const retryFailure = yield* inspectFailure(`review/${round}/quota-retry`, reviewer.seat, reviewer.threadId, reviewer.worktree, finalReviewReply.reason ?? "agent.try failed", 2, 51);
        if (retryFailure.kind !== "provider_quota") yield* parkFailureEvidence(`review/${round}/quota-retry`, reviewer.threadId, 51);
        return yield* stop("Reviewer remains blocked; no unauthorized replacement was made");
      }
    }
    let review: unknown;
    try { review = extractJson(String(finalReviewReply.value)); }
    catch (error) { return yield* stop(`review is invalid JSON: ${String(error)}`); }
    const checkedReview = validateScopeClassifiedReview(review, { pinnedCommitSha: integratedCommitSha });
    if (!checkedReview.ok) return yield* stop(`scope-classified review rejected: ${checkedReview.error}`);
    pendingOverallItems = [...pendingOverallItems, ...checkedReview.pendingOverallItems];
    inRoundBlocking = checkedReview.inRoundBlocking;
    yield* store.entry(storeKey(`pendingOverallItems/${round}`), Schema.String).set(JSON.stringify(pendingOverallItems));
    if (inRoundBlocking.length > 0) return yield* stop("in-round P0/P1 findings block advancement; repair is required");

    let reviewReady = yield* agentTurn(`leader-review-decision/${round}`, leader.seat, leader.threadId, leader.worktree, [
      "Decide whether to continue or close using only the frozen contract and verified review evidence.",
      `Review: ${JSON.stringify(review)}; pending overall items: ${JSON.stringify(pendingOverallItems)}.`,
      'Return only JSON: {"decision":"continue|close","nextTasks":["..."]}.',
    ].join("\n"), "30 minutes");
    if (reviewReady.outcome !== "done") {
      const inspected = yield* inspectFailure(`leader-review-decision/${round}`, leader.seat, leader.threadId, leader.worktree, reviewReady.reason ?? "agent.try failed", 1, 40);
      if (inspected.kind !== "provider_quota") {
        yield* parkFailureEvidence(`leader-review-decision/${round}`, leader.threadId, 40);
        return yield* stop("Leader review decision failed without provider quota; no migration or paid call was attempted");
      }
      yield* recoverLeaderQuota(inspected.evidence, `leader-review-decision/${round}`);
      reviewReady = yield* agentTurn(`leader-review-decision/${round}/quota-retry`, leader.seat, leader.threadId, leader.worktree, [
        "Retry the evidence-based decision on the same Leader thread/worktree after verified quota recovery.",
        `Review: ${JSON.stringify(review)}; pending overall items: ${JSON.stringify(pendingOverallItems)}.`,
      ].join("\n"), "30 minutes");
      if (reviewReady.outcome !== "done") {
        const retryFailure = yield* inspectFailure(`leader-review-decision/${round}/quota-retry`, leader.seat, leader.threadId, leader.worktree, reviewReady.reason ?? "agent.try failed", 2, 41);
        if (retryFailure.kind !== "provider_quota") yield* parkFailureEvidence(`leader-review-decision/${round}/quota-retry`, leader.threadId, 41);
        return yield* stop("Leader review decision remains blocked after one bounded same-thread retry");
      }
    }
    let decision: { decision?: string; nextTasks?: string[] };
    try { decision = extractJson(String(reviewReady.value)) as { decision?: string; nextTasks?: string[] }; }
    catch (error) { return yield* stop(`Leader review decision is invalid JSON: ${String(error)}`); }
    if (decision.decision === "continue") {
      round += 1;
      currentContract = { ...currentContract, round, baseSha: integratedCommitSha, roundInputs: [...(decision.nextTasks ?? [])] };
      continue;
    }
    if (decision.decision !== "close") return yield* stop("Leader decision must be continue or close");

    yield* publishState(`closure-authorization-${round}`, "closure-authorization", { waitName: `closure-authorization/${round}`, kind: "closure-authorization", expectedCommitSha: integratedCommitSha, requestKey: `${run.id}/closure-authorization/${round}`, createdAt: new Date().toISOString() });
    const auth = yield* wait(`closure-authorization/${round}`, { returns: Schema.Struct({ authorized: Schema.Boolean, runId: Schema.String, round: Schema.Number, commitSha: Schema.String, branch: Schema.String, actor: Schema.String, source: Schema.String }), timeout: "14 days" });
    if (Option.isNone(auth) || auth.value.authorized !== true || auth.value.runId !== run.id || auth.value.round !== round || auth.value.commitSha !== integratedCommitSha || auth.value.branch !== p.branch || auth.value.source !== "user-approval") return yield* stop("closure authorization missing or mismatched");

    let repo: any;
    for (let refresh = 0; refresh < MAX_MACHINE_REFRESHES; refresh += 1) {
      const gate = refresh === 0 ? "repo-verified" : `repo-verified/refresh/${refresh}`;
      yield* publishState(`repo-verified-${round}-${refresh}`, "repo-verified", { waitName: gate, kind: "repo-verified", expectedCommitSha: integratedCommitSha, requestKey: `${run.id}/${gate}`, createdAt: new Date().toISOString() });
      repo = yield* wait(gate, { returns: Schema.Struct({ branch: Schema.String, headSha: Schema.String, clean: Schema.Boolean, ancestryOk: Schema.Boolean, uncommitted: Schema.Number }), timeout: GATE_TIMEOUT });
      if (!Option.isNone(repo)) break;
    }
    if (Option.isNone(repo) || repo.value.branch !== p.branch || repo.value.headSha !== integratedCommitSha || repo.value.clean !== true || repo.value.ancestryOk !== true || repo.value.uncommitted !== 0) return yield* stop("repo-verified proof must match the reviewed commit before closure");

    const closeState = yield* step(`issue-state-before-close/${round}`, { returns: Schema.Struct({ ok: Schema.Boolean, state: Schema.String, closedState: Schema.String, actualCloseReason: Schema.String }) }, Effect.gen(function* () {
      return yield* Effect.match(issues.read(address), {
        onFailure: () => ({ ok: false, state: "", closedState: "", actualCloseReason: "" }),
        onSuccess: (detail) => {
          const value = detail as { state?: { category?: string; name?: string; closeReason?: string } | string; states?: { category?: string; name?: string; closeReason?: string }[] };
          const state = typeof value.state === "string" ? value.state : (value.state?.category ?? value.state?.name ?? "");
          const actualCloseReason = typeof value.state === "object" && value.state ? (value.state.closeReason ?? value.state.name ?? "") : "";
          const closedState = value.states?.find((item) => item.category === "closed" && item.closeReason === "completed")?.name ?? "";
          return { ok: true, state, closedState, actualCloseReason };
        },
      });
    }));
    if (!closeState.ok) return yield* stop("issue read failed before closure");
    const effectiveCloseState = closeState.state === "closed" || closeState.state === "closed-completed"
      ? (closeState.actualCloseReason || closeState.closedState || closeState.state)
      : closeState.closedState;
    const closureGate = closureAllowedWithContract({ pendingOverallItems, inRoundBlocking, issueCloseState: effectiveCloseState });
    if (!closureGate.ok) return yield* stop(`closure blocked: ${closureGate.error}`);
    if (closeState.state !== "closed" && closeState.state !== "closed-completed") {
      if (p.mode === "smoke") return yield* stop("smoke mode cannot close an issue");
      let needsExternalReceipt = !closeState.closedState
        || closeState.closedState.toLowerCase() === "not planned"
        || closeState.closedState.toLowerCase() === "duplicate";
      if (!needsExternalReceipt) {
        const closed = yield* step(`issue-close/${round}`, { returns: Schema.Boolean }, Effect.gen(function* () {
          return yield* Effect.match(issues.setState(address, closeState.closedState), { onFailure: () => false, onSuccess: () => true });
        }));
        needsExternalReceipt = !closed;
      }
      if (needsExternalReceipt) {
        const receipt = yield* wait("external-closure-receipt", { returns: ExternalClosureReceiptSchema, timeout: "14 days" });
        if (Option.isNone(receipt)) return yield* stop("external closure receipt expired");
        const validReceipt = validateExternalClosureReceiptFor(receipt.value, { issueKey: address.key, commitSha: integratedCommitSha });
        if (!validReceipt.ok) return yield* stop(`external closure receipt rejected: ${validReceipt.error}`);
      }
      const closureReadback = yield* step(`issue-close-readback/${round}`, { returns: Schema.Boolean }, Effect.gen(function* () {
        return yield* Effect.match(issues.read(address), {
          onFailure: () => false,
          onSuccess: (detail) => {
            const value = detail as { state?: { category?: string } | string };
            return typeof value.state === "string" ? value.state === "closed" : value.state?.category === "closed";
          },
        });
      }));
      if (!closureReadback) return yield* stop("issue close was not confirmed by native readback");
    }
    yield* publishState(`push-receipt-${round}`, "push-receipt", { waitName: "push-receipt", kind: "push-receipt", expectedCommitSha: integratedCommitSha, requestKey: `${run.id}/push-receipt/${round}`, createdAt: new Date().toISOString() });
    const push = yield* wait("push-receipt", { returns: Schema.Struct({ pushed: Schema.Boolean, force: Schema.Boolean, branch: Schema.String, commitSha: Schema.String, remoteSha: Schema.String }), timeout: "14 days" });
    if (Option.isNone(push) || push.value.pushed !== true || push.value.force !== false || push.value.branch !== p.branch || push.value.commitSha !== integratedCommitSha || push.value.remoteSha !== integratedCommitSha) return yield* stop("push receipt must prove the exact reviewed remote commit and non-force push");
    if (p.autoCommentEnabled === true && p.mode === "normal") {
      const marker = `<!-- t3-team-v25:${run.id}:round-${round}:closure -->`;
      const commentKey = storeKey(`comment/closure/${round}`);
      const priorComment = yield* store.entry(commentKey, Schema.String).get;
      if (Option.isNone(priorComment)) {
        const posted = yield* step(`issue-comment/closure/${round}`, { returns: Schema.Boolean }, Effect.gen(function* () {
          return yield* Effect.match(issues.comment(address, [
            marker,
            `V2.5 closed-loop run completed for task ${p.taskId}. Reviewed and pushed commit \`${integratedCommitSha}\`; contract digest \`${frozenDigest}\`.`,
          ].join("\n")), { onFailure: () => false, onSuccess: () => true });
        }));
        if (posted) yield* store.entry(commentKey, Schema.String).set(marker);
      }
    }
    finalResult = { closed: true, round, contractDigest: frozenDigest, integratedCommitSha };
    break;
  }

  if (!finalResult) {
    holdReason = `maxRounds=${maxRounds} reached before authorized closure`;
    yield* publishState("max-rounds", "paused-max-rounds");
    return yield* stop(holdReason);
  }
  yield* publishState("completed", "completed");
  return yield* step("finish", {
    returns: Schema.Struct({ completed: Schema.Boolean, round: Schema.Number, contractDigest: Schema.String, integratedCommitSha: Schema.String, autoCommentEnabled: Schema.Boolean }),
  }, Effect.succeed({ ...finalResult, completed: true, autoCommentEnabled: p.autoCommentEnabled === true }));
}));
