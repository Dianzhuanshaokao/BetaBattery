// Pure coordinator state machine, gate routing, signal deduplication, and
// real-evidence verification helpers. No I/O, no child_process, no secrets.

import { buildActionRequest, type ActionRequest } from "./controller-actions.ts";
import {
  SEATS,
  isApiSeat,
  isSeatId,
  modelSelectionFor,
  verifySeatSelection,
  verifyThreadEvent,
  workerMigration,
  type ModelOption,
  type ModelSelection,
  type SeatId,
} from "./model-policy.ts";
import {
  latestEvidenceFor,
  looksLikeQuota,
  validateQuotaEvidence,
  type QuotaEvidence,
} from "./quota-evidence.ts";
import {
  isTrustedSource,
  validateIntegrationEvidence,
  validateRepoState,
  validateVerifiedWorkerEvidence,
  type VerifiedIntegrationEvent,
  type VerifiedWorkerEvidenceEvent,
  type VerifiedWorkerTest,
} from "./team-loop.ts";
import { freshnessDecision } from "./team-runtime.ts";

export interface RosterEntry {
  seat: string;
  threadId: string;
  worktree: string;
}

export interface CoordinatorRoundPlan {
  leaderSeat: string;
  workers: { seat: string; threadId: string; worktree: string; brief: string }[];
  concurrency: number;
  reviewSeat: string;
}

export interface CoordinatorPendingWait {
  waitName: string;
  kind: string;
  expectedSeat?: string;
  expectedThreadId?: string;
  expectedWorktree?: string;
  expectedCommitSha?: string;
  requestKey: string;
  createdAt: string;
}

export interface CoordinatorStateSnapshot {
  runId: string;
  workflow: string;
  taskId: string;
  mode: string;
  issueKey: string;
  issueScope: string;
  branch: string;
  baseSha: string;
  round: number;
  phase: string;
  pendingWait?: CoordinatorPendingWait;
  leader: RosterEntry;
  advisor: RosterEntry;
  reviewer: RosterEntry;
  activeRoster: RosterEntry[];
  currentPlan?: CoordinatorRoundPlan;
  workerOutcomes?: { seat: string; threadId: string; outcome: string; reason?: string; selfReportedSummary?: string }[];
  verifiedWorkerCommits?: { threadId: string; commitSha: string }[];
  integratedCommitSha?: string;
  lastReview?: { commitSha: string; verdict: string; blocking: boolean; approved: boolean; findingsCount: number };
  pendingTasks: string[];
  holdReason?: string;
  holdNeedsUser?: boolean;
  updatedAt: string;
}

export interface SentSignalRecord {
  waitName: string;
  signalId: string;
  sentAt: string;
  round: number;
  kind: string;
  payloadDigest: string;
}

export interface CoordinatorCheckpoint {
  version: 1;
  runId: string;
  workflow: string;
  controllerId: string;
  status: "active" | "paused_hold" | "completed" | "stopped" | "cancelled";
  holdReason?: string;
  holdNeedsUser?: boolean;
  holdGate?: string;
  sentSignals: Record<string, SentSignalRecord>;
  actionRequests: ActionRequest[];
  updatedAt: string;
}

export interface T3RunStepSummary {
  name: string;
  kind: string;
  status: string;
  attempts?: number;
  detail?: string | null;
  result?: unknown;
}

export interface T3RunShowSnapshot {
  run: {
    runId: string;
    workflow: string;
    status: string;
    detail?: string | null;
    result?: unknown;
  };
  steps: T3RunStepSummary[];
}

export interface LiveThreadInfo {
  threadId: string;
  worktreePath: string;
  providerInstanceId: string;
  model: string;
  snoozed: boolean;
  status: string;
  error?: string | null;
  modelSelection?: ModelSelection;
}

export interface VerifiedThreadReceipt {
  runId?: string;
  round?: number;
  gate?: string;
  seatId?: string;
  threadId: string;
  worktree: string;
  modelSelection: ModelSelection;
  snoozed?: boolean;
  checkedAt: string;
  source: string;
}

export interface BoundReceiptLedgerEntry {
  key: string;
  runId: string;
  round: number;
  gate: string;
  seatId: string;
  threadId: string;
  worktree: string;
  ok: boolean;
  error?: string;
  receipt?: VerifiedThreadReceipt;
  observedAt: string;
}

export interface ReceiptBridgeCheckpoint {
  version: 1;
  runId: string;
  entries: Record<string, BoundReceiptLedgerEntry>;
  updatedAt: string;
}

export function normalizeModelSelectionOptions(raw: unknown): ModelOption[] {
  if (Array.isArray(raw)) {
    const out: ModelOption[] = [];
    for (const item of raw) {
      if (item && typeof item === "object" && typeof (item as { id?: unknown }).id === "string") {
        const val = (item as { value?: unknown }).value;
        if (typeof val === "string" || typeof val === "number" || typeof val === "boolean") {
          out.push({ id: (item as { id: string }).id, value: String(val) });
        }
      }
    }
    return out;
  }
  if (raw && typeof raw === "object") {
    const out: ModelOption[] = [];
    for (const [id, val] of Object.entries(raw as Record<string, unknown>)) {
      if (typeof val === "string" || typeof val === "number" || typeof val === "boolean") {
        out.push({ id, value: String(val) });
      }
    }
    return out;
  }
  return [];
}

export function receiptStoreKey(workflowName: string, runId: string, round: number, gate: string): string {
  const prefix = workflowName === "betabattery-team-v241"
    ? `betabattery/team-v241/${runId}`
    : `betabattery/team-v242/${runId}`;
  return `${prefix}/receipts/verify/${round}/${sanitizeIdSegment(gate)}`;
}

export function bridgeLedgerKey(runId: string, round: number, gate: string, threadId: string, seatId: string): string {
  return [runId, String(round), sanitizeIdSegment(gate), sanitizeIdSegment(threadId), seatId].join("::");
}

export function validateBoundThreadReceipt(
  receipt: unknown,
  expected: {
    runId: string;
    round: number;
    gate: string;
    seatId: string;
    threadId: string;
    worktree: string;
    nowIso: string;
    maxFreshMinutes: number;
  },
): { ok: boolean; normalized?: VerifiedThreadReceipt; error?: string } {
  if (!receipt || typeof receipt !== "object") return { ok: false, error: "thread receipt is missing" };
  const rec = receipt as Partial<VerifiedThreadReceipt>;
  if (!isSeatId(expected.seatId)) return { ok: false, error: `invalid expected seat: ${expected.seatId}` };
  if (rec.runId !== undefined && rec.runId !== expected.runId) {
    return { ok: false, error: `receipt runId mismatch: ${String(rec.runId)} != ${expected.runId}` };
  }
  if (rec.round !== undefined && rec.round !== expected.round) {
    return { ok: false, error: `receipt round mismatch: ${String(rec.round)} != ${expected.round}` };
  }
  if (rec.gate !== undefined && rec.gate !== expected.gate) {
    return { ok: false, error: `receipt gate mismatch: ${String(rec.gate)} != ${expected.gate}` };
  }
  if (rec.seatId !== undefined && rec.seatId !== expected.seatId) {
    return { ok: false, error: `receipt seatId mismatch: ${String(rec.seatId)} != ${expected.seatId}` };
  }
  if (!isTrustedSource(rec.source)) {
    return { ok: false, error: "receipt source is untrusted" };
  }
  if (rec.snoozed === true) {
    return { ok: false, error: `thread ${expected.threadId} is snoozed` };
  }
  const normalizedSelection: ModelSelection = {
    instanceId: String(rec.modelSelection?.instanceId ?? ""),
    model: String(rec.modelSelection?.model ?? ""),
    options: normalizeModelSelectionOptions(rec.modelSelection?.options),
  };
  const candidate: VerifiedThreadReceipt = {
    runId: expected.runId,
    round: expected.round,
    gate: expected.gate,
    seatId: expected.seatId,
    threadId: String(rec.threadId ?? ""),
    worktree: String(rec.worktree ?? ""),
    modelSelection: normalizedSelection,
    snoozed: rec.snoozed === true,
    checkedAt: String(rec.checkedAt ?? ""),
    source: String(rec.source ?? ""),
  };
  const verified = verifyThreadEvent(candidate, {
    seatId: expected.seatId,
    threadId: expected.threadId,
    worktree: expected.worktree,
  });
  if (!verified.ok) return { ok: false, error: verified.error };
  const fresh = freshnessDecision(candidate.checkedAt, expected.nowIso, expected.maxFreshMinutes);
  if (!fresh.fresh) return { ok: false, error: `thread receipt is stale: ${fresh.reason}` };
  return { ok: true, normalized: candidate };
}

export function buildBoundReceiptFromAcp(input: {
  runId: string;
  round: number;
  gate: string;
  seatId: string;
  expectedThreadId: string;
  expectedWorktree: string;
  configureResponse: unknown;
  readResponse: unknown;
  nowIso: string;
  maxFreshMinutes: number;
}): { ok: boolean; receipt?: VerifiedThreadReceipt; liveThread?: LiveThreadInfo; error?: string } {
  const cfgRoot = (input.configureResponse as { structuredContent?: unknown })?.structuredContent ?? input.configureResponse;
  const readRoot = (input.readResponse as { structuredContent?: unknown })?.structuredContent ?? input.readResponse;
  if (!cfgRoot || typeof cfgRoot !== "object") {
    return { ok: false, error: "t3_thread_configure response missing structuredContent" };
  }
  if (!readRoot || typeof readRoot !== "object" || !(readRoot as { thread?: unknown }).thread) {
    return { ok: false, error: "t3_thread_read response missing thread" };
  }
  const cfg = cfgRoot as {
    threadId?: unknown;
    modelSelection?: { instanceId?: unknown; model?: unknown; options?: unknown };
  };
  const thread = (readRoot as {
    thread: {
      threadId?: unknown;
      worktreePath?: unknown;
      providerInstanceId?: unknown;
      model?: unknown;
      snoozed?: unknown;
      status?: unknown;
    };
    error?: unknown;
  }).thread;

  const threadId = String(thread.threadId ?? "");
  const worktreePath = String(thread.worktreePath ?? "");
  const liveInstance = String(thread.providerInstanceId ?? "");
  const liveModel = String(thread.model ?? "");
  const cfgThreadId = String(cfg.threadId ?? "");
  const cfgInstance = String(cfg.modelSelection?.instanceId ?? "");
  const cfgModel = String(cfg.modelSelection?.model ?? "");
  const normalizedOptions = normalizeModelSelectionOptions(cfg.modelSelection?.options);

  const liveThread: LiveThreadInfo = {
    threadId,
    worktreePath,
    providerInstanceId: liveInstance,
    model: liveModel,
    snoozed: thread.snoozed === true,
    status: String(thread.status ?? ""),
    error: typeof (readRoot as { error?: unknown }).error === "string" ? String((readRoot as { error?: string }).error) : null,
    modelSelection: {
      instanceId: cfgInstance,
      model: cfgModel,
      options: normalizedOptions,
    },
  };

  if (cfgThreadId !== input.expectedThreadId || threadId !== input.expectedThreadId) {
    return { ok: false, liveThread, error: `threadId mismatch (${cfgThreadId}/${threadId} != ${input.expectedThreadId})` };
  }
  if (cfgInstance !== liveInstance || cfgModel !== liveModel) {
    return { ok: false, liveThread, error: `t3_thread_configure (${cfgInstance}/${cfgModel}) disagrees with t3_thread_read (${liveInstance}/${liveModel})` };
  }

  const candidate: VerifiedThreadReceipt = {
    runId: input.runId,
    round: input.round,
    gate: input.gate,
    seatId: input.seatId,
    threadId,
    worktree: worktreePath,
    modelSelection: {
      instanceId: cfgInstance,
      model: cfgModel,
      options: normalizedOptions,
    },
    snoozed: thread.snoozed === true,
    checkedAt: input.nowIso,
    source: "t3_thread_configure:read+t3_thread_read",
  };
  const checked = validateBoundThreadReceipt(candidate, {
    runId: input.runId,
    round: input.round,
    gate: input.gate,
    seatId: input.seatId,
    threadId: input.expectedThreadId,
    worktree: input.expectedWorktree,
    nowIso: input.nowIso,
    maxFreshMinutes: input.maxFreshMinutes,
  });
  if (!checked.ok || !checked.normalized) {
    return { ok: false, liveThread, error: checked.error ?? "receipt validation failed" };
  }
  return { ok: true, liveThread, receipt: checked.normalized };
}

export type GateClassification =
  | { kind: "verify"; waitName: string; label: string; role: string; index?: number }
  | { kind: "preflight"; waitName: string; label: string; baseLabel: string; isRefresh: boolean }
  | { kind: "worker-evidence"; waitName: string; round: number }
  | { kind: "integration"; waitName: string; round: number }
  | { kind: "recovery"; waitName: string; round: number; index: number; threadId: string }
  | { kind: "repo-verified"; waitName: string }
  | { kind: "hold"; waitName: string; reason: string; needsUser: boolean };

export function sanitizeIdSegment(value: string): string {
  return value.replace(/[^A-Za-z0-9._:/-]+/g, "-").replace(/^-+|-+$/g, "");
}

export function canonicalSignalId(runId: string, waitName: string, digest: string): string {
  const safeRun = sanitizeIdSegment(runId).slice(0, 48);
  const safeWait = sanitizeIdSegment(waitName).slice(0, 80);
  const safeDigest = sanitizeIdSegment(digest).slice(0, 16);
  return `${safeRun}/${safeWait}/${safeDigest}`;
}

export function signalRecordKey(waitName: string, signalId: string): string {
  return `${waitName}::${signalId}`;
}

export function hasSentSignal(checkpoint: CoordinatorCheckpoint, waitName: string, signalId: string): boolean {
  return Object.prototype.hasOwnProperty.call(checkpoint.sentSignals, signalRecordKey(waitName, signalId));
}

export function hasSentForWait(checkpoint: CoordinatorCheckpoint, waitName: string): SentSignalRecord | undefined {
  for (const record of Object.values(checkpoint.sentSignals)) {
    if (record.waitName === waitName) return record;
  }
  return undefined;
}

export function recordSentSignal(
  checkpoint: CoordinatorCheckpoint,
  record: SentSignalRecord,
): CoordinatorCheckpoint {
  return {
    ...checkpoint,
    sentSignals: {
      ...checkpoint.sentSignals,
      [signalRecordKey(record.waitName, record.signalId)]: record,
    },
    updatedAt: record.sentAt,
  };
}

export function createInitialCheckpoint(input: {
  runId: string;
  workflow: string;
  controllerId: string;
  nowIso: string;
}): CoordinatorCheckpoint {
  return {
    version: 1,
    runId: input.runId,
    workflow: input.workflow,
    controllerId: input.controllerId,
    status: "active",
    sentSignals: {},
    actionRequests: [],
    updatedAt: input.nowIso,
  };
}

export function findActiveWaitingSteps(runShow: T3RunShowSnapshot): T3RunStepSummary[] {
  return runShow.steps.filter(
    (step) => step.kind === "wait" && (step.status === "waiting" || step.status === "running"),
  );
}

export function isWaitCompleted(runShow: T3RunShowSnapshot, waitName: string): boolean {
  return runShow.steps.some((step) => step.kind === "wait" && step.name === waitName && step.status === "completed");
}

export function classifyWaitGate(waitName: string, state?: CoordinatorStateSnapshot): GateClassification {
  if (waitName.startsWith("verify/")) {
    const label = waitName.slice("verify/".length);
    const parts = label.split("/");
    const role = parts[0];
    const index = role === "worker" && parts.length >= 3 && /^\d+$/.test(parts[2]) ? Number(parts[2]) : undefined;
    return { kind: "verify", waitName, label, role, index };
  }
  if (waitName.startsWith("preflight/")) {
    if (waitName.endsWith("/park")) {
      return {
        kind: "hold",
        waitName,
        reason: state?.holdReason ?? `Quota preflight parked at ${waitName}; awaiting verified quota reset`,
        needsUser: true,
      };
    }
    const label = waitName.slice("preflight/".length);
    const refreshMatch = /^(.*)\/refresh\/\d+$/.exec(label);
    return {
      kind: "preflight",
      waitName,
      label,
      baseLabel: refreshMatch ? refreshMatch[1] : label,
      isRefresh: refreshMatch !== null,
    };
  }
  const workerEvMatch = /^worker-evidence\/(\d+)(?:\/retry\/\d+)?$/.exec(waitName);
  if (workerEvMatch) {
    return { kind: "worker-evidence", waitName, round: Number(workerEvMatch[1]) };
  }
  const integrationMatch = /^integration\/(\d+)(?:\/retry\/\d+)?$/.exec(waitName);
  if (integrationMatch) {
    return { kind: "integration", waitName, round: Number(integrationMatch[1]) };
  }
  const recoveryMatch = /^recovery\/(\d+)\/(\d+)\/(.+)$/.exec(waitName);
  if (recoveryMatch) {
    return {
      kind: "recovery",
      waitName,
      round: Number(recoveryMatch[1]),
      index: Number(recoveryMatch[2]),
      threadId: recoveryMatch[3],
    };
  }
  if (waitName === "repo-verified") {
    return { kind: "repo-verified", waitName };
  }
  if (waitName === "closure-authorization") {
    return {
      kind: "hold",
      waitName,
      reason: "Explicit user closure-authorization required before closing issue or pushing",
      needsUser: true,
    };
  }
  if (waitName === "push-receipt") {
    return {
      kind: "hold",
      waitName,
      reason: "Explicit push authorization and non-force git push receipt required",
      needsUser: true,
    };
  }
  if (waitName.startsWith("round-checkpoint/")) {
    return {
      kind: "hold",
      waitName,
      reason: `Long-loop checkpoint ${waitName} requires explicit proceed signal`,
      needsUser: true,
    };
  }
  if (waitName.startsWith("failure-evidence/")) {
    return {
      kind: "hold",
      waitName,
      reason: `Worker generic failure at ${waitName} requires raw source investigation`,
      needsUser: true,
    };
  }
  if (waitName.startsWith("hold/")) {
    return {
      kind: "hold",
      waitName,
      reason: state?.holdReason ?? `Workflow paused at ${waitName}`,
      needsUser: true,
    };
  }
  if (
    waitName === "external-closure-receipt"
    || waitName === "closure-readback"
    || waitName.startsWith("issue-comment-receipt/")
    || waitName.startsWith("unsnooze/")
  ) {
    return {
      kind: "hold",
      waitName,
      reason: `External connector/organize receipt required at ${waitName}`,
      needsUser: true,
    };
  }
  return {
    kind: "hold",
    waitName,
    reason: `Unhandled wait gate ${waitName}; pausing fail-closed`,
    needsUser: true,
  };
}

export function resolveExpectedTargetForGate(
  gate: GateClassification,
  state: CoordinatorStateSnapshot,
): { seat: string; threadId: string; worktree: string; round: number } | { error: string } {
  if (gate.kind !== "verify" && gate.kind !== "preflight") {
    return { error: `gate ${gate.kind} does not map to a single seat` };
  }
  const label = gate.kind === "verify" ? gate.label : gate.baseLabel;
  const parts = label.split("/");
  const role = parts[0];
  const round = parts.length >= 2 && /^\d+$/.test(parts[1]) ? Number(parts[1]) : state.round;
  if (role === "leader" || role === "leader-decision") {
    return { ...state.leader, round };
  }
  if (role === "advisor-initial" || role === "advisor-review") {
    return { ...state.advisor, round };
  }
  if (role === "reviewer") {
    return { ...state.reviewer, round };
  }
  if (role === "worker" && parts.length >= 3 && /^\d+$/.test(parts[2])) {
    const index = Number(parts[2]);
    const planned = state.currentPlan?.workers[index];
    if (planned === undefined) return { error: `worker index ${index} missing from currentPlan` };
    const rosterMatch = state.activeRoster.find((w) => w.threadId === planned.threadId);
    if (rosterMatch !== undefined) {
      return { seat: rosterMatch.seat, threadId: rosterMatch.threadId, worktree: rosterMatch.worktree, round };
    }
    return { seat: planned.seat, threadId: planned.threadId, worktree: planned.worktree, round };
  }
  return { error: `unknown role in gate label: ${label}` };
}

export function evaluateVerifyGate(input: {
  runId: string;
  round: number;
  gate: string;
  issueKey: string;
  expectedSeat: string;
  expectedThreadId: string;
  expectedWorktree: string;
  liveThread?: LiveThreadInfo;
  configureReceipt?: VerifiedThreadReceipt;
  nowIso: string;
  maxFreshMinutes: number;
}):
  | { action: "signal"; payload: Record<string, unknown> }
  | { action: "hold"; reason: string; actionRequest?: ActionRequest } {
  if (!isSeatId(input.expectedSeat)) {
    return { action: "hold", reason: `invalid expected seat: ${input.expectedSeat}` };
  }
  const seat = SEATS[input.expectedSeat];
  if (!input.liveThread) {
    return { action: "hold", reason: `live thread state missing for ${input.expectedThreadId}` };
  }
  if (input.liveThread.threadId !== input.expectedThreadId) {
    return { action: "hold", reason: `live threadId mismatch: ${input.liveThread.threadId} != ${input.expectedThreadId}` };
  }
  if (input.liveThread.worktreePath !== input.expectedWorktree) {
    return { action: "hold", reason: `live worktree drift for ${input.expectedThreadId}: ${input.liveThread.worktreePath} != ${input.expectedWorktree}` };
  }
  if (input.liveThread.snoozed === true) {
    const built = buildActionRequest({
      kind: "unsnooze",
      requestKey: sanitizeIdSegment(`unsnooze/${input.runId}/${input.gate}/${input.expectedThreadId}`),
      issueKey: input.issueKey,
      threadId: input.expectedThreadId,
      payload: { action: "unsnooze" },
      createdAt: input.nowIso,
    });
    return {
      action: "hold",
      reason: `thread ${input.expectedThreadId} is snoozed; authorized t3_thread_organize unsnooze required`,
      actionRequest: built.request,
    };
  }
  if (input.liveThread.providerInstanceId !== seat.instanceId || input.liveThread.model !== seat.model) {
    const expectedSel = modelSelectionFor(seat.seatId);
    const built = buildActionRequest({
      kind: "thread-configure",
      requestKey: sanitizeIdSegment(`cfg/${input.runId}/${input.gate}/${input.expectedThreadId}`),
      issueKey: input.issueKey,
      threadId: input.expectedThreadId,
      payload: {
        instanceId: expectedSel.instanceId,
        model: expectedSel.model,
        optionId: expectedSel.options[0]?.id ?? "",
        optionValue: expectedSel.options[0]?.value ?? "",
      },
      createdAt: input.nowIso,
    });
    return {
      action: "hold",
      reason: `live thread ${input.expectedThreadId} model mismatch (${input.liveThread.providerInstanceId}/${input.liveThread.model} != ${seat.instanceId}/${seat.model})`,
      actionRequest: built.request,
    };
  }

  let selectionToVerify: ModelSelection | undefined;
  let checkedAt = input.nowIso;
  let source = "t3_thread_show:read";

  const normalizedLiveOptions = input.liveThread.modelSelection?.options !== undefined
    ? normalizeModelSelectionOptions(input.liveThread.modelSelection.options)
    : [];
  if (input.liveThread.modelSelection && normalizedLiveOptions.length > 0) {
    selectionToVerify = {
      instanceId: input.liveThread.modelSelection.instanceId,
      model: input.liveThread.modelSelection.model,
      options: normalizedLiveOptions,
    };
    source = "t3_thread_show:read";
  } else if (input.configureReceipt) {
    const rec = input.configureReceipt;
    if (rec.modelSelection.instanceId !== input.liveThread.providerInstanceId || rec.modelSelection.model !== input.liveThread.model) {
      return { action: "hold", reason: `configure receipt disagrees with live thread ${input.expectedThreadId}` };
    }
    const validated = validateBoundThreadReceipt(rec, {
      runId: input.runId,
      round: input.round,
      gate: input.gate,
      seatId: seat.seatId,
      threadId: input.expectedThreadId,
      worktree: input.expectedWorktree,
      nowIso: input.nowIso,
      maxFreshMinutes: input.maxFreshMinutes,
    });
    if (!validated.ok || !validated.normalized) {
      const expectedSel = modelSelectionFor(seat.seatId);
      const built = buildActionRequest({
        kind: "thread-configure",
        requestKey: sanitizeIdSegment(`cfg/${input.runId}/${input.gate}/${input.expectedThreadId}`),
        issueKey: input.issueKey,
        threadId: input.expectedThreadId,
        payload: {
          instanceId: expectedSel.instanceId,
          model: expectedSel.model,
          optionId: expectedSel.options[0]?.id ?? "",
          optionValue: expectedSel.options[0]?.value ?? "",
        },
        createdAt: input.nowIso,
      });
      return {
        action: "hold",
        reason: `thread configure receipt rejected for ${input.expectedThreadId}: ${validated.error}`,
        actionRequest: built.request,
      };
    }
    selectionToVerify = validated.normalized.modelSelection;
    checkedAt = validated.normalized.checkedAt;
    source = validated.normalized.source;
  } else {
    const expectedSel = modelSelectionFor(seat.seatId);
    const built = buildActionRequest({
      kind: "thread-configure",
      requestKey: sanitizeIdSegment(`cfg/${input.runId}/${input.gate}/${input.expectedThreadId}`),
      issueKey: input.issueKey,
      threadId: input.expectedThreadId,
      payload: {
        instanceId: expectedSel.instanceId,
        model: expectedSel.model,
        optionId: expectedSel.options[0]?.id ?? "",
        optionValue: expectedSel.options[0]?.value ?? "",
      },
      createdAt: input.nowIso,
    });
    return {
      action: "hold",
      reason: `no verified t3_thread_configure readback for ${input.expectedThreadId} (options cannot be verified from t3 thread show alone)`,
      actionRequest: built.request,
    };
  }

  const candidateEvent = {
    runId: input.runId,
    round: input.round,
    gate: input.gate,
    threadId: input.expectedThreadId,
    worktree: input.expectedWorktree,
    modelSelection: selectionToVerify,
    checkedAt,
    source,
  };
  const checked = verifyThreadEvent(candidateEvent, {
    seatId: seat.seatId,
    threadId: input.expectedThreadId,
    worktree: input.expectedWorktree,
  });
  if (!checked.ok || !verifySeatSelection(selectionToVerify).ok) {
    const expectedSel = modelSelectionFor(seat.seatId);
    const built = buildActionRequest({
      kind: "thread-configure",
      requestKey: sanitizeIdSegment(`cfg/${input.runId}/${input.gate}/${input.expectedThreadId}`),
      issueKey: input.issueKey,
      threadId: input.expectedThreadId,
      payload: {
        instanceId: expectedSel.instanceId,
        model: expectedSel.model,
        optionId: expectedSel.options[0]?.id ?? "",
        optionValue: expectedSel.options[0]?.value ?? "",
      },
      createdAt: input.nowIso,
    });
    return {
      action: "hold",
      reason: `seat verification failed for ${input.expectedThreadId}: ${checked.error ?? verifySeatSelection(selectionToVerify).error}`,
      actionRequest: built.request,
    };
  }
  return { action: "signal", payload: candidateEvent };
}

export function evaluatePreflightGate(input: {
  runId: string;
  round: number;
  gate: string;
  expectedSeat: string;
  expectedThreadId: string;
  expectedWorktree: string;
  liveThread?: LiveThreadInfo;
  evidencePool: readonly QuotaEvidence[];
  nowIso: string;
  maxFreshMinutes: number;
}):
  | { action: "signal"; payload: Record<string, unknown>; blocked: boolean }
  | { action: "hold"; reason: string } {
  if (!isSeatId(input.expectedSeat)) {
    return { action: "hold", reason: `invalid expected seat: ${input.expectedSeat}` };
  }
  const seat = SEATS[input.expectedSeat];
  if (input.liveThread && typeof input.liveThread.error === "string" && looksLikeQuota(input.liveThread.error)) {
    const blockedEv: Record<string, unknown> = {
      runId: input.runId,
      round: input.round,
      gate: input.gate,
      seatId: seat.seatId,
      family: seat.family,
      instanceId: seat.instanceId,
      threadId: input.expectedThreadId,
      worktree: input.expectedWorktree,
      observedAt: input.nowIso,
      rawError: input.liveThread.error,
      reset: { kind: "unknown", raw: input.liveThread.error, timezoneAbsent: true },
      status: "blocked",
      source: "t3_thread_show:live_error",
    };
    return { action: "signal", payload: blockedEv, blocked: true };
  }

  const poolFiltered = input.evidencePool.filter((ev) =>
    ev.seatId === seat.seatId && (ev.instanceId === undefined || ev.instanceId === seat.instanceId),
  );
  const latest = latestEvidenceFor(seat.seatId, poolFiltered);
  if (!latest.ok || latest.evidence === undefined) {
    return { action: "hold", reason: latest.error ?? `no verified quota evidence for ${seat.seatId}` };
  }
  const ev = latest.evidence;
  const checked = validateQuotaEvidence(ev, seat.seatId);
  if (!checked.ok) {
    return { action: "hold", reason: `quota evidence invalid for ${seat.seatId}: ${checked.error}` };
  }
  if (ev.threadId !== input.expectedThreadId) {
    return { action: "hold", reason: `quota evidence thread mismatch for ${seat.seatId}: ${ev.threadId} != ${input.expectedThreadId}` };
  }
  if (ev.worktree !== undefined && ev.worktree !== "" && ev.worktree !== input.expectedWorktree) {
    return { action: "hold", reason: `quota evidence worktree mismatch for ${seat.seatId}` };
  }
  const fresh = freshnessDecision(ev.observedAt, input.nowIso, input.maxFreshMinutes);
  if (!fresh.fresh) {
    return { action: "hold", reason: `quota evidence for ${seat.seatId} is stale (${fresh.reason}); refusing to forge fresh timestamp` };
  }
  const boundPayload: Record<string, unknown> = {
    ...ev,
    instanceId: ev.instanceId ?? seat.instanceId,
    runId: input.runId,
    round: input.round,
    gate: input.gate,
  };
  return { action: "signal", payload: boundPayload, blocked: ev.status !== "available" };
}

export function evaluateRecoveryGate(input: {
  runId: string;
  round: number;
  gate: string;
  issueKey: string;
  failedSeat: string;
  threadId: string;
  worktree: string;
  paidRunEnabled: boolean;
  paidRemaining: number;
  evidencePool: readonly QuotaEvidence[];
  liveThread?: LiveThreadInfo;
  configureReceipt?: VerifiedThreadReceipt;
  nowIso: string;
  maxFreshMinutes: number;
}):
  | { action: "signal"; payload: Record<string, unknown>; targetSeat: SeatId }
  | { action: "hold"; reason: string; actionRequest?: ActionRequest } {
  const availableSeats: SeatId[] = [];
  for (const id of ["lunaMax", "lunaApiMax", "hydrogenHigh", "deepseekFlashHigh"] as const) {
    if (id === input.failedSeat) continue;
    if (isApiSeat(id) && (!input.paidRunEnabled || input.paidRemaining < 1)) continue;
    const latest = latestEvidenceFor(id, input.evidencePool.filter((ev) => ev.instanceId === undefined || ev.instanceId === SEATS[id].instanceId));
    if (!latest.ok || !latest.evidence || latest.evidence.status !== "available") continue;
    if (!freshnessDecision(latest.evidence.observedAt, input.nowIso, input.maxFreshMinutes).fresh) continue;
    availableSeats.push(id);
  }
  const migration = workerMigration(input.failedSeat, availableSeats, { paidRunEnabled: input.paidRunEnabled });
  if (migration.action !== "switch" || migration.seatId === undefined) {
    return { action: "hold", reason: migration.reason ?? "no allowed recovery worker seat has fresh available evidence" };
  }
  const targetSeat = migration.seatId;
  const verify = evaluateVerifyGate({
    runId: input.runId,
    round: input.round,
    gate: input.gate,
    issueKey: input.issueKey,
    expectedSeat: targetSeat,
    expectedThreadId: input.threadId,
    expectedWorktree: input.worktree,
    liveThread: input.liveThread,
    configureReceipt: input.configureReceipt,
    nowIso: input.nowIso,
    maxFreshMinutes: input.maxFreshMinutes,
  });
  if (verify.action !== "signal") {
    return verify;
  }
  const latestAvail = latestEvidenceFor(targetSeat, input.evidencePool);
  if (!latestAvail.ok || !latestAvail.evidence) {
    return { action: "hold", reason: `recovery evidence vanished for ${targetSeat}` };
  }
  return {
    action: "signal",
    targetSeat,
    payload: {
      preflight: {
        ...latestAvail.evidence,
        runId: input.runId,
        round: input.round,
        gate: input.gate,
        threadId: input.threadId,
        worktree: input.worktree,
      },
      verification: verify.payload,
      snoozed: input.liveThread?.snoozed === true,
    },
  };
}

export interface GitWorkerObservation {
  seat: string;
  threadId: string;
  worktree: string;
  baseSha: string;
  headSha: string;
  clean: boolean;
  ancestryOk: boolean;
  uncommitted: number;
  changedFiles: string[];
  tests: VerifiedWorkerTest[];
  source: string;
  observedAt: string;
  error?: string;
}

export function buildWorkerEvidenceSignal(input: {
  runId: string;
  round: number;
  baseSha: string;
  expectedWorkers: readonly RosterEntry[];
  observations: readonly GitWorkerObservation[];
  nowIso: string;
  source: string;
}): { ok: boolean; payload: VerifiedWorkerEvidenceEvent; holdReason?: string } {
  for (const obs of input.observations) {
    if (obs.error) {
      return {
        ok: false,
        holdReason: obs.error,
        payload: {
          runId: input.runId,
          round: input.round,
          status: "hold",
          holdReason: obs.error,
          workers: [],
          observedAt: input.nowIso,
          source: input.source,
        },
      };
    }
  }
  const event: VerifiedWorkerEvidenceEvent = {
    runId: input.runId,
    round: input.round,
    status: "ok",
    workers: input.observations.map((obs) => ({
      seat: obs.seat,
      threadId: obs.threadId,
      worktree: obs.worktree,
      baseSha: obs.baseSha,
      commitSha: obs.headSha,
      clean: obs.clean,
      ancestryOk: obs.ancestryOk,
      uncommitted: obs.uncommitted,
      tests: obs.tests,
      changedFiles: obs.changedFiles,
      source: obs.source,
      observedAt: obs.observedAt,
    })),
    observedAt: input.nowIso,
    source: input.source,
  };
  const checked = validateVerifiedWorkerEvidence(event, {
    runId: input.runId,
    round: input.round,
    baseSha: input.baseSha,
    workers: input.expectedWorkers,
  });
  if (!checked.ok) {
    const reason = checked.holdReason ?? checked.error ?? "worker evidence validation failed";
    return {
      ok: false,
      holdReason: reason,
      payload: {
        runId: input.runId,
        round: input.round,
        status: "hold",
        holdReason: reason,
        workers: event.workers,
        observedAt: input.nowIso,
        source: input.source,
      },
    };
  }
  return { ok: true, payload: event };
}

export function buildIntegrationSignal(input: {
  runId: string;
  round: number;
  branch: string;
  baseSha: string;
  worktree: string;
  expectedWorkerCommits: readonly { threadId: string; commitSha: string }[];
  headSha: string;
  clean: boolean;
  ancestryOk: boolean;
  uncommitted: number;
  tests: VerifiedWorkerTest[];
  nowIso: string;
  source: string;
  error?: string;
}): { ok: boolean; payload: VerifiedIntegrationEvent; holdReason?: string } {
  if (input.error) {
    return {
      ok: false,
      holdReason: input.error,
      payload: {
        runId: input.runId,
        round: input.round,
        status: "hold",
        holdReason: input.error,
        branch: input.branch,
        baseSha: input.baseSha,
        commitSha: input.headSha,
        worktree: input.worktree,
        workerCommits: input.expectedWorkerCommits.map((item) => ({ ...item })),
        tests: input.tests,
        clean: input.clean,
        ancestryOk: input.ancestryOk,
        uncommitted: input.uncommitted,
        observedAt: input.nowIso,
        source: input.source,
      },
    };
  }
  const event: VerifiedIntegrationEvent = {
    runId: input.runId,
    round: input.round,
    status: "ok",
    branch: input.branch,
    baseSha: input.baseSha,
    commitSha: input.headSha,
    worktree: input.worktree,
    workerCommits: input.expectedWorkerCommits.map((item) => ({ ...item })),
    tests: input.tests,
    clean: input.clean,
    ancestryOk: input.ancestryOk,
    uncommitted: input.uncommitted,
    observedAt: input.nowIso,
    source: input.source,
  };
  const checked = validateIntegrationEvidence(event, {
    runId: input.runId,
    round: input.round,
    branch: input.branch,
    baseSha: input.baseSha,
    workerCommits: input.expectedWorkerCommits,
  });
  if (!checked.ok) {
    const reason = checked.holdReason ?? checked.error ?? "integration validation failed";
    return {
      ok: false,
      holdReason: reason,
      payload: { ...event, status: "hold", holdReason: reason },
    };
  }
  return { ok: true, payload: event };
}

export function buildRepoVerifiedSignal(input: {
  branch: string;
  expectedCommitSha: string;
  headSha: string;
  clean: boolean;
  ancestryOk: boolean;
  uncommitted: number;
}): { ok: boolean; payload?: { branch: string; headSha: string; clean: boolean; ancestryOk: boolean; uncommitted: number }; reason?: string } {
  const candidate = {
    branch: input.branch,
    headSha: input.headSha,
    clean: input.clean,
    ancestryOk: input.ancestryOk,
    uncommitted: input.uncommitted,
  };
  const checked = validateRepoState(candidate, { branch: input.branch, commitSha: input.expectedCommitSha });
  if (!checked.ok) return { ok: false, reason: checked.error };
  return { ok: true, payload: candidate };
}
