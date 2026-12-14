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
  buildPreAuthorizedSbatchPlan,
  canSubmitSlurmIntent,
  slurmPollAllowed,
  verifySlurmTerminalWithArtifacts,
  type PreAuthorizedSbatchPlan,
  type SlurmClusterInfo,
  type SlurmResourceContract,
  type SlurmSubmissionRecord,
  type SlurmSubmissionRequest,
} from "./slurm-bridge.ts";
import {
  latestEvidenceFor,
  looksLikeQuota,
  classifyFailureError,
  validateRawAgentFailureEvidence,
  validateQuotaEvidence,
  type RawAgentFailureEvidence,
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
import { freshnessDecision, workflowNamespace } from "./team-runtime.ts";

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
  attempt?: number;
  wrapperReason?: string;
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
  contractDigest?: string;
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
  contractDigest?: string;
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
  // False/absent means the receipt is durable locally but has not yet been
  // confirmed in T3's workflow store. A restart must publish the same receipt.
  publishedToStore?: boolean;
  observedAt: string;
}

export interface ReceiptBridgeCheckpoint {
  version: 1;
  runId: string;
  entries: Record<string, BoundReceiptLedgerEntry>;
  updatedAt: string;
}

export interface LeaseState {
  leaseOwner: string;
  leaseEpoch: number;
  acquiredAt: string;
  heartbeatAt: string;
  leaseExpiresAt: string;
}

export interface OutboxIntent {
  waitName: string;
  signalId: string;
  payload: unknown;
  payloadDigest: string;
  round: number;
  kind: string;
  emittedAt: string;
  status: "pending" | "sent" | "acked";
  sentAt?: string;
  ackedAt?: string;
  ackLatencyMs?: number;
}

export interface CoordinatorOutbox {
  version: 1;
  runId: string;
  intents: Record<string, OutboxIntent>;
  updatedAt: string;
}

export function createInitialOutbox(runId: string, nowIso: string): CoordinatorOutbox {
  if (!runId.trim() || !Number.isFinite(Date.parse(nowIso))) throw new Error("outbox runId and updatedAt are required");
  return { version: 1, runId, intents: {}, updatedAt: nowIso };
}

export interface EventLogEntry {
  event: string;
  runId: string;
  waitName?: string;
  signalId?: string;
  emittedAt: string;
  ackedAt?: string;
  ackLatencyMs?: number;
  leaseEpoch: number;
  contractDigest?: string;
  detail?: Record<string, unknown>;
}

export interface OrderedCoordinatorEvent {
  eventId: string;
  runId: string;
  round: number;
  sequence: number;
  gate: string;
  kind: string;
  observedAt: string;
  payload: unknown;
}

export interface OrderedCoordinatorEventState {
  runId: string;
  round: number;
  lastSequence: number;
  seenEventIds: string[];
  values: Record<string, unknown>;
}

export function createOutboxIntent(
  outbox: CoordinatorOutbox,
  input: Omit<OutboxIntent, "status" | "sentAt" | "ackedAt" | "ackLatencyMs">,
): CoordinatorOutbox {
  if (input.waitName.trim() === "" || input.signalId.trim() === "" || input.kind.trim() === "") {
    throw new Error("outbox intent requires waitName, signalId and kind");
  }
  if (!Number.isInteger(input.round) || input.round < 0) throw new Error("outbox round must be a non-negative integer");
  if (!Number.isFinite(Date.parse(input.emittedAt))) throw new Error("outbox emittedAt is invalid");
  const existing = outbox.intents[input.signalId];
  if (existing) {
    const same = existing.waitName === input.waitName
      && existing.payloadDigest === input.payloadDigest
      && JSON.stringify(existing.payload) === JSON.stringify(input.payload);
    if (!same) throw new Error(`outbox signalId conflict: ${input.signalId}`);
    return outbox;
  }
  if (Object.values(outbox.intents).some((intent) => intent.waitName === input.waitName && intent.status !== "acked")) {
    throw new Error(`outbox already has an unacknowledged intent for ${input.waitName}`);
  }
  return {
    ...outbox,
    intents: { ...outbox.intents, [input.signalId]: { ...input, status: "pending" } },
    updatedAt: input.emittedAt,
  };
}

export function markIntentSent(outbox: CoordinatorOutbox, signalId: string, sentAt: string): CoordinatorOutbox {
  const intent = outbox.intents[signalId];
  if (!intent) throw new Error(`unknown outbox signalId: ${signalId}`);
  if (intent.status === "acked") return outbox;
  if (!Number.isFinite(Date.parse(sentAt))) throw new Error("outbox sentAt is invalid");
  return {
    ...outbox,
    intents: { ...outbox.intents, [signalId]: { ...intent, status: "sent", sentAt } },
    updatedAt: sentAt,
  };
}

export function markIntentAcked(
  outbox: CoordinatorOutbox,
  signalId: string,
  ackedAt: string,
  confirmation: { consumed: boolean; waitName?: string; runId?: string },
): CoordinatorOutbox {
  const intent = outbox.intents[signalId];
  if (!intent) throw new Error(`unknown outbox signalId: ${signalId}`);
  if (intent.status === "acked") return outbox;
  if (confirmation.consumed !== true) throw new Error("T3 wait-step consumption must be confirmed before ACK");
  if (confirmation.waitName !== undefined && confirmation.waitName !== intent.waitName) throw new Error("ACK waitName does not match outbox intent");
  if (confirmation.runId !== undefined && confirmation.runId !== outbox.runId) throw new Error("ACK runId does not match outbox");
  const acknowledged = Date.parse(ackedAt);
  const emitted = Date.parse(intent.emittedAt);
  if (!Number.isFinite(acknowledged) || !Number.isFinite(emitted) || acknowledged < emitted) throw new Error("outbox ackedAt is invalid or precedes emittedAt");
  return {
    ...outbox,
    intents: { ...outbox.intents, [signalId]: { ...intent, status: "acked", ackedAt, ackLatencyMs: acknowledged - emitted } },
    updatedAt: ackedAt,
  };
}

export function replayPendingIntents(outbox: CoordinatorOutbox): OutboxIntent[] {
  return Object.values(outbox.intents)
    .filter((intent) => intent.status !== "acked")
    .sort((a, b) => Date.parse(a.emittedAt) - Date.parse(b.emittedAt));
}

export function buildEventLogEntry(input: EventLogEntry): EventLogEntry {
  if (!input.event.trim() || !input.runId.trim()) throw new Error("event log entry requires event and runId");
  if (!Number.isInteger(input.leaseEpoch) || input.leaseEpoch < 0) throw new Error("event log leaseEpoch must be a non-negative integer");
  if (!Number.isFinite(Date.parse(input.emittedAt))) throw new Error("event log emittedAt is invalid");
  if (input.ackedAt !== undefined && !Number.isFinite(Date.parse(input.ackedAt))) throw new Error("event log ackedAt is invalid");
  if (input.ackLatencyMs !== undefined && (!Number.isFinite(input.ackLatencyMs) || input.ackLatencyMs < 0)) throw new Error("event log ackLatencyMs must be non-negative");
  return { ...input };
}

export function computeLatencyStats(latenciesMs: readonly number[]): { count: number; p50Ms: number; p95Ms: number; maxMs: number } {
  const values = latenciesMs.filter((value) => Number.isFinite(value) && value >= 0).sort((a, b) => a - b);
  if (values.length === 0) return { count: 0, p50Ms: 0, p95Ms: 0, maxMs: 0 };
  const percentile = (p: number) => values[Math.max(0, Math.ceil(p * values.length) - 1)];
  return { count: values.length, p50Ms: percentile(0.5), p95Ms: percentile(0.95), maxMs: values[values.length - 1] };
}

export function acquireFencedLease(
  current: LeaseState | undefined,
  input: { leaseOwner: string; nowIso: string; ttlMs: number },
): { ok: true; state: LeaseState } | { ok: false; state?: LeaseState; error: string } {
  const now = Date.parse(input.nowIso);
  if (!input.leaseOwner.trim() || !Number.isFinite(now) || !Number.isFinite(input.ttlMs) || input.ttlMs <= 0) {
    return { ok: false, ...(current ? { state: current } : {}), error: "lease owner, timestamp and positive ttlMs are required" };
  }
  if (current) {
    const expires = Date.parse(current.leaseExpiresAt);
    if (!Number.isFinite(expires)) return { ok: false, state: current, error: "existing lease expiry is invalid; fail closed" };
    if (expires > now && current.leaseOwner !== input.leaseOwner) {
      return { ok: false, state: current, error: `lease held by ${current.leaseOwner} until ${current.leaseExpiresAt}` };
    }
    if (expires > now && current.leaseOwner === input.leaseOwner) {
      return renewFencedLease(current, { leaseOwner: input.leaseOwner, leaseEpoch: current.leaseEpoch, nowIso: input.nowIso, ttlMs: input.ttlMs });
    }
  }
  const epoch = current ? current.leaseEpoch + 1 : 1;
  const state: LeaseState = {
    leaseOwner: input.leaseOwner,
    leaseEpoch: epoch,
    acquiredAt: input.nowIso,
    heartbeatAt: input.nowIso,
    leaseExpiresAt: new Date(now + input.ttlMs).toISOString(),
  };
  return { ok: true, state };
}

export function renewFencedLease(
  current: LeaseState,
  input: { leaseOwner: string; leaseEpoch: number; nowIso: string; ttlMs: number },
): { ok: true; state: LeaseState } | { ok: false; state: LeaseState; error: string } {
  const now = Date.parse(input.nowIso);
  const expires = Date.parse(current.leaseExpiresAt);
  if (current.leaseOwner !== input.leaseOwner || current.leaseEpoch !== input.leaseEpoch) return { ok: false, state: current, error: "lease fencing token mismatch" };
  if (!Number.isFinite(now) || !Number.isFinite(expires) || now >= expires || !Number.isFinite(input.ttlMs) || input.ttlMs <= 0) {
    return { ok: false, state: current, error: "lease is expired or renewal timestamp/ttl is invalid" };
  }
  return { ok: true, state: { ...current, heartbeatAt: input.nowIso, leaseExpiresAt: new Date(now + input.ttlMs).toISOString() } };
}

export function isLeaseValid(
  state: LeaseState | undefined,
  expected: { leaseOwner: string; leaseEpoch: number; nowIso: string },
): boolean {
  if (!state || state.leaseOwner !== expected.leaseOwner || state.leaseEpoch !== expected.leaseEpoch) return false;
  const now = Date.parse(expected.nowIso);
  const expires = Date.parse(state.leaseExpiresAt);
  return Number.isFinite(now) && Number.isFinite(expires) && now < expires;
}

export function applyOrderedCoordinatorEvent(
  state: OrderedCoordinatorEventState,
  event: OrderedCoordinatorEvent,
): { ok: true; state: OrderedCoordinatorEventState } | { ok: false; state: OrderedCoordinatorEventState; error: string } {
  if (event.runId !== state.runId) return { ok: false, state, error: "event runId mismatch" };
  if (!Number.isInteger(event.round) || event.round !== state.round) return { ok: false, state, error: "stale or future event round" };
  if (!event.eventId.trim() || !event.gate.trim() || !Number.isInteger(event.sequence) || event.sequence < 0) return { ok: false, state, error: "event identity or sequence is invalid" };
  if (state.seenEventIds.includes(event.eventId)) return { ok: false, state, error: "duplicate eventId" };
  if (event.sequence !== state.lastSequence + 1) return { ok: false, state, error: "out-of-order event sequence" };
  if (!Number.isFinite(Date.parse(event.observedAt))) return { ok: false, state, error: "event observedAt is invalid" };
  return {
    ok: true,
    state: {
      ...state,
      lastSequence: event.sequence,
      seenEventIds: [...state.seenEventIds, event.eventId],
      values: { ...state.values, [event.gate]: event.payload },
    },
  };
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
  const prefix = `${workflowNamespace(workflowName)}/${runId}`;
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

/** Strict V2.5 receipt validator. V2.4.2 keeps the compatibility validator above. */
export function validateBoundThreadReceiptV25(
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
  if (!receipt || typeof receipt !== "object" || Array.isArray(receipt)) return { ok: false, error: "thread receipt is missing" };
  const rec = receipt as Partial<VerifiedThreadReceipt>;
  if (typeof rec.runId !== "string" || rec.runId.trim() === "") return { ok: false, error: "receipt runId is required" };
  if (!Number.isInteger(rec.round) || (rec.round as number) < 0) return { ok: false, error: "receipt round is required and must be non-negative" };
  if (typeof rec.gate !== "string" || rec.gate.trim() === "") return { ok: false, error: "receipt gate is required" };
  if (typeof rec.seatId !== "string" || rec.seatId.trim() === "") return { ok: false, error: "receipt seatId is required" };
  if (rec.runId !== expected.runId || rec.round !== expected.round || rec.gate !== expected.gate || rec.seatId !== expected.seatId) {
    return { ok: false, error: "receipt runId/round/gate/seatId binding mismatch" };
  }
  if (!isSeatId(expected.seatId)) return { ok: false, error: `invalid expected seat: ${expected.seatId}` };
  if (rec.snoozed === true) return { ok: false, error: `thread ${expected.threadId} is snoozed` };
  if (!isTrustedSource(rec.source)) return { ok: false, error: "receipt source is untrusted" };
  if (!rec.modelSelection || typeof rec.modelSelection !== "object" || !Array.isArray(rec.modelSelection.options)) {
    return { ok: false, error: "receipt modelSelection.options is required; refusing default options" };
  }
  const normalizedOptions = normalizeModelSelectionOptions(rec.modelSelection.options);
  if (normalizedOptions.length !== rec.modelSelection.options.length) return { ok: false, error: "receipt modelSelection.options is malformed" };
  const candidate: VerifiedThreadReceipt = {
    runId: rec.runId,
    round: rec.round,
    gate: rec.gate,
    seatId: rec.seatId,
    threadId: String(rec.threadId ?? ""),
    worktree: String(rec.worktree ?? ""),
    modelSelection: {
      instanceId: String(rec.modelSelection.instanceId ?? ""),
      model: String(rec.modelSelection.model ?? ""),
      options: normalizedOptions,
    },
    snoozed: rec.snoozed === true,
    checkedAt: String(rec.checkedAt ?? ""),
    source: rec.source,
  };
  const live = verifyThreadEvent(candidate, {
    seatId: expected.seatId,
    threadId: expected.threadId,
    worktree: expected.worktree,
  });
  if (!live.ok) return { ok: false, error: `receipt thread/options drift: ${live.error}` };
  const observed = Date.parse(candidate.checkedAt);
  const now = Date.parse(expected.nowIso);
  if (!Number.isFinite(observed) || !Number.isFinite(now)) return { ok: false, error: "receipt timestamp is invalid" };
  const ageMinutes = (now - observed) / 60_000;
  if (ageMinutes < 0) return { ok: false, error: "receipt timestamp is in the future" };
  if (!Number.isFinite(expected.maxFreshMinutes) || expected.maxFreshMinutes <= 0 || ageMinutes >= expected.maxFreshMinutes) {
    return { ok: false, error: `receipt is stale: age ${ageMinutes} minutes is not less than ${expected.maxFreshMinutes}` };
  }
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
  | { kind: "failure-inspect"; waitName: string; round: number; index: number; threadId: string }
  | { kind: "slurm-submit"; waitName: string; round: number; jobKey: string }
  | { kind: "slurm-terminal"; waitName: string; round: number; jobKey: string }
  | { kind: "approval-escalation"; waitName: string; round: number; label: string }
  | { kind: "review"; waitName: string; round: number }
  | { kind: "smoke-machine"; waitName: string; round: number; index: number }
  | { kind: "external-ready"; waitName: string }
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
  if (/^(?:leader|advisor|reviewer)-quota-ready\//.test(waitName)) return { kind: "external-ready", waitName };
  const failureInspectMatch = /^failure-inspect\/(\d+)\/(\d+)\/(.+?)(?:\/refresh\/\d+)?$/.exec(waitName);
  if (failureInspectMatch) {
    return { kind: "failure-inspect", waitName, round: Number(failureInspectMatch[1]), index: Number(failureInspectMatch[2]), threadId: failureInspectMatch[3] };
  }
  const slurmSubmitMatch = /^slurm-submit\/(\d+)\/(.+?)(?:\/refresh\/\d+)?$/.exec(waitName);
  if (slurmSubmitMatch) return { kind: "slurm-submit", waitName, round: Number(slurmSubmitMatch[1]), jobKey: slurmSubmitMatch[2] };
  const slurmTerminalMatch = /^slurm-terminal\/(\d+)\/(.+?)(?:\/refresh\/\d+)?$/.exec(waitName);
  if (slurmTerminalMatch) return { kind: "slurm-terminal", waitName, round: Number(slurmTerminalMatch[1]), jobKey: slurmTerminalMatch[2] };
  const approvalMatch = /^approval-escalation\/(\d+)\/(.+)$/.exec(waitName);
  if (approvalMatch) return { kind: "approval-escalation", waitName, round: Number(approvalMatch[1]), label: approvalMatch[2] };
  const reviewMatch = /^review\/(\d+)(?:\/refresh\/\d+)?$/.exec(waitName);
  if (reviewMatch) return { kind: "review", waitName, round: Number(reviewMatch[1]) };
  const smokeMatch = /^smoke-machine\/(\d+)\/(\d+)(?:\/refresh\/\d+)?$/.exec(waitName);
  if (smokeMatch) return { kind: "smoke-machine", waitName, round: Number(smokeMatch[1]), index: Number(smokeMatch[2]) };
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
  if (/^repo-verified(?:\/refresh\/\d+)?$/.test(waitName)) {
    return { kind: "repo-verified", waitName };
  }
  if (/^closure-authorization(?:\/\d+)?$/.test(waitName)) {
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

export function evaluateFailureInspectionGate(input: {
  evidence: unknown;
  expected: {
    attempt: number;
    runId: string;
    round: number;
    gate: string;
    seatId: string;
    instanceId: string;
    billingPool: string;
    threadId: string;
    worktree: string;
  };
}): { action: "signal"; payload: RawAgentFailureEvidence; classification: ReturnType<typeof classifyFailureError> }
  | { action: "hold"; reason: string; migrations: 0; paidCalls: 0 } {
  const checked = validateRawAgentFailureEvidence(input.evidence, input.expected);
  if (!checked.ok) return { action: "hold", reason: checked.error ?? "failure evidence binding failed", migrations: 0, paidCalls: 0 };
  const payload = input.evidence as RawAgentFailureEvidence;
  return { action: "signal", payload, classification: classifyFailureError(payload.rawThreadError) };
}

export function evaluateSlurmSubmissionGate(input: {
  request: unknown;
  contract: SlurmResourceContract;
  clusterInfo: SlurmClusterInfo;
  ledger: readonly SlurmSubmissionRecord[];
  submissionKey: string;
}): { action: "submit"; plan: PreAuthorizedSbatchPlan }
  | { action: "reuse"; existingRecord: SlurmSubmissionRecord }
  | { action: "escalate"; reason: string } {
  const intent = canSubmitSlurmIntent(input.ledger, input.submissionKey);
  if (!intent.allowSubmission) return { action: "reuse", existingRecord: intent.existingRecord };
  if (!input.request || typeof input.request !== "object") return { action: "escalate", reason: "Slurm submission request is missing" };
  const built = buildPreAuthorizedSbatchPlan(input.request as SlurmSubmissionRequest, input.contract, input.clusterInfo);
  if (!built.ok) return { action: "escalate", reason: built.reason };
  return { action: "submit", plan: built.plan };
}

export function evaluateSlurmTerminalGate(input: {
  record: SlurmSubmissionRecord;
  sacctStdout: string;
  artifactCheck: { exists: boolean; nonEmpty: boolean; atomicComplete: boolean };
  nowIso: string;
  minPollSeconds?: number;
}): { action: "verify"; payload: Record<string, unknown> }
  | { action: "hold"; reason: string; nextPollAllowedAt?: string } {
  if (!input.record.jobId) return { action: "hold", reason: "Slurm terminal gate has no persisted jobId" };
  const verified = verifySlurmTerminalWithArtifacts(input.record.jobId, input.sacctStdout, input.artifactCheck);
  if (!verified.ok || !verified.row) return { action: "hold", reason: verified.error ?? "Slurm terminal proof failed" };
  const minPollSeconds = input.minPollSeconds ?? 600;
  if (input.record.updatedAt && !slurmPollAllowed(input.record.updatedAt, input.nowIso, minPollSeconds)) {
    const last = Date.parse(input.record.updatedAt);
    return { action: "hold", reason: "Slurm poll interval has not elapsed", nextPollAllowedAt: new Date(last + minPollSeconds * 1000).toISOString() };
  }
  return {
    action: "verify",
    payload: {
      event: "slurm-terminal",
      submissionKey: input.record.submissionKey,
      contractDigest: input.record.contractDigest,
      runId: input.record.runId,
      round: input.record.round,
      jobId: input.record.jobId,
      state: verified.row.state,
      exitCode: verified.row.exitCode,
      outputPath: input.record.outputPath,
      artifacts: input.artifactCheck,
      observedAt: input.nowIso,
      source: "coordinator:sacct+artifact-check",
    },
  };
}

export function validateApprovalEscalation(
  receipt: unknown,
  expected: { runId: string; round: number; gate: string; label: string },
): { ok: boolean; error?: string } {
  if (!receipt || typeof receipt !== "object" || Array.isArray(receipt)) return { ok: false, error: "approval receipt is missing" };
  const value = receipt as Record<string, unknown>;
  for (const field of ["runId", "gate", "label"] as const) {
    if (typeof value[field] !== "string" || value[field] !== expected[field]) return { ok: false, error: `approval ${field} mismatch or missing` };
  }
  if (!Number.isInteger(value.round) || value.round !== expected.round) return { ok: false, error: "approval round mismatch or missing" };
  if (value.authorized !== true || typeof value.actor !== "string" || value.actor.trim() === "") return { ok: false, error: "approval must be authorized and name an actor" };
  if (typeof value.observedAt !== "string" || !Number.isFinite(Date.parse(value.observedAt))) return { ok: false, error: "approval observedAt is invalid" };
  if (value.source !== "user-approval") return { ok: false, error: "approval source must be user-approval" };
  return { ok: true };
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
  strictBound?: boolean;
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
    const validateReceipt = input.strictBound ? validateBoundThreadReceiptV25 : validateBoundThreadReceipt;
    const validated = validateReceipt(rec, {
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
    seatId: seat.seatId,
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
    worktree: ev.worktree && ev.worktree !== "" ? ev.worktree : input.expectedWorktree,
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
  strictBound?: boolean;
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
    strictBound: input.strictBound,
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
        instanceId: latestAvail.evidence.instanceId ?? SEATS[targetSeat].instanceId,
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
