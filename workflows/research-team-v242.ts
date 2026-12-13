// Manual-only V2.4.2 five-seat team loop with durable coordinator state,
// run/round/SHA-bound gates, real git+test verification contracts, explicit
// pause-on-hold gates, guarded issue comments, and model-free smoke mode.
const { workflow, step, wait, sleep, store, stop, within, agent, issues, title, tags } = T3;

import {
  SEAT_IDS,
  isApiSeat,
  paidCallAllowed,
  reviewerAllowed,
  validateRoundPlan,
  verifyThreadEvent,
} from "./model-policy.ts";
import {
  finalPushRequest,
  validateBoundVerifyMetadata,
  validateIntegrationEvidence,
  validateRepoState,
  validateReviewEvidence,
  validateVerifiedWorkerEvidence,
} from "./team-loop.ts";
import {
  isWorkerSeat,
  latestEvidenceFor,
  looksLikeQuota,
  validateQuotaEvidence,
  validateUnsnoozeReceipt,
} from "./quota-evidence.ts";
import {
  closureAllowed,
  freshnessDecision,
  paidStateMalformed,
  parsePaidState,
  reservePaidState,
  validateExternalClosureReceiptFor,
  validateResumeProvenance,
} from "./team-runtime.ts";
import type { CoordinatorStateSnapshot } from "./coordinator-core.ts";

const BoundVerifySchema = Schema.Struct({
  runId: Schema.optional(Schema.String),
  round: Schema.optional(Schema.Number),
  gate: Schema.optional(Schema.String),
  threadId: Schema.String,
  worktree: Schema.String,
  modelSelection: Schema.Struct({
    instanceId: Schema.String,
    model: Schema.String,
    options: Schema.Array(Schema.Struct({ id: Schema.String, value: Schema.String })),
  }),
  checkedAt: Schema.String,
  source: Schema.String,
});

const BoundQuotaSchema = Schema.Struct({
  runId: Schema.optional(Schema.String),
  round: Schema.optional(Schema.Number),
  gate: Schema.optional(Schema.String),
  seatId: Schema.String,
  family: Schema.String,
  instanceId: Schema.optional(Schema.String),
  threadId: Schema.String,
  worktree: Schema.optional(Schema.String),
  observedAt: Schema.String,
  rawError: Schema.String,
  reset: Schema.Union([
    Schema.Struct({ kind: Schema.Literal("verified"), at: Schema.String, raw: Schema.String }),
    Schema.Struct({ kind: Schema.Literal("unknown"), raw: Schema.String, timezoneAbsent: Schema.optional(Schema.Boolean) }),
  ]),
  status: Schema.String,
  source: Schema.String,
});

const RosterSchema = Schema.Struct({ seat: Schema.String, threadId: Schema.String, worktree: Schema.String });

const ResumeSchema = Schema.Struct({
  priorWorkflow: Schema.String,
  integratedCommitSha: Schema.String,
  worker: Schema.Struct({ seat: Schema.String, threadId: Schema.String, worktree: Schema.String, commitSha: Schema.String }),
  leaderThreadId: Schema.String,
  advisorThreadId: Schema.String,
  consumedPaidCalls: Schema.Number,
  priorEvidence: Schema.Struct({ advisorInitial: Schema.String, leaderPlan: Schema.String, workerResult: Schema.String }),
  provenanceSource: Schema.String,
  provenanceCheckedAt: Schema.String,
});

const ExternalReceipt = Schema.Struct({
  closed: Schema.Boolean,
  issueKey: Schema.String,
  commitSha: Schema.String,
  closedBy: Schema.String,
  closedAt: Schema.String,
  url: Schema.optional(Schema.String),
  source: Schema.String,
});

const PushReceipt = Schema.Struct({
  pushed: Schema.Boolean,
  branch: Schema.String,
  commitSha: Schema.String,
  remoteSha: Schema.String,
  force: Schema.Boolean,
});

const CommentReceipt = Schema.Struct({
  posted: Schema.Boolean,
  marker: Schema.String,
  commentId: Schema.String,
  url: Schema.String,
});

const RecoverySchema = Schema.Struct({
  preflight: BoundQuotaSchema,
  verification: BoundVerifySchema,
  snoozed: Schema.optional(Schema.Boolean),
});

const FailureEvidence = Schema.Struct({
  threadId: Schema.String,
  source: Schema.String,
  activity: Schema.String,
  resolved: Schema.Boolean,
});

const WorkerTestSchema = Schema.Struct({
  command: Schema.String,
  exitCode: Schema.Number,
  observedAt: Schema.String,
});

const VerifiedWorkerEvidenceSchema = Schema.Struct({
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
    tests: Schema.Array(WorkerTestSchema),
    changedFiles: Schema.Array(Schema.String),
    source: Schema.String,
    observedAt: Schema.String,
    note: Schema.optional(Schema.String),
  })),
  observedAt: Schema.String,
  source: Schema.String,
});

const VerifiedIntegrationSchema = Schema.Struct({
  runId: Schema.String,
  round: Schema.Number,
  status: Schema.Literals(["ok", "hold"]),
  holdReason: Schema.optional(Schema.String),
  branch: Schema.String,
  baseSha: Schema.String,
  commitSha: Schema.String,
  worktree: Schema.String,
  workerCommits: Schema.Array(Schema.Struct({ threadId: Schema.String, commitSha: Schema.String })),
  tests: Schema.Array(WorkerTestSchema),
  clean: Schema.Boolean,
  ancestryOk: Schema.Boolean,
  uncommitted: Schema.Number,
  observedAt: Schema.String,
  source: Schema.String,
});

const HoldResolutionSchema = Schema.Struct({
  action: Schema.Literals(["retry", "abort"]),
  authorized: Schema.Boolean,
  reason: Schema.String,
  actor: Schema.String,
});

const SmokeTurnSchema = Schema.Struct({
  step: Schema.String,
  outcome: Schema.Literals(["done", "failed"]),
  value: Schema.String,
  reason: Schema.optional(Schema.String),
  threadId: Schema.optional(Schema.String),
});

const SmokeScriptSchema = Schema.Struct({
  issueState: Schema.optional(Schema.String),
  closedStateName: Schema.optional(Schema.String),
  maxRounds: Schema.optional(Schema.Number),
  stopAtClosureAuthorization: Schema.optional(Schema.Boolean),
  turns: Schema.Array(SmokeTurnSchema),
});

const GATE_TIMEOUT = "30 minutes";
const WORKER_TIMEOUT = "2 hours";
const ISSUE_TIMEOUT = "14 days";
const FRESH_MINUTES = 60;
const MAX_HOLD_RETRIES = 3;

function extractJson(text: string): unknown {
  const trimmed = String(text).trim();
  const fenced = /```(?:json)?\s*([\s\S]*?)```/i.exec(trimmed);
  const body = fenced === null ? trimmed : fenced[1].trim();
  const start = body.indexOf("{");
  const end = body.lastIndexOf("}");
  if (start < 0 || end <= start) throw new Error("reply contains no JSON object");
  return JSON.parse(body.slice(start, end + 1));
}

function closedStateNameOf(detail: unknown): string | undefined {
  const states = (detail as { states?: { category?: unknown; name?: unknown; closeReason?: unknown }[] })?.states;
  if (!Array.isArray(states)) return undefined;
  const closed = states.filter((state) => state && state.category === "closed" && typeof state.name === "string");
  const completed = closed.find((state) => state.closeReason === "completed");
  return completed?.name as string | undefined;
}

function issueStateOf(detail: unknown): string {
  const value = detail as { state?: { category?: unknown } | unknown };
  if (value && typeof value === "object" && value.state && typeof value.state === "object") {
    const category = (value.state as { category?: unknown }).category;
    if (typeof category === "string") return category;
  }
  if (value && typeof value === "object" && typeof (value as { state?: unknown }).state === "string") return String((value as { state: string }).state);
  return "";
}

function callAgent(name: string, threadId: string, brief: string, timeout: string) {
  return within(`team-agent/${name}`, { limit: 1 }, agent.try(name, { thread: { threadId }, brief, timeout }));
}

workflow(
  "betabattery-team-v242",
  {
    version: 1,
    payload: Schema.Struct({
      taskId: Schema.String,
      mode: Schema.String,
      issueProjectId: Schema.String,
      issueTracker: Schema.String,
      issueHost: Schema.String,
      issueScope: Schema.String,
      issueKey: Schema.String,
      branch: Schema.String,
      baseSha: Schema.String,
      leader: RosterSchema,
      advisor: RosterSchema,
      reviewer: RosterSchema,
      workers: Schema.Array(RosterSchema),
      preflight: Schema.Array(BoundQuotaSchema),
      paidRun: Schema.Boolean,
      paidCallAllowance: Schema.Number,
      priorConsumedPaidCalls: Schema.Number,
      previousRunId: Schema.optional(Schema.String),
      resume: Schema.optional(ResumeSchema),
      autoCommentEnabled: Schema.optional(Schema.Boolean),
      maxRounds: Schema.optional(Schema.Number),
      smokeScript: Schema.optional(SmokeScriptSchema),
      dryRun: Schema.Boolean,
    }),
    concurrency: 1,
    resumeAfter: [],
  },
  Effect.fn(function* (p, run) {
    yield* title(`betabattery-team-v242 ${p.taskId}`);
    yield* tags(["betabattery", "v242", p.mode]);

    const storeKey = (suffix: string) => `betabattery/team-v242/${run.id}/${suffix}`;
    const address = { projectId: p.issueProjectId, tracker: p.issueTracker, host: p.issueHost, scope: p.issueScope, key: p.issueKey };
    const allowance = p.paidCallAllowance;
    const initialPaidUsed = p.mode === "resume-review" ? p.priorConsumedPaidCalls : 0;
    const leaderSeat = p.leader.seat;
    const autoComments = p.autoCommentEnabled === true && p.mode === "normal" && !p.dryRun;

    const unwrapStore = (value: unknown): string | undefined => {
      if (value && typeof value === "object" && "_tag" in (value as Record<string, unknown>)) {
        const option = value as { _tag?: string; value?: unknown };
        return option._tag === "Some" && typeof option.value === "string" ? option.value : undefined;
      }
      return typeof value === "string" ? value : undefined;
    };

    if (p.mode !== "smoke" && p.smokeScript !== undefined) {
      return yield* stop("smokeScript is forbidden outside smoke mode");
    }

    if (p.mode === "issue-probe") {
      const detail = yield* step("probe/issue-read", {
        returns: Schema.Struct({ ok: Schema.Boolean, detail: Schema.String, error: Schema.optional(Schema.String) }),
      }, Effect.gen(function* () {
        return yield* Effect.match(issues.read(address), {
          onFailure: (error) => ({ ok: false, detail: "", error: String(error) }),
          onSuccess: (value) => ({ ok: true, detail: JSON.stringify(value) }),
        });
      }));
      return yield* step("probe/finish", {
        returns: Schema.Struct({ probe: Schema.Boolean, ok: Schema.Boolean, detail: Schema.String }),
      }, Effect.succeed({ probe: true, ok: detail.ok, detail: detail.detail }));
    }

    if (p.mode === "fixture" || p.dryRun) {
      const checks = yield* step("fixture/policy", {
        returns: Schema.Struct({ ok: Schema.Boolean, detail: Schema.String }),
      }, Effect.sync(() => {
        const oldBlocked = {
          seatId: "solApiXhigh", family: "codex", instanceId: "codex_2", threadId: "t", worktree: "/w",
          observedAt: "2026-12-10T00:00:00Z", rawError: "blocked", reset: { kind: "verified", at: "2026-12-14T00:00:00Z", raw: "old" },
          status: "blocked", source: "fixture",
        };
        const newAvailable = { ...oldBlocked, observedAt: "2026-12-11T00:00:00Z", status: "available", rawError: "ok" };
        const newBlocked = { ...oldBlocked, observedAt: "2026-12-11T01:00:00Z", status: "blocked" };
        const fresh = freshnessDecision("2026-12-11T10:00:00Z", "2026-12-11T10:30:00Z", 60);
        const stale = freshnessDecision("2026-12-11T10:00:00Z", "2026-12-11T12:30:00Z", 60);
        const p0 = { severity: "P0" };
        const blocking = [p0].some((f) => f.severity === "P0" || f.severity === "P1");
        const results = {
          newerAvailableWins: latestEvidenceFor("solApiXhigh", [oldBlocked, newAvailable]).evidence?.status === "available",
          newerBlockedWins: latestEvidenceFor("solApiXhigh", [newAvailable, newBlocked]).evidence?.status === "blocked",
          freshnessAccepted: fresh.fresh,
          laterDecisionStale: stale.fresh === false,
          p0Blocks: blocking,
          reviewerDistinct: reviewerAllowed("deepseekFlashHigh", "solApiXhigh").ok,
          paidDisabledDenied: paidCallAllowed({ seatId: "lunaApiMax", paidRunEnabled: false, allowance: 5, used: 0 }).ok === false,
        };
        return { ok: Object.values(results).every(Boolean), detail: JSON.stringify(results) };
      }));
      if (!checks.ok) return yield* stop(`V2.4.2 fixture failed: ${checks.detail}`);
      const fixtureKey = storeKey("fixture-paid");
      const fixtureReserve = function* (label: string) {
        return yield* step(`fixture/reserve/${label}`, {
          returns: Schema.Struct({ reserved: Schema.Boolean, used: Schema.Number }),
        }, Effect.gen(function* () {
          const updated = yield* store.entry(fixtureKey, Schema.String).update((raw) =>
            reservePaidState(unwrapStore(raw), label, 2, 0).stateJson);
          const state = parsePaidState(Option.isNone(updated) ? undefined : updated.value, 0);
          return { reserved: state.calls[label] === true, used: state.used };
        }));
      };
      const r1 = yield* fixtureReserve("round-0/advisor");
      const r2 = yield* fixtureReserve("round-1/leader");
      const r3 = yield* fixtureReserve("round-2/extra");
      if (!r1.reserved || r1.used !== 1 || !r2.reserved || r2.used !== 2 || r3.reserved) {
        return yield* stop(`Fixture paid reservation failed: ${JSON.stringify({ r1, r2, r3 })}`);
      }
      const wake = yield* wait("fixture/wake", { returns: Schema.Struct({ nowIso: Schema.String }), timeout: "1 hour" });
      if (Option.isNone(wake)) return yield* stop("Fixture wake expired");
      const later = freshnessDecision("2026-12-11T10:00:00Z", wake.value.nowIso, 60);
      return yield* step("fixture/finish", {
        returns: Schema.Struct({ fixture: Schema.Boolean, detail: Schema.String, laterStale: Schema.Boolean }),
      }, Effect.succeed({ fixture: true, detail: checks.detail, laterStale: later.fresh === false }));
    }

    if (p.mode !== "normal" && p.mode !== "resume-review" && p.mode !== "smoke") {
      return yield* stop("mode must be normal, resume-review, smoke, issue-probe, or fixture");
    }
    if (p.mode === "smoke" && p.smokeScript === undefined) {
      return yield* stop("smoke mode requires smokeScript");
    }
    if (p.paidRun && (!Number.isInteger(allowance) || allowance < 1)) return yield* stop("paidRun requires a bounded paidCallAllowance");
    if (isApiSeat(leaderSeat) && !p.paidRun) return yield* stop("API leader requires paidRun and allowance");
    if (isApiSeat(p.advisor.seat) && !p.paidRun) return yield* stop("API advisor requires paidRun and allowance");

    let activeRoster = p.workers.map((worker) => ({ ...worker }));
    let pendingTasks: string[] = [];
    let round = 0;
    let currentBaseSha = p.baseSha;
    let currentPlan: CoordinatorStateSnapshot["currentPlan"];
    let workerOutcomes: CoordinatorStateSnapshot["workerOutcomes"];
    let verifiedWorkerCommits: CoordinatorStateSnapshot["verifiedWorkerCommits"];
    let integratedCommitSha: string | undefined;
    let lastReview: CoordinatorStateSnapshot["lastReview"];

    const publishState = function* (
      stepTag: string,
      phase: string,
      extra?: {
        pendingWait?: CoordinatorStateSnapshot["pendingWait"];
        holdReason?: string;
        holdNeedsUser?: boolean;
      },
    ) {
      return yield* step(`state/${stepTag}`, { returns: Schema.String }, Effect.gen(function* () {
        const snapshot: CoordinatorStateSnapshot = {
          runId: run.id,
          workflow: "betabattery-team-v242",
          taskId: p.taskId,
          mode: p.mode,
          issueKey: p.issueKey,
          issueScope: p.issueScope,
          branch: p.branch,
          baseSha: currentBaseSha,
          round,
          phase,
          ...(extra?.pendingWait ? { pendingWait: extra.pendingWait } : {}),
          leader: { ...p.leader },
          advisor: { ...p.advisor },
          reviewer: { ...p.reviewer },
          activeRoster: activeRoster.map((w) => ({ ...w })),
          ...(currentPlan ? { currentPlan } : {}),
          ...(workerOutcomes ? { workerOutcomes } : {}),
          ...(verifiedWorkerCommits ? { verifiedWorkerCommits } : {}),
          ...(integratedCommitSha ? { integratedCommitSha } : {}),
          ...(lastReview ? { lastReview } : {}),
          pendingTasks: [...pendingTasks],
          ...(extra?.holdReason ? { holdReason: extra.holdReason } : {}),
          ...(extra?.holdNeedsUser !== undefined ? { holdNeedsUser: extra.holdNeedsUser } : {}),
          updatedAt: new Date().toISOString(),
        };
        const json = JSON.stringify(snapshot);
        yield* store.entry(storeKey("state"), Schema.String).set(json);
        return phase;
      }));
    };

    // Persist initial preflight evidence supplied at start so coordinator can inspect it if fresh.
    if (p.preflight.length > 0) {
      yield* step("init/preflight-seed", { returns: Schema.Number }, Effect.gen(function* () {
        let count = 0;
        for (const ev of p.preflight) {
          const valid = validateQuotaEvidence(ev);
          if (!valid.ok) continue;
          const key = storeKey(`evidence/${ev.seatId}/${ev.instanceId ?? "unknown"}`);
          yield* store.entry(key, Schema.String).set(JSON.stringify(ev));
          count += 1;
        }
        return count;
      }));
    }

    const verifySeat = function* (label: string, seat: string, threadId: string, worktree: string) {
      for (let attempt = 0; attempt < 2; attempt++) {
        const suffix = attempt === 0 ? label : `${label}/refresh/${attempt}`;
        const waitName = `verify/${suffix}`;
        yield* publishState(`pre-${waitName}`, `verify-${label}`, {
          pendingWait: {
            waitName,
            kind: "verify",
            expectedSeat: seat,
            expectedThreadId: threadId,
            expectedWorktree: worktree,
            requestKey: `${run.id}/${waitName}`,
            createdAt: new Date().toISOString(),
          },
        });
        const event = yield* wait(waitName, { returns: BoundVerifySchema, timeout: GATE_TIMEOUT });
        if (Option.isNone(event)) return yield* stop(`Verification gate expired: ${suffix}`);
        if (event.value.runId !== undefined || event.value.round !== undefined || event.value.gate !== undefined) {
          const bound = validateBoundVerifyMetadata(event.value, { runId: run.id, round, gate: waitName });
          if (!bound.ok) return yield* stop(`Verification binding rejected at ${suffix}: ${bound.error}`);
        }
        const check = verifyThreadEvent(event.value, { seatId: seat as never, threadId, worktree });
        if (!check.ok) return yield* stop(`Verification failed at ${suffix}: ${check.error}`);
        if (isApiSeat(seat) && (!p.paidRun || allowance < 1)) return yield* stop(`API seat ${seat} requires paid run`);
        const fresh = yield* step(`verify-freshness/${suffix}`, {
          returns: Schema.Struct({ fresh: Schema.Boolean, reason: Schema.optional(Schema.String) }),
        }, Effect.sync(() => freshnessDecision(event.value.checkedAt, new Date().toISOString(), FRESH_MINUTES)));
        if (fresh.fresh) return event.value;
      }
      return yield* stop(`Fresh verification required for ${label}`);
    };

    const requireAvailable = function* (label: string, seat: string, threadId: string, worktree: string) {
      for (let attempt = 0; attempt < 2; attempt++) {
        const suffix = attempt === 0 ? label : `${label}/refresh/${attempt}`;
        const waitName = `preflight/${suffix}`;
        yield* publishState(`pre-${waitName}`, `preflight-${label}`, {
          pendingWait: {
            waitName,
            kind: "preflight",
            expectedSeat: seat,
            expectedThreadId: threadId,
            expectedWorktree: worktree,
            requestKey: `${run.id}/${waitName}`,
            createdAt: new Date().toISOString(),
          },
        });
        const event = yield* wait(waitName, { returns: BoundQuotaSchema, timeout: GATE_TIMEOUT });
        if (Option.isNone(event)) return yield* stop(`Quota preflight expired: ${suffix}`);
        let current = event.value;
        if (current.runId !== undefined && current.runId !== run.id) {
          return yield* stop(`Quota preflight runId mismatch at ${suffix}`);
        }
        if (current.round !== undefined && current.round !== round) {
          return yield* stop(`Quota preflight round mismatch at ${suffix}`);
        }
        if (current.gate !== undefined && current.gate !== waitName) {
          return yield* stop(`Quota preflight gate mismatch at ${suffix}`);
        }
        if (current.status !== "available") {
          const parkName = `preflight/${suffix}/park`;
          yield* publishState(`park-${suffix}`, "paused-quota-park", {
            pendingWait: {
              waitName: parkName,
              kind: "quota-park",
              expectedSeat: seat,
              expectedThreadId: threadId,
              expectedWorktree: worktree,
              requestKey: `${run.id}/${parkName}`,
              createdAt: new Date().toISOString(),
            },
            holdReason: `Seat ${seat} blocked: ${current.rawError}`,
            holdNeedsUser: true,
          });
          const parked = yield* wait(parkName, { returns: BoundQuotaSchema, timeout: ISSUE_TIMEOUT });
          if (Option.isNone(parked)) return yield* stop(`Quota park wait expired for ${suffix}`);
          current = parked.value;
        }
        const checked = validateQuotaEvidence(current, seat);
        if (!checked.ok) return yield* stop(`Quota preflight rejected at ${suffix}: ${checked.error}`);
        if (current.status !== "available") return yield* stop(`Seat ${seat} is still not available at ${suffix}`);
        if (current.threadId !== threadId) return yield* stop(`Quota preflight thread changed at ${suffix}`);
        if (current.worktree !== undefined && current.worktree !== "" && current.worktree !== worktree) {
          return yield* stop(`Quota preflight worktree changed at ${suffix}`);
        }
        if (isApiSeat(seat) && (!p.paidRun || allowance < 1)) return yield* stop(`API seat ${seat} requires paid run`);
        const recorded = yield* step(`evidence-record/${suffix}`, {
          returns: Schema.Struct({ ok: Schema.Boolean, reason: Schema.optional(Schema.String) }),
        }, Effect.gen(function* () {
          const key = storeKey(`evidence/${seat}/${current.instanceId ?? "unknown"}`);
          const stored = yield* store.entry(key, Schema.String).get;
          if (!Option.isNone(stored)) {
            try {
              const prior = JSON.parse(stored.value) as { observedAt?: string; status?: string };
              if (typeof prior.observedAt === "string") {
                const delta = Date.parse(current.observedAt) - Date.parse(prior.observedAt);
                if (delta < 0) return { ok: false, reason: "older evidence than the persisted latest" };
                if (delta === 0 && prior.status !== current.status) return { ok: false, reason: "same-time conflicting evidence" };
              }
            } catch {
              return { ok: false, reason: "malformed persisted evidence" };
            }
          }
          yield* store.entry(key, Schema.String).set(JSON.stringify(current));
          return { ok: true };
        }));
        if (!recorded.ok) return yield* stop(`Evidence precedence rejected at ${suffix}: ${recorded.reason}`);
        const fresh = yield* step(`freshness/${suffix}`, {
          returns: Schema.Struct({ fresh: Schema.Boolean, reason: Schema.optional(Schema.String) }),
        }, Effect.sync(() => freshnessDecision(current.observedAt, new Date().toISOString(), FRESH_MINUTES)));
        if (fresh.fresh) return current;
      }
      return yield* stop(`Fresh quota evidence required for ${label}`);
    };

    const reservePaid = function* (label: string, seat: string) {
      if (!isApiSeat(seat)) return { paid: false, used: initialPaidUsed };
      if (p.mode === "smoke") return yield* stop(`Paid API seat ${seat} is forbidden in smoke mode`);
      const stateKey = storeKey("paid-state");
      const outcome = yield* step(`paid-reserve/${label}`, {
        returns: Schema.Struct({ reserved: Schema.Boolean, used: Schema.Number, reason: Schema.optional(Schema.String) }),
      }, Effect.gen(function* () {
        const current = yield* store.entry(stateKey, Schema.String).get;
        const malformed = paidStateMalformed(Option.isNone(current) ? undefined : current.value);
        const updated = yield* store.entry(stateKey, Schema.String).update((raw) =>
          reservePaidState(unwrapStore(raw), label, allowance, initialPaidUsed).stateJson);
        const state = parsePaidState(Option.isNone(updated) ? undefined : updated.value, initialPaidUsed);
        const reserved = state.calls[label] === true;
        return {
          reserved,
          used: state.used,
          reason: reserved ? undefined : (malformed ? "malformed paid state; fail closed" : (state.used >= allowance ? "paid call allowance exhausted" : "reservation denied")),
        };
      }));
      if (!outcome.reserved) return yield* stop(`Paid call denied (${label}/${seat}): ${outcome.reason}`);
      return { paid: true, used: outcome.used };
    };

    const agentCall = function* (name: string, seat: string, threadId: string, brief: string, timeout: string) {
      if (p.mode === "smoke") {
        const scripted = p.smokeScript?.turns.find((entry) => entry.step === name);
        if (!scripted) return yield* stop(`Smoke script missing scripted turn for ${name}`);
        return yield* step(`smoke-agent/${name}`, {
          returns: Schema.Struct({
            outcome: Schema.Literals(["done", "failed"]),
            value: Schema.String,
            reason: Schema.String,
            thread: Schema.Struct({ threadId: Schema.String }),
          }),
        }, Effect.succeed({
          outcome: scripted.outcome,
          value: scripted.value,
          reason: scripted.reason ?? "",
          thread: { threadId: scripted.threadId ?? threadId },
        }));
      }
      yield* reservePaid(name, seat);
      return yield* callAgent(name, threadId, brief, timeout);
    };

    const issueRead = function* (label: string) {
      if (p.mode === "smoke") {
        return yield* step(`smoke-issue-read/${label}`, {
          returns: Schema.Struct({ ok: Schema.Boolean, state: Schema.String, closedState: Schema.optional(Schema.String), error: Schema.optional(Schema.String) }),
        }, Effect.succeed({
          ok: true,
          state: p.smokeScript?.issueState ?? "open",
          closedState: p.smokeScript?.closedStateName ?? "Done",
        }));
      }
      return yield* step(`issue-read/${label}`, {
        returns: Schema.Struct({ ok: Schema.Boolean, state: Schema.String, closedState: Schema.optional(Schema.String), error: Schema.optional(Schema.String) }),
      }, Effect.gen(function* () {
        return yield* Effect.match(issues.read(address), {
          onFailure: (error) => ({ ok: false, state: "", error: String(error) }),
          onSuccess: (detail) => ({ ok: true, state: issueStateOf(detail), closedState: closedStateNameOf(detail) }),
        });
      }));
    };

    const commentOnce = function* (kind: string, body: string) {
      const marker = `<!-- t3-team-v242:issue-${p.issueKey}:${kind}:1 -->`;
      if (!autoComments) {
        yield* step(`issue-comment-skipped/${kind}`, { returns: Schema.String }, Effect.gen(function* () {
          yield* store.entry(storeKey(`skipped-comments/${kind}`), Schema.String).set(body);
          return marker;
        }));
        return `skipped:${marker}`;
      }
      const key = `betabattery/team-v242/issue-${p.issueKey}/${kind}/1`;
      const existing = yield* store.entry(key, Schema.String).get;
      if (!Option.isNone(existing)) return existing.value;
      const posted = yield* step(`issue-comment/${kind}`, {
        returns: Schema.Struct({ ok: Schema.Boolean, error: Schema.optional(Schema.String) }),
      }, Effect.gen(function* () {
        return yield* Effect.match(issues.comment(address, body), {
          onFailure: (error) => ({ ok: false, error: String(error) }),
          onSuccess: () => ({ ok: true }),
        });
      }));
      if (posted.ok) {
        yield* store.entry(key, Schema.String).set(marker);
        return marker;
      }
      yield* store.entry(storeKey(`pending-comment/${kind}`), Schema.String).set(body);
      const waitName = `issue-comment-receipt/${kind}`;
      yield* publishState(`wait-${waitName}`, "paused-comment-receipt", {
        pendingWait: { waitName, kind: "comment-receipt", requestKey: `${run.id}/${waitName}`, createdAt: new Date().toISOString() },
        holdReason: `Issue comment failed natively for ${kind}; awaiting authorized comment receipt`,
        holdNeedsUser: true,
      });
      const receipt = yield* wait(waitName, { returns: CommentReceipt, timeout: ISSUE_TIMEOUT });
      if (Option.isNone(receipt)) return yield* stop(`Comment receipt expired: ${kind}`);
      if (receipt.value.posted !== true || receipt.value.marker !== marker) return yield* stop(`Comment receipt rejected: ${kind}`);
      yield* store.entry(key, Schema.String).set(receipt.value.commentId);
      return receipt.value.commentId;
    };

    const reviewRound = function* (reviewedCommit: string, workerThreadIds: string[], priorEvidence: string, currentRound: number, reviewSeat: string) {
      if (reviewSeat !== p.reviewer.seat) return yield* stop(`Reviewer seat ${p.reviewer.seat} does not match leader plan ${reviewSeat}`);
      const reviewerCheck = reviewerAllowed(p.reviewer.seat, leaderSeat);
      if (!reviewerCheck.ok) return yield* stop(`Reviewer rejected: ${reviewerCheck.error}`);
      if (p.reviewer.threadId === p.leader.threadId || p.reviewer.threadId === p.advisor.threadId || workerThreadIds.includes(p.reviewer.threadId)) {
        return yield* stop("Reviewer must use a separate thread");
      }
      if ([p.leader.worktree, p.advisor.worktree, ...activeRoster.filter((w) => workerThreadIds.includes(w.threadId)).map((w) => w.worktree)].includes(p.reviewer.worktree)) {
        return yield* stop("Reviewer worktree must be distinct");
      }
      yield* verifySeat(`reviewer/${currentRound}`, p.reviewer.seat, p.reviewer.threadId, p.reviewer.worktree);
      yield* requireAvailable(`reviewer/${currentRound}`, p.reviewer.seat, p.reviewer.threadId, p.reviewer.worktree);
      yield* publishState(`pre-review-${currentRound}`, "review");
      const reviewReply = yield* agentCall(`review/${currentRound}`, p.reviewer.seat, p.reviewer.threadId, [
        "You are a read-only reviewer on a separate thread. Do not edit files or run writes.",
        `Task ${p.taskId}; issue #${p.issueKey}; pinned commit ${reviewedCommit}.`,
        `Prior evidence: ${priorEvidence}`,
        'Return only JSON: {"verdict":"approve|changes|block","findings":[{"severity":"P0|P1|P2|P3","summary":"...","evidence":"..."}]}',
      ].join("\n"), "1 hour");
      if (reviewReply.outcome !== "done") return yield* stop(`Review failed: ${reviewReply.reason}`);
      if ((reviewReply.thread?.threadId ?? "") !== p.reviewer.threadId) return yield* stop("Reviewer thread changed");
      let reviewRaw: unknown;
      try {
        reviewRaw = extractJson(String(reviewReply.value));
      } catch (error) {
        return yield* stop(`Review is not valid JSON: ${String(error)}`);
      }
      const rr = reviewRaw as { verdict?: unknown; findings?: { severity?: unknown; summary?: unknown; evidence?: unknown }[] };
      const check = validateReviewEvidence({
        reviewerSeat: p.reviewer.seat,
        reviewerThreadId: p.reviewer.threadId,
        pinnedCommitSha: reviewedCommit,
        readOnly: true,
        verdict: rr.verdict,
        findings: Array.isArray(rr.findings) ? rr.findings.map((f) => ({ severity: f.severity, summary: f.summary, evidence: f.evidence })) : rr.findings,
      }, {
        pinnedCommitSha: reviewedCommit,
        reviewerSeat: p.reviewer.seat,
        leaderSeat,
        leaderThreadId: p.leader.threadId,
        workerThreadIds,
      });
      if (!check.ok) return yield* stop(`Review rejected: ${check.error}`);
      const blocking = Array.isArray(rr.findings) && rr.findings.some((f) => f.severity === "P0" || f.severity === "P1");
      const approved = rr.verdict === "approve" && !blocking;
      lastReview = {
        commitSha: reviewedCommit,
        verdict: String(rr.verdict),
        blocking,
        approved,
        findingsCount: Array.isArray(rr.findings) ? rr.findings.length : 0,
      };
      yield* commentOnce(`review-evidence-${currentRound}`, [
        `<!-- t3-team-v242:issue-${p.issueKey}:review-evidence-${currentRound}:1 -->`,
        `Review at \`${reviewedCommit}\`: verdict=\`${String(rr.verdict)}\`; blocking=${blocking}.`,
        "```json", JSON.stringify(reviewRaw, null, 2), "```",
      ].join("\n"));

      yield* verifySeat(`advisor-review/${currentRound}`, p.advisor.seat, p.advisor.threadId, p.advisor.worktree);
      yield* requireAvailable(`advisor-review/${currentRound}`, p.advisor.seat, p.advisor.threadId, p.advisor.worktree);
      yield* publishState(`pre-advisor-review-${currentRound}`, "advisor-review");
      const advice = yield* agentCall(`advisor-review/${currentRound}`, p.advisor.seat, p.advisor.threadId, [
        "You are the Advisor. Do not dispatch, edit, or claim science passed.",
        `Task ${p.taskId}; issue #${p.issueKey}; reviewed SHA ${reviewedCommit}.`,
        `Prior evidence: ${priorEvidence}`,
        `Review: ${JSON.stringify(reviewRaw)}; blocking=${blocking}.`,
        "Give the Leader the smallest targeted fix or say no further work.",
      ].join("\n"), "30 minutes");
      if (advice.outcome !== "done") return yield* stop(`Advisor failed: ${advice.reason}`);
      if ((advice.thread?.threadId ?? "") !== p.advisor.threadId) return yield* stop("Advisor thread changed");

      yield* verifySeat(`leader-decision/${currentRound}`, leaderSeat, p.leader.threadId, p.leader.worktree);
      yield* requireAvailable(`leader-decision/${currentRound}`, leaderSeat, p.leader.threadId, p.leader.worktree);
      yield* publishState(`pre-leader-decision-${currentRound}`, "leader-decision");
      const decisionReply = yield* agentCall(`leader-decision/${currentRound}`, leaderSeat, p.leader.threadId, [
        "You are the Active Leader. Decide from evidence, review and advisor note.",
        `Task ${p.taskId}; issue #${p.issueKey}; reviewed SHA ${reviewedCommit}.`,
        `Prior evidence: ${priorEvidence}`,
        `Advisor: ${String(advice.value)}`, `Review: ${JSON.stringify(reviewRaw)}`, `Blocking: ${blocking}.`,
        'Return only JSON: {"decision":"continue|close","nextTasks":["..."]}',
        "If the reviewed test meets acceptance, recommend close and request authorization; the issue is open and closure happens only after approval. Otherwise continue with concrete nextTasks. Never close it yourself.",
      ].join("\n"), "30 minutes");
      if (decisionReply.outcome !== "done") return yield* stop(`Leader decision failed: ${decisionReply.reason}`);
      if ((decisionReply.thread?.threadId ?? "") !== p.leader.threadId) return yield* stop("Leader thread changed");
      let decisionRaw: unknown;
      try {
        decisionRaw = extractJson(String(decisionReply.value));
      } catch (error) {
        return yield* stop(`Leader decision invalid JSON: ${String(error)}`);
      }
      const decision = decisionRaw as { decision?: unknown; nextTasks?: unknown };
      if (decision.decision !== "continue" && decision.decision !== "close") return yield* stop("Leader decision is invalid");
      const nextTasks = Array.isArray(decision.nextTasks) ? decision.nextTasks.map(String) : [];
      yield* store.entry(storeKey(`nextTasks/${currentRound}`), Schema.String).set(JSON.stringify(nextTasks));
      return { decision: String(decision.decision), nextTasks, blocking, approved, reviewRaw };
    };

    const closeAndPush = function* (reviewedCommit: string, decision: string, approved: boolean, blocking: boolean) {
      if (decision !== "close" || !approved || blocking) return yield* stop("Closure requires close + approve + no P0/P1");
      yield* publishState("closure-authorization", "closure-authorization", {
        pendingWait: {
          waitName: "closure-authorization",
          kind: "closure-authorization",
          expectedCommitSha: reviewedCommit,
          requestKey: `${run.id}/closure-authorization`,
          createdAt: new Date().toISOString(),
        },
        holdReason: `Explicit user closure-authorization required for issue #${p.issueKey} at ${reviewedCommit}`,
        holdNeedsUser: true,
      });
      if (p.mode === "smoke" && p.smokeScript?.stopAtClosureAuthorization === true) {
        return yield* step("smoke/finish-before-closure", {
          returns: Schema.Struct({
            smoke: Schema.Boolean,
            taskId: Schema.String,
            roundsCompleted: Schema.Number,
            reviewedCommit: Schema.String,
            pausedAt: Schema.String,
          }),
        }, Effect.succeed({
          smoke: true,
          taskId: p.taskId,
          roundsCompleted: round + 1,
          reviewedCommit,
          pausedAt: "closure-authorization",
        }));
      }
      const auth = yield* wait("closure-authorization", {
        returns: Schema.Struct({ authorized: Schema.Boolean, issueKey: Schema.String, commitSha: Schema.String, branch: Schema.String }),
        timeout: ISSUE_TIMEOUT,
      });
      if (Option.isNone(auth) || auth.value.authorized !== true) return yield* stop("Closure authorization expired or denied");
      if (auth.value.issueKey !== p.issueKey || auth.value.commitSha !== reviewedCommit || auth.value.branch !== p.branch) {
        return yield* stop("Closure authorization identity/commit/branch mismatch");
      }
      yield* publishState("repo-verified", "repo-verified", {
        pendingWait: {
          waitName: "repo-verified",
          kind: "repo-verified",
          expectedCommitSha: reviewedCommit,
          requestKey: `${run.id}/repo-verified`,
          createdAt: new Date().toISOString(),
        },
      });
      const repo = yield* wait("repo-verified", {
        returns: Schema.Struct({ branch: Schema.String, headSha: Schema.String, clean: Schema.Boolean, ancestryOk: Schema.Boolean, uncommitted: Schema.Number }),
        timeout: GATE_TIMEOUT,
      });
      if (Option.isNone(repo)) return yield* stop("Repo verification expired");
      const repoCheck = validateRepoState(repo.value, { branch: p.branch, commitSha: reviewedCommit });
      if (!repoCheck.ok) return yield* stop(`Repo verification rejected: ${repoCheck.error}`);
      const before = yield* issueRead("closure-before");
      if (!before.ok) return yield* stop(`Issue read failed: ${before.error}`);
      if (before.state !== "closed") {
        if (p.mode === "smoke") {
          return yield* stop("Smoke mode must not close a real issue");
        }
        if (before.closedState === undefined) {
          yield* publishState("external-closure-receipt", "paused-external-closure", {
            pendingWait: {
              waitName: "external-closure-receipt",
              kind: "external-closure-receipt",
              expectedCommitSha: reviewedCommit,
              requestKey: `${run.id}/external-closure-receipt`,
              createdAt: new Date().toISOString(),
            },
            holdReason: "No documented closed state; awaiting authorized external-closure-receipt",
            holdNeedsUser: true,
          });
          const receipt = yield* wait("external-closure-receipt", { returns: ExternalReceipt, timeout: ISSUE_TIMEOUT });
          if (Option.isNone(receipt)) return yield* stop("No documented closed state and external closure receipt expired");
          const valid = validateExternalClosureReceiptFor(receipt.value, { issueKey: p.issueKey, commitSha: reviewedCommit });
          if (!valid.ok) return yield* stop(`External closure receipt rejected: ${valid.error}`);
        } else {
          const native = yield* step("issue-close-native", {
            returns: Schema.Struct({ ok: Schema.Boolean, error: Schema.optional(Schema.String) }),
          }, Effect.gen(function* () {
            return yield* Effect.match(issues.setState(address, before.closedState as string), {
              onFailure: (error) => ({ ok: false, error: String(error) }),
              onSuccess: () => ({ ok: true }),
            });
          }));
          if (!native.ok) {
            yield* store.entry(storeKey("native-close-error"), Schema.String).set(String(native.error ?? "unknown"));
            yield* publishState("external-closure-receipt-fallback", "paused-external-closure", {
              pendingWait: {
                waitName: "external-closure-receipt",
                kind: "external-closure-receipt",
                expectedCommitSha: reviewedCommit,
                requestKey: `${run.id}/external-closure-receipt`,
                createdAt: new Date().toISOString(),
              },
              holdReason: `Native close failed (${String(native.error ?? "unknown")}); awaiting external-closure-receipt`,
              holdNeedsUser: true,
            });
            const receipt = yield* wait("external-closure-receipt", { returns: ExternalReceipt, timeout: ISSUE_TIMEOUT });
            if (Option.isNone(receipt)) return yield* stop("External closure receipt expired");
            const valid = validateExternalClosureReceiptFor(receipt.value, { issueKey: p.issueKey, commitSha: reviewedCommit });
            if (!valid.ok) return yield* stop(`External closure receipt rejected: ${valid.error}`);
          }
        }
        let after = yield* issueRead("closure-after");
        if (!after.ok || after.state !== "closed") {
          yield* sleep("finalize/wait-1", "30 seconds");
          after = yield* issueRead("closure-after-2");
        }
        if (!after.ok || after.state !== "closed") {
          yield* publishState("closure-readback", "paused-closure-readback", {
            pendingWait: {
              waitName: "closure-readback",
              kind: "closure-readback",
              requestKey: `${run.id}/closure-readback`,
              createdAt: new Date().toISOString(),
            },
            holdReason: "Native read did not confirm closure yet; awaiting closure-readback",
            holdNeedsUser: true,
          });
          const ready = yield* wait("closure-readback", { returns: Schema.Struct({ ready: Schema.Boolean, state: Schema.String }), timeout: ISSUE_TIMEOUT });
          if (Option.isNone(ready) || ready.value.ready !== true || ready.value.state !== "closed") return yield* stop("Native read did not confirm closure");
          after = yield* issueRead("closure-after-3");
        }
        if (!after.ok || after.state !== "closed") return yield* stop("Issue did not verify closed");
      }
      const closure = closureAllowed({
        decision, approved, blocking, authorized: true, issueState: "closed",
        reviewedCommit, authCommit: auth.value.commitSha, branchOk: auth.value.branch === p.branch,
      });
      if (!closure.ok) return yield* stop(`Closure rejected: ${closure.error}`);
      yield* commentOnce("closure", [
        `<!-- t3-team-v242:issue-${p.issueKey}:closure:1 -->`,
        `Issue #${p.issueKey} closed at reviewed commit \`${reviewedCommit}\` after approve/no P0-P1 and explicit authorization.`,
      ].join("\n"));
      const request = finalPushRequest({ branch: p.branch, commitSha: reviewedCommit, taskId: p.taskId });
      yield* store.entry(storeKey("push-key"), Schema.String).set(request.key);
      yield* publishState("push-receipt", "push-receipt", {
        pendingWait: {
          waitName: "push-receipt",
          kind: "push-receipt",
          expectedCommitSha: reviewedCommit,
          requestKey: request.key,
          createdAt: new Date().toISOString(),
        },
        holdReason: `Explicit non-force push required for branch ${p.branch} at ${reviewedCommit}`,
        holdNeedsUser: true,
      });
      const push = yield* wait("push-receipt", { returns: PushReceipt, timeout: ISSUE_TIMEOUT });
      if (Option.isNone(push)) return yield* stop("Push receipt expired");
      if (push.value.pushed !== true || push.value.force !== false || push.value.branch !== p.branch
        || push.value.commitSha !== reviewedCommit || push.value.remoteSha !== reviewedCommit) {
        return yield* stop("Push receipt does not verify exact non-force remote commit");
      }
      yield* publishState("completed", "completed");
      return yield* step("finish", {
        returns: Schema.Struct({ taskId: Schema.String, commitSha: Schema.String, pushKey: Schema.String, force: Schema.Boolean }),
      }, Effect.succeed({ taskId: p.taskId, commitSha: reviewedCommit, pushKey: request.key, force: false }));
    };

    let initialAdvice = "";
    let priorEvidence = JSON.stringify({ note: "normal path: current round evidence precedes review" });

    if (p.mode === "resume-review") {
      const resume = validateResumeProvenance(p.resume, {
        leaderThreadId: p.leader.threadId,
        advisorThreadId: p.advisor.threadId,
        workerThreadIds: p.workers.map((w) => w.threadId),
        issueKey: p.issueKey,
      }, allowance);
      if (!resume.ok || resume.value === undefined) return yield* stop(`Resume provenance rejected: ${resume.error}`);
      if (p.previousRunId === undefined) return yield* stop("previousRunId is required");
      if (resume.value.integratedCommitSha !== p.baseSha) return yield* stop("baseSha must equal resume commit");
      if (resume.value.consumedPaidCalls !== p.priorConsumedPaidCalls) return yield* stop("consumed paid calls mismatch");
      if ([resume.value.priorEvidence.advisorInitial, resume.value.priorEvidence.leaderPlan, resume.value.priorEvidence.workerResult].some((text) => text.trim() === "")) {
        return yield* stop("priorEvidence must be non-empty");
      }
      const lockKey = `betabattery/team-v242/resume-lock/${p.issueScope}/${p.issueKey}/${p.previousRunId}/${resume.value.integratedCommitSha}`;
      const lock = yield* step("resume-lock", {
        returns: Schema.Struct({ ok: Schema.Boolean, owner: Schema.optional(Schema.String) }),
      }, Effect.gen(function* () {
        const current = yield* store.entry(lockKey, Schema.String).get;
        if (!Option.isNone(current)) return { ok: current.value === run.id, owner: current.value };
        const updated = yield* store.entry(lockKey, Schema.String).update((value) => unwrapStore(value) ?? run.id);
        const owner = Option.isNone(updated) ? undefined : updated.value;
        return { ok: owner === run.id, owner };
      }));
      if (!lock.ok) return yield* stop(`Duplicate resume claimed by ${lock.owner ?? "unknown"}`);
      const rw = p.workers.find((w) => w.threadId === resume.value!.worker.threadId);
      if (rw === undefined || rw.seat !== resume.value.worker.seat || rw.worktree !== resume.value.worker.worktree) {
        return yield* stop("Resume worker identity mismatch");
      }
      priorEvidence = JSON.stringify(resume.value.priorEvidence);
      integratedCommitSha = resume.value.integratedCommitSha;
      const review = yield* reviewRound(resume.value.integratedCommitSha, [resume.value.worker.threadId], priorEvidence, 0, p.reviewer.seat);
      if (review.decision === "close") return yield* closeAndPush(resume.value.integratedCommitSha, review.decision, review.approved, review.blocking);
      pendingTasks = review.nextTasks;
      round = 1;
    }

    const roundLimit = p.mode === "smoke" ? (p.smokeScript?.maxRounds ?? p.maxRounds ?? 3) : p.maxRounds;

    while (true) {
      if (roundLimit !== undefined && round >= roundLimit) {
        yield* publishState(`max-rounds-${round}`, "paused-max-rounds", {
          holdReason: `Reached maxRounds=${roundLimit} without closure`,
          holdNeedsUser: true,
        });
        return yield* step("finish/max-rounds", {
          returns: Schema.Struct({ completed: Schema.Boolean, reason: Schema.String, round: Schema.Number, integratedCommitSha: Schema.optional(Schema.String) }),
        }, Effect.succeed({
          completed: false,
          reason: `Reached maxRounds=${roundLimit}`,
          round,
          ...(integratedCommitSha ? { integratedCommitSha } : {}),
        }));
      }

      if (round > 0 && round % 3 === 0) {
        const checkpointWait = `round-checkpoint/${round}`;
        yield* publishState(`checkpoint-${round}`, "paused-round-checkpoint", {
          pendingWait: {
            waitName: checkpointWait,
            kind: "round-checkpoint",
            requestKey: `${run.id}/${checkpointWait}`,
            createdAt: new Date().toISOString(),
          },
          holdReason: `Long-loop checkpoint at round ${round} requires proceed approval`,
          holdNeedsUser: true,
        });
        const checkpoint = yield* wait(checkpointWait, {
          returns: Schema.Struct({ proceed: Schema.Boolean, note: Schema.optional(Schema.String) }),
          timeout: ISSUE_TIMEOUT,
        });
        if (Option.isNone(checkpoint) || checkpoint.value.proceed !== true) return yield* stop("Round checkpoint denied");
      }

      currentPlan = undefined;
      workerOutcomes = undefined;
      verifiedWorkerCommits = undefined;
      integratedCommitSha = undefined;

      yield* verifySeat(`leader/${round}`, leaderSeat, p.leader.threadId, p.leader.worktree);
      yield* requireAvailable(`leader/${round}`, leaderSeat, p.leader.threadId, p.leader.worktree);

      if (round === 0) {
        yield* verifySeat(`advisor-initial/${round}`, p.advisor.seat, p.advisor.threadId, p.advisor.worktree);
        yield* requireAvailable(`advisor-initial/${round}`, p.advisor.seat, p.advisor.threadId, p.advisor.worktree);
        yield* publishState(`pre-advisor-initial-${round}`, "advisor-initial");
        const advice = yield* agentCall(`advisor-initial/${round}`, p.advisor.seat, p.advisor.threadId, [
          "You are the Advisor. Advisory only: no dispatch, no edits, no science pass.",
          `Task ${p.taskId}; issue #${p.issueKey}. Identify missing evidence and independent slices.`,
        ].join("\n"), "30 minutes");
        if (advice.outcome !== "done") return yield* stop(`Initial advisor failed: ${advice.reason}`);
        initialAdvice = String(advice.value);
        yield* store.entry(storeKey(`advice/initial/${round}`), Schema.String).set(initialAdvice);
        const readback = yield* step(`advice-readback/${round}`, {
          returns: Schema.Struct({ ok: Schema.Boolean, text: Schema.String }),
        }, Effect.gen(function* () {
          const stored = yield* store.entry(storeKey(`advice/initial/${round}`), Schema.String).get;
          const text = Option.isNone(stored) ? "" : stored.value;
          return { ok: text === initialAdvice && text !== "", text };
        }));
        if (!readback.ok) return yield* stop("Initial advisor readback failed");
      }

      const issueContext = yield* issueRead(`plan/${round}`);
      const roster = activeRoster.map((w) => `${w.seat}:${w.threadId}:${w.worktree}`).join("\n");
      yield* publishState(`pre-leader-plan-${round}`, "leader-plan");
      const planReply = yield* agentCall(`leader-plan/${round}`, leaderSeat, p.leader.threadId, [
        "You are the Active Leader. Return only JSON.",
        '{"leaderSeat":"neonHigh|solXhigh|solApiXhigh","workers":[{"seat":"lunaMax|lunaApiMax|hydrogenHigh|deepseekFlashHigh","threadId":"...","worktree":"/absolute/path","brief":"seven-field brief"}],"concurrency":1,"reviewSeat":"<different model>"}',
        `Task ${p.taskId}; issue #${p.issueKey}; round ${round + 1}.`,
        `Roster:\n${roster}`,
        `Issue detail: state=${issueContext.state}; key=#${p.issueKey}; scope=${p.issueScope}`,
        `Pending tasks: ${JSON.stringify(pendingTasks)}`,
        initialAdvice === "" ? "" : `Initial advisor: ${initialAdvice}`,
      ].join("\n"), "30 minutes");
      if (planReply.outcome !== "done") return yield* stop(`Leader plan failed: ${planReply.reason}`);
      let planRaw: unknown;
      try {
        planRaw = extractJson(String(planReply.value));
      } catch (error) {
        return yield* stop(`Leader plan invalid JSON: ${String(error)}`);
      }
      const plan = validateRoundPlan(planRaw, SEAT_IDS, { paidRunEnabled: p.paidRun && allowance > 0 });
      if (!plan.ok || plan.value === undefined) return yield* stop(`Round plan rejected: ${plan.error}`);
      if (plan.value.leaderSeat !== leaderSeat) return yield* stop("Plan leader differs from verified leader");

      const resolvedWorkers = [];
      for (const [index, worker] of plan.value.workers.entries()) {
        const rosterWorker = activeRoster.find((w) => w.threadId === worker.threadId);
        if (rosterWorker === undefined || rosterWorker.seat !== worker.seat || rosterWorker.worktree !== worker.worktree) {
          return yield* stop("Plan worker is not in roster");
        }
        resolvedWorkers.push({ ...worker });
      }
      currentPlan = {
        leaderSeat: plan.value.leaderSeat,
        workers: resolvedWorkers,
        concurrency: plan.value.concurrency,
        reviewSeat: plan.value.reviewSeat,
      };
      yield* store.entry(storeKey(`plan/${round}`), Schema.String).set(JSON.stringify(currentPlan));

      for (const [index, worker] of currentPlan.workers.entries()) {
        yield* verifySeat(`worker/${round}/${index}`, worker.seat, worker.threadId, worker.worktree);
        yield* requireAvailable(`worker/${round}/${index}`, worker.seat, worker.threadId, worker.worktree);
      }

      yield* publishState(`workers-running-${round}`, "workers-running");
      const calls = yield* Effect.forEach(currentPlan.workers, (worker, index) =>
        Effect.gen(function* () {
          const reply = yield* agentCall(`worker/${round}/${index}`, worker.seat, worker.threadId, worker.brief, WORKER_TIMEOUT);
          return { worker, index, reply };
        }), { concurrency: currentPlan.concurrency });

      workerOutcomes = calls.map((item) => ({
        seat: item.worker.seat,
        threadId: item.worker.threadId,
        outcome: item.reply.outcome,
        ...(item.reply.outcome === "failed" ? { reason: String(item.reply.reason) } : {}),
        ...(item.reply.outcome === "done" ? { selfReportedSummary: String(item.reply.value).slice(0, 500) } : {}),
      }));

      for (const item of calls) {
        if (item.reply.outcome === "done" && (item.reply.thread?.threadId ?? "") === item.worker.threadId) continue;
        const reason = item.reply.outcome === "failed" ? String(item.reply.reason) : "worker thread changed";
        if (looksLikeQuota(reason)) {
          const gateLabel = `recovery/${round}/${item.index}/${item.worker.threadId}`;
          yield* publishState(`wait-recovery-${round}-${item.index}`, "paused-worker-recovery", {
            pendingWait: {
              waitName: gateLabel,
              kind: "recovery",
              expectedSeat: item.worker.seat,
              expectedThreadId: item.worker.threadId,
              expectedWorktree: item.worker.worktree,
              requestKey: `${run.id}/${gateLabel}`,
              createdAt: new Date().toISOString(),
            },
            holdReason: `Worker ${item.worker.seat} hit quota (${reason}); awaiting recovery seat configure & readback`,
            holdNeedsUser: false,
          });
          const recovery = yield* wait(gateLabel, { returns: RecoverySchema, timeout: ISSUE_TIMEOUT });
          if (Option.isNone(recovery)) return yield* stop("Worker recovery gate expired");
          const checked = validateQuotaEvidence(recovery.value.preflight);
          if (!checked.ok || recovery.value.preflight.status !== "available") return yield* stop("Recovery evidence is not available");
          if (!isWorkerSeat(recovery.value.preflight.seatId)) return yield* stop("Recovery seat is not an allowed worker seat");
          if (recovery.value.preflight.seatId === item.worker.seat) return yield* stop("Recovery must name a different worker seat");
          if (isApiSeat(recovery.value.preflight.seatId) && (!p.paidRun || allowance < 1)) return yield* stop("API recovery seat requires paid run and allowance");
          const verify = verifyThreadEvent(recovery.value.verification, {
            seatId: recovery.value.preflight.seatId as never,
            threadId: item.worker.threadId,
            worktree: item.worker.worktree,
          });
          if (!verify.ok) return yield* stop(`Recovery verification failed: ${verify.error}`);
          const recoveryFresh = yield* step(`recovery-freshness/${round}/${item.index}/${item.worker.threadId}`, {
            returns: Schema.Struct({ fresh: Schema.Boolean, reason: Schema.optional(Schema.String) }),
          }, Effect.sync(() => freshnessDecision(recovery.value.preflight.observedAt, new Date().toISOString(), FRESH_MINUTES)));
          if (!recoveryFresh.fresh) return yield* stop(`Recovery evidence is stale: ${recoveryFresh.reason}`);
          if (recovery.value.snoozed === true) {
            const unsnoozeGate = `unsnooze/${round}/${item.index}/${item.worker.threadId}`;
            yield* publishState(`wait-unsnooze-${round}-${item.index}`, "paused-unsnooze", {
              pendingWait: {
                waitName: unsnoozeGate,
                kind: "unsnooze",
                expectedThreadId: item.worker.threadId,
                requestKey: `${run.id}/${unsnoozeGate}`,
                createdAt: new Date().toISOString(),
              },
              holdReason: `Thread ${item.worker.threadId} is snoozed; awaiting authorized unsnooze receipt`,
              holdNeedsUser: true,
            });
            const unsnooze = yield* wait(unsnoozeGate, {
              returns: Schema.Struct({ threadId: Schema.String, action: Schema.String, authorized: Schema.Boolean, verified: Schema.Boolean, observedAt: Schema.String, source: Schema.String }),
              timeout: ISSUE_TIMEOUT,
            });
            if (Option.isNone(unsnooze) || !validateUnsnoozeReceipt(unsnooze.value, item.worker.threadId).ok) {
              return yield* stop("Unsnooze receipt rejected");
            }
          }
          const retry = yield* agentCall(`worker-recovery/${round}/${item.index}/${item.worker.threadId}`, recovery.value.preflight.seatId, item.worker.threadId, item.worker.brief, WORKER_TIMEOUT);
          if (retry.outcome !== "done" || (retry.thread?.threadId ?? "") !== item.worker.threadId) return yield* stop("Worker recovery retry failed");
          const rosterEntry = activeRoster.find((worker) => worker.threadId === item.worker.threadId);
          if (rosterEntry === undefined) return yield* stop("Recovery thread missing from roster");
          rosterEntry.seat = recovery.value.preflight.seatId;
          const plannedEntry = currentPlan.workers.find((worker) => worker.threadId === item.worker.threadId);
          if (plannedEntry !== undefined) plannedEntry.seat = recovery.value.preflight.seatId;
          continue;
        }
        const failGate = `failure-evidence/${round}/${item.index}/${item.worker.threadId}`;
        yield* publishState(`wait-fail-${round}-${item.index}`, "paused-worker-failure", {
          pendingWait: {
            waitName: failGate,
            kind: "failure-evidence",
            expectedSeat: item.worker.seat,
            expectedThreadId: item.worker.threadId,
            expectedWorktree: item.worker.worktree,
            requestKey: `${run.id}/${failGate}`,
            createdAt: new Date().toISOString(),
          },
          holdReason: `Worker ${item.worker.threadId} failed (${reason}); awaiting failure-evidence`,
          holdNeedsUser: true,
        });
        const evidence = yield* wait(failGate, { returns: FailureEvidence, timeout: "1 hour" });
        if (Option.isNone(evidence) || evidence.value.threadId !== item.worker.threadId
          || typeof evidence.value.source !== "string" || evidence.value.source.trim() === ""
          || evidence.value.resolved !== true) {
          return yield* stop(`Generic worker failure HOLD (raw source required): ${reason}`);
        }
        const retry = yield* agentCall(`worker-retry/${round}/${item.index}/${item.worker.threadId}`, item.worker.seat, item.worker.threadId, item.worker.brief, WORKER_TIMEOUT);
        if (retry.outcome !== "done" || (retry.thread?.threadId ?? "") !== item.worker.threadId) {
          return yield* stop(`Generic worker retry did not validate: ${retry.outcome === "failed" ? retry.reason : "thread changed"}`);
        }
      }

      // Structured worker evidence verification (real git + real tests, never model self-report)
      const plannedForRound = activeRoster.filter((worker) => currentPlan!.workers.some((planned) => planned.threadId === worker.threadId));
      let verifiedWorkersPayload: { workers: { threadId: string; commitSha: string }[] } | undefined;
      for (let attempt = 0; attempt <= MAX_HOLD_RETRIES; attempt++) {
        const waitName = attempt === 0 ? `worker-evidence/${round}` : `worker-evidence/${round}/retry/${attempt}`;
        yield* publishState(`wait-${waitName}`, "worker-evidence", {
          pendingWait: {
            waitName,
            kind: "worker-evidence",
            requestKey: `${run.id}/${waitName}`,
            createdAt: new Date().toISOString(),
          },
        });
        const evidence = yield* wait(waitName, { returns: VerifiedWorkerEvidenceSchema, timeout: WORKER_TIMEOUT });
        if (Option.isNone(evidence)) return yield* stop("Worker evidence expired");
        const evidenceCheck = validateVerifiedWorkerEvidence(evidence.value, {
          runId: run.id,
          round,
          baseSha: currentBaseSha,
          workers: plannedForRound,
        });
        if (evidenceCheck.ok) {
          verifiedWorkersPayload = {
            workers: evidence.value.workers.map((w) => ({ threadId: w.threadId, commitSha: w.commitSha })),
          };
          break;
        }
        if (!evidenceCheck.hold || attempt >= MAX_HOLD_RETRIES) {
          return yield* stop(`Worker evidence rejected: ${evidenceCheck.error}`);
        }
        const holdWait = `hold/worker-evidence/${round}/${attempt + 1}`;
        yield* publishState(`hold-worker-evidence-${round}-${attempt + 1}`, "paused-hold", {
          pendingWait: {
            waitName: holdWait,
            kind: "hold",
            requestKey: `${run.id}/${holdWait}`,
            createdAt: new Date().toISOString(),
          },
          holdReason: evidenceCheck.holdReason ?? evidenceCheck.error ?? "worker evidence hold",
          holdNeedsUser: true,
        });
        const resolution = yield* wait(holdWait, { returns: HoldResolutionSchema, timeout: ISSUE_TIMEOUT });
        if (Option.isNone(resolution) || resolution.value.authorized !== true || resolution.value.action !== "retry") {
          const abortReason = Option.isNone(resolution) ? "expired" : resolution.value.reason;
          return yield* stop(`Worker evidence hold aborted: ${abortReason}`);
        }
      }
      if (!verifiedWorkersPayload) return yield* stop("Worker evidence was not verified");
      verifiedWorkerCommits = verifiedWorkersPayload.workers;

      // Isolated integration + real integration tests
      let verifiedIntegrationCommit: string | undefined;
      for (let attempt = 0; attempt <= MAX_HOLD_RETRIES; attempt++) {
        const waitName = attempt === 0 ? `integration/${round}` : `integration/${round}/retry/${attempt}`;
        yield* publishState(`wait-${waitName}`, "integration", {
          pendingWait: {
            waitName,
            kind: "integration",
            requestKey: `${run.id}/${waitName}`,
            createdAt: new Date().toISOString(),
          },
        });
        const integration = yield* wait(waitName, { returns: VerifiedIntegrationSchema, timeout: GATE_TIMEOUT });
        if (Option.isNone(integration)) return yield* stop("Integration commit missing");
        const intCheck = validateIntegrationEvidence(integration.value, {
          runId: run.id,
          round,
          branch: p.branch,
          baseSha: currentBaseSha,
          workerCommits: verifiedWorkerCommits,
        });
        if (intCheck.ok) {
          verifiedIntegrationCommit = integration.value.commitSha;
          break;
        }
        if (!intCheck.hold || attempt >= MAX_HOLD_RETRIES) {
          return yield* stop(`Integration rejected: ${intCheck.error}`);
        }
        const holdWait = `hold/integration/${round}/${attempt + 1}`;
        yield* publishState(`hold-integration-${round}-${attempt + 1}`, "paused-hold", {
          pendingWait: {
            waitName: holdWait,
            kind: "hold",
            requestKey: `${run.id}/${holdWait}`,
            createdAt: new Date().toISOString(),
          },
          holdReason: intCheck.holdReason ?? intCheck.error ?? "integration hold",
          holdNeedsUser: true,
        });
        const resolution = yield* wait(holdWait, { returns: HoldResolutionSchema, timeout: ISSUE_TIMEOUT });
        if (Option.isNone(resolution) || resolution.value.authorized !== true || resolution.value.action !== "retry") {
          const abortReason = Option.isNone(resolution) ? "expired" : resolution.value.reason;
          return yield* stop(`Integration hold aborted: ${abortReason}`);
        }
      }
      if (!verifiedIntegrationCommit) return yield* stop("Integration commit was not verified");
      integratedCommitSha = verifiedIntegrationCommit;

      const review = yield* reviewRound(
        verifiedIntegrationCommit,
        currentPlan.workers.map((w) => w.threadId),
        priorEvidence,
        round,
        currentPlan.reviewSeat,
      );
      if (review.decision === "close") {
        if (!review.approved || review.blocking) return yield* stop("Leader close is invalid: review not approved or P0/P1 remains");
        return yield* closeAndPush(verifiedIntegrationCommit, review.decision, review.approved, review.blocking);
      }
      pendingTasks = review.nextTasks;
      priorEvidence = JSON.stringify({ round, review: review.reviewRaw, nextTasks: pendingTasks });
      currentBaseSha = verifiedIntegrationCommit;
      round += 1;
    }
  }),
);
