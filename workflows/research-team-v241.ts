// Manual-only V2.4.1 general five-seat team loop. Generalizes V22 rounds and V23
// replay/paid safety; no #34 hardcoding, no triggers, no hidden endpoints.
const { workflow, step, wait, sleep, store, stop, within, agent, issues } = T3;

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
  validateIssueState,
  validateRepoState,
  validateReviewEvidence,
  validateWorkerEvidence,
} from "./team-loop.ts";
import {
  isWorkerSeat,
  latestEvidenceFor,
  looksLikeQuota,
  preflightDecision,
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

const VerifySchema = Schema.Struct({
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
const QuotaSchema = Schema.Struct({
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
const PushReceipt = Schema.Struct({ pushed: Schema.Boolean, branch: Schema.String, commitSha: Schema.String, remoteSha: Schema.String, force: Schema.Boolean });
const CommentReceipt = Schema.Struct({ posted: Schema.Boolean, marker: Schema.String, commentId: Schema.String, url: Schema.String });
const RecoverySchema = Schema.Struct({
  preflight: QuotaSchema,
  verification: VerifySchema,
  snoozed: Schema.optional(Schema.Boolean),
});
const FailureEvidence = Schema.Struct({ threadId: Schema.String, source: Schema.String, activity: Schema.String, resolved: Schema.Boolean });

const GATE_TIMEOUT = "30 minutes";
const WORKER_TIMEOUT = "2 hours";
const ISSUE_TIMEOUT = "14 days";
const FRESH_MINUTES = 60;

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
  "betabattery-team-v241",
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
      preflight: Schema.Array(QuotaSchema),
      paidRun: Schema.Boolean,
      paidCallAllowance: Schema.Number,
      priorConsumedPaidCalls: Schema.Number,
      previousRunId: Schema.optional(Schema.String),
      resume: Schema.optional(ResumeSchema),
      dryRun: Schema.Boolean,
    }),
    concurrency: 1,
    resumeAfter: [],
  },
  Effect.fn(function* (p, run) {
    const storeKey = (suffix: string) => `betabattery/team-v241/${run.id}/${suffix}`;
    const address = { projectId: p.issueProjectId, tracker: p.issueTracker, host: p.issueHost, scope: p.issueScope, key: p.issueKey };
    const allowance = p.paidCallAllowance;
    const initialPaidUsed = p.mode === "resume-review" ? p.priorConsumedPaidCalls : 0;
    const leaderSeat = p.leader.seat;
    const unwrapStore = (value: unknown): string | undefined => {
      if (value && typeof value === "object" && "_tag" in (value as Record<string, unknown>)) {
        const option = value as { _tag?: string; value?: unknown };
        return option._tag === "Some" && typeof option.value === "string" ? option.value : undefined;
      }
      return typeof value === "string" ? value : undefined;
    };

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
      if (!checks.ok) return yield* stop(`V2.4 fixture failed: ${checks.detail}`);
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

    if (p.mode !== "normal" && p.mode !== "resume-review") return yield* stop("mode must be normal, resume-review or fixture");
    if (p.paidRun && (!Number.isInteger(allowance) || allowance < 1)) return yield* stop("paidRun requires a bounded paidCallAllowance");
    if (isApiSeat(leaderSeat) && !p.paidRun) return yield* stop("API leader requires paidRun and allowance");
    if (isApiSeat(p.advisor.seat) && !p.paidRun) return yield* stop("API advisor requires paidRun and allowance");

    const verifySeat = function* (label: string, seat: string, threadId: string, worktree: string) {
      const event = yield* wait(`verify/${label}`, { returns: VerifySchema, timeout: GATE_TIMEOUT });
      if (Option.isNone(event)) return yield* stop(`Verification gate expired: ${label}`);
      const check = verifyThreadEvent(event.value, { seatId: seat as never, threadId, worktree });
      if (!check.ok) return yield* stop(`Verification failed at ${label}: ${check.error}`);
      if (isApiSeat(seat) && (!p.paidRun || allowance < 1)) return yield* stop(`API seat ${seat} requires paid run`);
      return event.value;
    };
    const requireAvailable = function* (label: string, seat: string, threadId: string, worktree: string) {
      for (let attempt = 0; attempt < 2; attempt++) {
        const suffix = attempt === 0 ? label : `${label}/refresh/${attempt}`;
        const event = yield* wait(`preflight/${suffix}`, { returns: QuotaSchema, timeout: GATE_TIMEOUT });
        if (Option.isNone(event)) return yield* stop(`Quota preflight expired: ${suffix}`);
        let current = event.value;
        if (current.status !== "available") {
          const parked = yield* wait(`preflight/${suffix}/park`, { returns: QuotaSchema, timeout: ISSUE_TIMEOUT });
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
          yield* store.entry(key, Schema.String).set(JSON.stringify({ observedAt: current.observedAt, status: current.status, rawError: current.rawError }));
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
      yield* reservePaid(name, seat);
      return yield* callAgent(name, threadId, brief, timeout);
    };
    const issueRead = function* (label: string) {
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
      const key = `betabattery/team-v241/issue-${p.issueKey}/${kind}/1`;
      const marker = `<!-- t3-team-v241:issue-${p.issueKey}:${kind}:1 -->`;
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
      const receipt = yield* wait(`issue-comment-receipt/${kind}`, { returns: CommentReceipt, timeout: ISSUE_TIMEOUT });
      if (Option.isNone(receipt)) return yield* stop(`Comment receipt expired: ${kind}`);
      if (receipt.value.posted !== true || receipt.value.marker !== marker) return yield* stop(`Comment receipt rejected: ${kind}`);
      yield* store.entry(key, Schema.String).set(receipt.value.commentId);
      return receipt.value.commentId;
    };

    const reviewRound = function* (reviewedCommit: string, workerThreadIds: string[], priorEvidence: string, round: number, reviewSeat: string) {
      if (reviewSeat !== p.reviewer.seat) return yield* stop(`Reviewer seat ${p.reviewer.seat} does not match leader plan ${reviewSeat}`);
      const reviewerCheck = reviewerAllowed(p.reviewer.seat, leaderSeat);
      if (!reviewerCheck.ok) return yield* stop(`Reviewer rejected: ${reviewerCheck.error}`);
      if (p.reviewer.threadId === p.leader.threadId || p.reviewer.threadId === p.advisor.threadId || workerThreadIds.includes(p.reviewer.threadId)) {
        return yield* stop("Reviewer must use a separate thread");
      }
      if ([p.leader.worktree, p.advisor.worktree, ...activeRoster.filter((w) => workerThreadIds.includes(w.threadId)).map((w) => w.worktree)].includes(p.reviewer.worktree)) {
        return yield* stop("Reviewer worktree must be distinct");
      }
      yield* verifySeat(`reviewer/${round}`, p.reviewer.seat, p.reviewer.threadId, p.reviewer.worktree);
      yield* requireAvailable(`reviewer/${round}`, p.reviewer.seat, p.reviewer.threadId, p.reviewer.worktree);
      const reviewReply = yield* agentCall(`review/${round}`, p.reviewer.seat, p.reviewer.threadId, [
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
      yield* commentOnce(`review-evidence-${round}`, [
        `<!-- t3-team-v241:issue-${p.issueKey}:review-evidence-${round}:1 -->`,
        `Review at \`${reviewedCommit}\`: verdict=\`${String(rr.verdict)}\`; blocking=${blocking}.`,
        "```json", JSON.stringify(reviewRaw, null, 2), "```",
      ].join("\n"));

      yield* verifySeat(`advisor-review/${round}`, p.advisor.seat, p.advisor.threadId, p.advisor.worktree);
      yield* requireAvailable(`advisor-review/${round}`, p.advisor.seat, p.advisor.threadId, p.advisor.worktree);
      const advice = yield* agentCall(`advisor-review/${round}`, p.advisor.seat, p.advisor.threadId, [
        "You are the Advisor. Do not dispatch, edit, or claim science passed.",
        `Task ${p.taskId}; issue #${p.issueKey}; reviewed SHA ${reviewedCommit}.`,
        `Prior evidence: ${priorEvidence}`,
        `Review: ${JSON.stringify(reviewRaw)}; blocking=${blocking}.`,
        "Give the Leader the smallest targeted fix or say no further work.",
      ].join("\n"), "30 minutes");
      if (advice.outcome !== "done") return yield* stop(`Advisor failed: ${advice.reason}`);
      if ((advice.thread?.threadId ?? "") !== p.advisor.threadId) return yield* stop("Advisor thread changed");

      yield* verifySeat(`leader-decision/${round}`, leaderSeat, p.leader.threadId, p.leader.worktree);
      yield* requireAvailable(`leader-decision/${round}`, leaderSeat, p.leader.threadId, p.leader.worktree);
      const decisionReply = yield* agentCall(`leader-decision/${round}`, leaderSeat, p.leader.threadId, [
        "You are the Active Leader. Decide from evidence, review and advisor note.",
        `Task ${p.taskId}; issue #${p.issueKey}; reviewed SHA ${reviewedCommit}.`,
        `Prior evidence: ${priorEvidence}`,
        `Advisor: ${String(advice.value)}`, `Review: ${JSON.stringify(reviewRaw)}`, `Blocking: ${blocking}.`,
        'Return only JSON: {"decision":"continue|close","nextTasks":["..."]}',
        "If the reviewed test meets acceptance, recommend close and request authorization; the issue is open and closure happens only after approval. Otherwise continue with concrete nextTasks. Never close it yourself. Judge the bounded test, not a science result.",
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
      yield* store.entry(storeKey(`nextTasks/${round}`), Schema.String).set(JSON.stringify(nextTasks));
      return { decision: String(decision.decision), nextTasks, blocking, approved, reviewRaw };
    };

    const closeAndPush = function* (reviewedCommit: string, decision: string, approved: boolean, blocking: boolean) {
      if (decision !== "close" || !approved || blocking) return yield* stop("Closure requires close + approve + no P0/P1");
      const auth = yield* wait("closure-authorization", {
        returns: Schema.Struct({ authorized: Schema.Boolean, issueKey: Schema.String, commitSha: Schema.String, branch: Schema.String }),
        timeout: ISSUE_TIMEOUT,
      });
      if (Option.isNone(auth) || auth.value.authorized !== true) return yield* stop("Closure authorization expired or denied");
      if (auth.value.issueKey !== p.issueKey || auth.value.commitSha !== reviewedCommit || auth.value.branch !== p.branch) {
        return yield* stop("Closure authorization identity/commit/branch mismatch");
      }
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
        if (before.closedState === undefined) {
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
        `<!-- t3-team-v241:issue-${p.issueKey}:closure:1 -->`,
        `Issue #${p.issueKey} closed at reviewed commit \`${reviewedCommit}\` after approve/no P0-P1 and explicit authorization.`,
      ].join("\n"));
      const request = finalPushRequest({ branch: p.branch, commitSha: reviewedCommit, taskId: p.taskId });
      yield* store.entry(storeKey("push-key"), Schema.String).set(request.key);
      const push = yield* wait("push-receipt", { returns: PushReceipt, timeout: ISSUE_TIMEOUT });
      if (Option.isNone(push)) return yield* stop("Push receipt expired");
      if (push.value.pushed !== true || push.value.force !== false || push.value.branch !== p.branch
        || push.value.commitSha !== reviewedCommit || push.value.remoteSha !== reviewedCommit) {
        return yield* stop("Push receipt does not verify exact non-force remote commit");
      }
      return yield* step("finish", {
        returns: Schema.Struct({ taskId: Schema.String, commitSha: Schema.String, pushKey: Schema.String, force: Schema.Boolean }),
      }, Effect.succeed({ taskId: p.taskId, commitSha: reviewedCommit, pushKey: request.key, force: false }));
    };

    let activeRoster = p.workers.map((worker) => ({ ...worker }));
    let pendingTasks: string[] = [];
    let round = 0;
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
      const lockKey = `betabattery/team-v241/resume-lock/${p.taskId}/${p.previousRunId}/${resume.value.integratedCommitSha}`;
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
      const review = yield* reviewRound(resume.value.integratedCommitSha, [resume.value.worker.threadId], priorEvidence, 0, p.reviewer.seat);
      if (review.decision === "close") return yield* closeAndPush(resume.value.integratedCommitSha, review.decision, review.approved, review.blocking);
      pendingTasks = review.nextTasks;
      round = 1;
    }

    while (true) {
      if (round > 0 && round % 3 === 0) {
        const checkpoint = yield* wait(`round-checkpoint/${round}`, {
          returns: Schema.Struct({ proceed: Schema.Boolean, note: Schema.optional(Schema.String) }),
          timeout: ISSUE_TIMEOUT,
        });
        if (Option.isNone(checkpoint) || checkpoint.value.proceed !== true) return yield* stop("Round checkpoint denied");
      }
      yield* verifySeat(`leader/${round}`, leaderSeat, p.leader.threadId, p.leader.worktree);
      yield* requireAvailable(`leader/${round}`, leaderSeat, p.leader.threadId, p.leader.worktree);
      if (round === 0) {
        yield* verifySeat(`advisor-initial/${round}`, p.advisor.seat, p.advisor.threadId, p.advisor.worktree);
        yield* requireAvailable(`advisor-initial/${round}`, p.advisor.seat, p.advisor.threadId, p.advisor.worktree);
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
      for (const [index, worker] of plan.value.workers.entries()) {
        const rosterWorker = activeRoster.find((w) => w.threadId === worker.threadId);
        if (rosterWorker === undefined || rosterWorker.seat !== worker.seat || rosterWorker.worktree !== worker.worktree) {
          return yield* stop("Plan worker is not in roster");
        }
        yield* verifySeat(`worker/${round}/${index}`, worker.seat, worker.threadId, worker.worktree);
        yield* requireAvailable(`worker/${round}/${index}`, worker.seat, worker.threadId, worker.worktree);
      }
      const calls = yield* Effect.forEach(plan.value.workers, (worker, index) =>
        Effect.gen(function* () {
          const reply = yield* agentCall(`worker/${round}/${index}`, worker.seat, worker.threadId, worker.brief, WORKER_TIMEOUT);
          return { worker, index, reply };
        }), { concurrency: plan.value.concurrency });
      for (const item of calls) {
        if (item.reply.outcome === "done" && (item.reply.thread?.threadId ?? "") === item.worker.threadId) continue;
        const reason = item.reply.outcome === "failed" ? String(item.reply.reason) : "worker thread changed";
        if (looksLikeQuota(reason)) {
          const gateLabel = `recovery/${round}/${item.index}/${item.worker.threadId}`;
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
            const unsnooze = yield* wait(`unsnooze/${round}/${item.index}/${item.worker.threadId}`, {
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
          continue;
        }
        const evidence = yield* wait(`failure-evidence/${round}/${item.index}/${item.worker.threadId}`, { returns: FailureEvidence, timeout: "1 hour" });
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
      const evidence = yield* wait(`worker-evidence/${round}`, {
        returns: Schema.Struct({ workers: Schema.Array(Schema.Struct({
          seat: Schema.String, threadId: Schema.String, worktree: Schema.String, commitSha: Schema.String,
          tests: Schema.Array(Schema.Struct({ command: Schema.String, exitCode: Schema.Number })),
          changedFiles: Schema.Array(Schema.String), note: Schema.optional(Schema.String),
        })) }),
        timeout: WORKER_TIMEOUT,
      });
      if (Option.isNone(evidence)) return yield* stop("Worker evidence expired");
      const evidenceCheck = validateWorkerEvidence(evidence.value, activeRoster.filter((worker) => plan.value.workers.some((planned) => planned.threadId === worker.threadId)));
      if (!evidenceCheck.ok) return yield* stop(`Worker evidence rejected: ${evidenceCheck.error}`);
      const integration = yield* wait(`integration/${round}`, { returns: Schema.Struct({ commitSha: Schema.String }), timeout: GATE_TIMEOUT });
      if (Option.isNone(integration) || !/^[0-9a-f]{40}$/.test(integration.value.commitSha)) return yield* stop("Integration commit missing");
      const review = yield* reviewRound(integration.value.commitSha, plan.value.workers.map((w) => w.threadId), priorEvidence, round, plan.value.reviewSeat);
      if (review.decision === "close") {
        if (!review.approved || review.blocking) return yield* stop("Leader close is invalid: review not approved or P0/P1 remains");
        return yield* closeAndPush(integration.value.commitSha, review.decision, review.approved, review.blocking);
      }
      pendingTasks = review.nextTasks;
      priorEvidence = JSON.stringify({ round, review: review.reviewRaw, nextTasks: pendingTasks });
      round += 1;
    }
  }),
);
