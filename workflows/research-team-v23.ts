// Manual-only V2.3: replay-safe freshness, atomic paid reservations, and a
// bounded #34 resume-at-review path. No triggers, no hidden endpoints.
const { workflow, step, wait, sleep, store, stop, within, agent, issues } = T3;

import {
  SEAT_IDS,
  identifySeat,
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
  availableLeader,
  bothLeaderCandidatesBlocked,
  earliestVerifiedReset,
  isFresh,
  isWorkerSeat,
  looksLikeQuota,
  preflightDecision,
  validateQuotaEvidence,
} from "./quota-evidence.ts";
import { validateExternalClosureReceipt } from "./finalize-policy.ts";
import {
  closureAllowed,
  freshnessDecision,
  paidStateMalformed,
  parsePaidState,
  reservePaidState,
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
  priorEvidence: Schema.optional(Schema.Struct({
    advisorInitial: Schema.String,
    leaderPlan: Schema.String,
    workerResult: Schema.String,
  })),
  provenanceSource: Schema.String,
  provenanceCheckedAt: Schema.String,
});
const CommentSchema = Schema.Struct({ ok: Schema.Boolean, error: Schema.optional(Schema.String) });
const CommentReceiptSchema = Schema.Struct({ posted: Schema.Boolean, marker: Schema.String, commentId: Schema.String, url: Schema.String });
const ExternalClosureSchema = Schema.Struct({
  closed: Schema.Boolean,
  issueKey: Schema.String,
  commitSha: Schema.String,
  closedBy: Schema.String,
  closedAt: Schema.String,
  url: Schema.optional(Schema.String),
  source: Schema.String,
});
const PushReceiptSchema = Schema.Struct({ pushed: Schema.Boolean, branch: Schema.String, commitSha: Schema.String, remoteSha: Schema.String, force: Schema.Boolean });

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
function issueAddress(p: { issueProjectId: string; issueTracker: string; issueHost: string; issueScope: string; issueKey: string }) {
  return { projectId: p.issueProjectId, tracker: p.issueTracker, host: p.issueHost, scope: p.issueScope, key: p.issueKey };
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
  "betabattery-team-v23",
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
      maxRounds: Schema.optional(Schema.Number),
      dryRun: Schema.Boolean,
    }),
    concurrency: 1,
    resumeAfter: [],
  },
  Effect.fn(function* (p, run) {
    const storeKey = (suffix: string) => `betabattery/team-v23/${run.id}/${suffix}`;
    const unwrapStore = (value: unknown): string | undefined => {
      if (value && typeof value === "object" && "_tag" in (value as Record<string, unknown>)) {
        const option = value as { _tag?: string; value?: unknown };
        return option._tag === "Some" && typeof option.value === "string" ? option.value : undefined;
      }
      return typeof value === "string" ? value : undefined;
    };
    const address = issueAddress(p);
    const allowance = p.paidCallAllowance;
    const KNOWN_34 = {
      priorRunId: "2f2909b440de32c0ff21ebb7789a7e8b",
      commit: "b03e0750eb20595732faa404fb6765a4aed12176",
      consumedPaidCalls: 3,
      projectId: "29c182c4-e92e-45d4-b010-6ba96e5d64ed",
      scope: "Dianzhuanshaokao/BetaBattery",
      tracker: "github",
      host: "github.com",
      branch: "feat/t3-team-workflow",
    };
    const initialPaidUsed = (p.mode === "resume-review" || p.mode === "runtime-test") ? p.priorConsumedPaidCalls : 0;

    if (p.dryRun) {
      const checks = yield* step("dry/policy", {
        returns: Schema.Struct({ ok: Schema.Boolean, detail: Schema.String }),
      }, Effect.sync(() => {
        const accepted = freshnessDecision("2026-12-11T10:00:00Z", "2026-12-11T10:30:00Z", 60);
        const stale = freshnessDecision("2026-12-11T10:00:00Z", "2026-12-11T12:30:00Z", 60);
        const one = reservePaidState(undefined, "advisor-review/0", 5, 3);
        const dup = reservePaidState(one.stateJson, "advisor-review/0", 5, 3);
        const two = reservePaidState(dup.stateJson, "leader-decision/0", 5, 3);
        const three = reservePaidState(two.stateJson, "extra/0", 5, 3);
        const provenance = {
          priorWorkflow: "betabattery-team-v22",
          integratedCommitSha: "b03e0750eb20595732faa404fb6765a4aed12176",
          worker: { seat: "lunaApiMax", threadId: "w", worktree: "/w", commitSha: "b03e0750eb20595732faa404fb6765a4aed12176" },
          leaderThreadId: "l", advisorThreadId: "a", consumedPaidCalls: 3,
          provenanceSource: "controller", provenanceCheckedAt: "2026-12-11T10:20:00Z",
        };
        const rosters = { leaderThreadId: "l", advisorThreadId: "a", workerThreadIds: ["w"], issueKey: "34" };
        const results = {
          replayAccepted: accepted.fresh === true,
          newGateStale: stale.fresh === false,
          budgetAtomic: one.reserved && one.used === 4 && dup.used === 4 && two.used === 5 && three.reserved === false,
          provenanceOk: validateResumeProvenance(provenance, rosters, 5).ok === true,
          provenanceLimited: validateResumeProvenance(provenance, { ...rosters, issueKey: "33" }, 5).ok === false,
          closureGate: closureAllowed({
            decision: "close", approved: true, blocking: false, authorized: true, issueState: "closed",
            reviewedCommit: "b".repeat(40), authCommit: "b".repeat(40), branchOk: true,
          }).ok === true,
          seats: SEAT_IDS.length === 7 && isApiSeat("solApiXhigh") && isApiSeat("lunaApiMax"),
        };
        return { ok: Object.values(results).every(Boolean), detail: JSON.stringify(results) };
      }));
      if (!checks.ok) return yield* stop(`V2.3 dry policy checks failed: ${checks.detail}`);
      return yield* step("dry/finish", {
        returns: Schema.Struct({ dryRun: Schema.Boolean, taskId: Schema.String, detail: Schema.String }),
      }, Effect.succeed({ dryRun: true, taskId: p.taskId, detail: checks.detail }));
    }

    if (p.mode !== "resume-review" && p.mode !== "normal" && p.mode !== "runtime-test") return yield* stop("mode must be resume-review, normal or runtime-test");
    if (p.mode === "resume-review" && p.issueKey !== "34") return yield* stop("resume-review is limited to #34 in this build");
    if (p.paidRun && (!Number.isInteger(allowance) || allowance < 1)) return yield* stop("paidRun requires a bounded paidCallAllowance");

    const leaderSeat = p.leader.seat;
    if (isApiSeat(leaderSeat) && !p.paidRun) return yield* stop("API leader requires paidRun=true and a bounded allowance");
    if (isApiSeat(p.advisor.seat) && !p.paidRun) return yield* stop("API advisor requires paidRun=true and a bounded allowance");

    const verifySeat = function* (label: string, seat: string, threadId: string, worktree: string) {
      const event = yield* wait(`verify/${label}`, { returns: VerifySchema, timeout: GATE_TIMEOUT });
      if (Option.isNone(event)) return yield* stop(`Verification gate expired: ${label}`);
      const check = verifyThreadEvent(event.value, { seatId: seat as never, threadId, worktree });
      if (!check.ok) return yield* stop(`Verification failed at ${label}: ${check.error}`);
      return event.value;
    };

    const requireAvailable = function* (label: string, seat: string, threadId: string, worktree: string) {
      for (let attempt = 0; attempt < 2; attempt++) {
        const suffix = attempt === 0 ? label : `${label}/refresh/${attempt}`;
        const event = yield* wait(`preflight/${suffix}`, { returns: QuotaSchema, timeout: GATE_TIMEOUT });
        if (Option.isNone(event)) return yield* stop(`Quota preflight expired: ${label}/${suffix}`);
        const checked = validateQuotaEvidence(event.value, seat);
        if (!checked.ok) return yield* stop(`Quota preflight rejected at ${suffix}: ${checked.error}`);
        if (event.value.status !== "available") return yield* stop(`Seat ${seat} is not available at ${suffix}`);
        if (event.value.threadId !== threadId) return yield* stop(`Quota preflight thread changed at ${suffix}`);
        if (event.value.worktree !== undefined && event.value.worktree !== "" && event.value.worktree !== worktree) {
          return yield* stop(`Quota preflight worktree changed at ${suffix}`);
        }
        if (isApiSeat(seat) && (!p.paidRun || allowance < 1)) return yield* stop(`API seat ${seat} requires paidRun and allowance`);
        // Time is evaluated only inside this named, persisted step.
        const fresh = yield* step(`freshness/${suffix}`, {
          returns: Schema.Struct({ fresh: Schema.Boolean, ageMinutes: Schema.optional(Schema.Number), reason: Schema.optional(Schema.String) }),
        }, Effect.sync(() => freshnessDecision(event.value.observedAt, new Date().toISOString(), FRESH_MINUTES)));
        if (fresh.fresh) return event.value;
      }
      return yield* stop(`Fresh quota evidence required for ${label}; previous evidence is stale`);
    };

    const reservePaid = function* (label: string, seat: string) {
      if (!isApiSeat(seat)) return { paid: false, used: initialPaidUsed };
      const stateKey = storeKey("paid-state");
      const outcome = yield* step(`paid-reserve/${label}`, {
        returns: Schema.Struct({ reserved: Schema.Boolean, used: Schema.Number, reason: Schema.optional(Schema.String) }),
      }, Effect.gen(function* () {
        const current = yield* store.entry(stateKey, Schema.String).get;
        const updated = yield* store.entry(stateKey, Schema.String).update((raw) =>
          reservePaidState(unwrapStore(raw), label, allowance, initialPaidUsed).stateJson);
        const state = parsePaidState(Option.isNone(updated) ? undefined : updated.value, initialPaidUsed);
        const reserved = state.calls[label] === true;
        return {
          reserved,
          used: state.used,
          reason: reserved ? undefined : (state.used >= allowance ? "paid call allowance exhausted" : "reservation failed"),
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
        returns: Schema.Struct({ ok: Schema.Boolean, state: Schema.String, url: Schema.optional(Schema.String), error: Schema.optional(Schema.String) }),
      }, Effect.gen(function* () {
        return yield* Effect.match(issues.read(address), {
          onFailure: (error) => ({ ok: false, state: "", error: String(error) }),
          onSuccess: (detail) => ({ ok: true, state: issueStateOf(detail), url: (detail as { url?: string }).url }),
        });
      }));
    };

    const commentOnce = function* (kind: string, body: string) {
      const key = `betabattery/team-v23/issue-${p.issueKey}/${kind}/1`;
      const marker = `<!-- t3-team-v23:issue-${p.issueKey}:${kind}:1 -->`;
      const existing = yield* store.entry(key, Schema.String).get;
      if (!Option.isNone(existing)) return existing.value;
      const posted = yield* step(`issue-comment/${kind}`, { returns: CommentSchema }, Effect.gen(function* () {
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
      const receipt = yield* wait(`issue-comment-receipt/${kind}`, { returns: CommentReceiptSchema, timeout: ISSUE_TIMEOUT });
      if (Option.isNone(receipt)) return yield* stop(`Issue comment receipt expired: ${kind}`);
      if (receipt.value.posted !== true || receipt.value.marker !== marker) return yield* stop(`Issue comment receipt rejected: ${kind}`);
      yield* store.entry(key, Schema.String).set(receipt.value.commentId);
      return receipt.value.commentId;
    };

    if (p.mode === "runtime-test") {
      const fresh = yield* step("rt/freshness", {
        returns: Schema.Struct({ fresh: Schema.Boolean, ageMinutes: Schema.optional(Schema.Number), reason: Schema.optional(Schema.String) }),
      }, Effect.sync(() => freshnessDecision("2026-12-11T10:00:00.000Z", "2026-12-11T10:30:00.000Z", 60)));
      const rtReserve = function* (stepName: string, label: string, keyName = "paid-state") {
        return yield* step(`rt/reserve/${stepName}`, {
          returns: Schema.Struct({ reserved: Schema.Boolean, used: Schema.Number, reason: Schema.optional(Schema.String) }),
        }, Effect.gen(function* () {
          const key = storeKey(keyName);
          const current = yield* store.entry(key, Schema.String).get;
          const wasMalformed = paidStateMalformed(Option.isNone(current) ? undefined : current.value);
          const updated = yield* store.entry(key, Schema.String).update((raw) =>
            reservePaidState(unwrapStore(raw), label, allowance, 3).stateJson);
          const state = parsePaidState(Option.isNone(updated) ? undefined : updated.value, 3);
          const reserved = state.calls[label] === true;
          return {
            reserved,
            used: state.used,
            reason: reserved ? undefined
              : (wasMalformed ? "malformed paid state; fail closed"
                : (state.used >= allowance ? "paid call allowance exhausted" : "reservation denied")),
          };
        }));
      };
      yield* store.entry(storeKey("paid-malformed"), Schema.String).set("{malformed");
      const malformed = yield* rtReserve("malformed", "malformed/0", "paid-malformed");
      const first = yield* rtReserve("first", "advisor-review/0");
      const duplicate = yield* rtReserve("duplicate", "advisor-review/0");
      const second = yield* rtReserve("second", "leader-decision/0");
      const extra = yield* rtReserve("extra", "extra/0");
      const lockKey = storeKey("rt-lock");
      const lockFirst = yield* step("rt/lock-first", { returns: Schema.String }, Effect.gen(function* () {
        yield* store.entry(lockKey, Schema.String).set("run-a");
        return "run-a";
      }));
      const lockSecond = yield* step("rt/lock-second", { returns: Schema.Struct({ owner: Schema.String, ok: Schema.Boolean }) }, Effect.gen(function* () {
        const updated = yield* store.entry(lockKey, Schema.String).update((value) => unwrapStore(value) ?? "run-b");
        const owner = Option.isNone(updated) ? "" : updated.value;
        return { owner, ok: owner === "run-b" };
      }));
      const wake = yield* wait("rt/wake", { returns: Schema.Struct({ nowIso: Schema.String }), timeout: "1 hour" });
      if (Option.isNone(wake)) return yield* stop("Runtime replay wake signal expired");
      const later = freshnessDecision("2026-12-11T10:00:00.000Z", wake.value.nowIso, 60);
      const guard = closureAllowed({
        decision: "close", approved: true, blocking: false, authorized: true, issueState: "closed",
        reviewedCommit: "b".repeat(40), authCommit: "b".repeat(40), branchOk: true,
      });
      const results = {
        freshAccepted: fresh.fresh === true,
        replayStaysFresh: fresh.fresh === true,
        laterStale: later.fresh === false,
        malformedDenied: malformed.reserved === false && /malformed/.test(malformed.reason ?? ""),
        firstUsed: first.used,
        duplicateUsed: duplicate.used,
        secondUsed: second.used,
        extraDenied: extra.reserved === false,
        lockDeniedSecond: lockSecond.ok === false && lockSecond.owner === lockFirst,
        closureGuard: guard.ok === true,
      };
      const ok = results.freshAccepted && results.replayStaysFresh && results.laterStale
        && results.malformedDenied && results.firstUsed === 4 && results.duplicateUsed === 4
        && results.secondUsed === 5 && results.extraDenied && results.lockDeniedSecond && results.closureGuard;
      if (!ok) return yield* stop(`V2.3 runtime-test failed: ${JSON.stringify(results)}`);
      return yield* step("rt/finish", {
        returns: Schema.Struct({ runtimeTest: Schema.Boolean, detail: Schema.String }),
      }, Effect.succeed({ runtimeTest: true, detail: JSON.stringify(results) }));
    }

    const finishFromCommit = function* (reviewedCommit: string, workerThreadIds: string[], priorEvidence: string) {
      const reviewerCheck = reviewerAllowed(p.reviewer.seat, leaderSeat);
      if (!reviewerCheck.ok) return yield* stop(`Reviewer rejected before call: ${reviewerCheck.error}`);
      if (isApiSeat(p.reviewer.seat)) return yield* stop("Reviewer must be the unpaid DeepSeek High seat in this #34 resume");
      if (p.reviewer.threadId === p.leader.threadId || p.reviewer.threadId === p.advisor.threadId || workerThreadIds.includes(p.reviewer.threadId)) {
        return yield* stop("Reviewer must use a separate thread");
      }
      yield* verifySeat(`reviewer`, p.reviewer.seat, p.reviewer.threadId, p.reviewer.worktree);
      yield* requireAvailable(`reviewer`, p.reviewer.seat, p.reviewer.threadId, p.reviewer.worktree);
      const reviewReply = yield* agentCall(
        "review/0",
        p.reviewer.seat,
        p.reviewer.threadId,
        [
          "You are a read-only reviewer on a separate thread. Do not edit files or run writes.",
          `Review only pinned commit ${reviewedCommit} and the accumulated #34 evidence.`,
          'Return only JSON: {"verdict":"approve|changes|block","findings":[{"severity":"P0|P1|P2|P3","summary":"...","evidence":"..."}]}',
        ].join("\n"),
        "1 hour",
      );
      if (reviewReply.outcome !== "done") return yield* stop(`Review failed: ${reviewReply.reason}`);
      if ((reviewReply.thread?.threadId ?? "") !== p.reviewer.threadId) return yield* stop("Reviewer thread identity changed");
      let reviewRaw: unknown;
      try {
        reviewRaw = extractJson(String(reviewReply.value));
      } catch (error) {
        return yield* stop(`Review is not valid JSON: ${String(error)}`);
      }
      const reviewRecord = reviewRaw as { verdict?: unknown; findings?: { severity?: unknown; summary?: unknown; evidence?: unknown }[] };
      const review = validateReviewEvidence({
        reviewerSeat: p.reviewer.seat,
        reviewerThreadId: p.reviewer.threadId,
        pinnedCommitSha: reviewedCommit,
        readOnly: true,
        verdict: reviewRecord.verdict,
        findings: Array.isArray(reviewRecord.findings)
          ? reviewRecord.findings.map((f) => ({ severity: f.severity, summary: f.summary, evidence: f.evidence }))
          : reviewRecord.findings,
      }, {
        pinnedCommitSha: reviewedCommit,
        reviewerSeat: p.reviewer.seat,
        leaderSeat,
        leaderThreadId: p.leader.threadId,
        workerThreadIds,
      });
      if (!review.ok) return yield* stop(`Review rejected: ${review.error}`);
      const blocking = Array.isArray(reviewRecord.findings)
        && reviewRecord.findings.some((f) => f.severity === "P0" || f.severity === "P1");
      const approved = reviewRecord.verdict === "approve" && !blocking;
      yield* commentOnce("review-evidence", [
        `<!-- t3-team-v23:issue-${p.issueKey}:review-evidence:1 -->`,
        `Review at pinned commit \`${reviewedCommit}\`: verdict=\`${String(reviewRecord.verdict)}\`; blocking=${blocking}.`,
        "```json", JSON.stringify(reviewRaw, null, 2), "```",
      ].join("\n"));

      yield* verifySeat(`advisor-review`, p.advisor.seat, p.advisor.threadId, p.advisor.worktree);
      yield* requireAvailable(`advisor-review`, p.advisor.seat, p.advisor.threadId, p.advisor.worktree);
      const advice = yield* agentCall(
        "advisor-review/0",
        p.advisor.seat,
        p.advisor.threadId,
        [
          "You are the Advisor. Do not dispatch, edit, or claim science passed.",
          `Task ${p.taskId}; issue #${p.issueKey}; reviewed SHA ${reviewedCommit}.`,
          `Prior checkpoint evidence: ${priorEvidence}`,
          `Review at ${reviewedCommit}: ${JSON.stringify(reviewRaw)}`,
          `Blocking findings: ${blocking}. Give the Leader the smallest targeted fix or say no further work.`,
        ].join("\n"),
        "30 minutes",
      );
      if (advice.outcome !== "done") return yield* stop(`Advisor failed: ${advice.reason}`);
      if ((advice.thread?.threadId ?? "") !== p.advisor.threadId) return yield* stop("Advisor thread identity changed");

      yield* verifySeat(`leader-decision`, leaderSeat, p.leader.threadId, p.leader.worktree);
      yield* requireAvailable(`leader-decision`, leaderSeat, p.leader.threadId, p.leader.worktree);
      const decisionReply = yield* agentCall(
        "leader-decision/0",
        leaderSeat,
        p.leader.threadId,
        [
          "You are the Active Leader. Decide from evidence, review and advisor note.",
          `Task ${p.taskId}; issue #${p.issueKey}; reviewed SHA ${reviewedCommit}.`,
          `Prior checkpoint evidence: ${priorEvidence}`,
          `Advisor: ${String(advice.value)}`, `Review: ${JSON.stringify(reviewRaw)}`, `Blocking: ${blocking}.`,
          'Return only JSON: {"decision":"continue|close","nextTasks":["..."]}',
          "If the reviewed #34 test meets acceptance, recommend decision close (request authorization; issue is currently open and workflow will close only after approval). Otherwise continue and give concrete nextTasks. Never close it yourself. Judge the bounded API+Slurm test, not a science result.",
        ].join("\n"),
        "30 minutes",
      );
      if (decisionReply.outcome !== "done") return yield* stop(`Leader decision failed: ${decisionReply.reason}`);
      if ((decisionReply.thread?.threadId ?? "") !== p.leader.threadId) return yield* stop("Leader thread identity changed");
      let decisionRaw: unknown;
      try {
        decisionRaw = extractJson(String(decisionReply.value));
      } catch (error) {
        return yield* stop(`Leader decision is not valid JSON: ${String(error)}`);
      }
      const decision = decisionRaw as { decision?: unknown; nextTasks?: unknown };
      if (decision.decision !== "continue" && decision.decision !== "close") return yield* stop("Leader decision is invalid");
      const nextTasks = Array.isArray(decision.nextTasks) ? decision.nextTasks.map(String) : [];
      yield* step("save-next-tasks", { returns: Schema.String }, Effect.gen(function* () {
        yield* store.entry(storeKey("nextTasks"), Schema.String).set(JSON.stringify(nextTasks));
        return JSON.stringify(nextTasks);
      }));

      if (decision.decision !== "close" || !approved || blocking) {
        const rework = yield* wait("rework-authorization", {
          returns: Schema.Struct({ authorized: Schema.Boolean, note: Schema.optional(Schema.String) }),
          timeout: ISSUE_TIMEOUT,
        });
        if (Option.isNone(rework) || rework.value.authorized !== true) return yield* stop("Rework was not authorized");
        return yield* stop(`No push: leader=${String(decision.decision)}, approved=${approved}, blocking=${blocking}. Rework authorized.`);
      }

      const auth = yield* wait("closure-authorization", {
        returns: Schema.Struct({ authorized: Schema.Boolean, issueKey: Schema.String, commitSha: Schema.String, branch: Schema.String }),
        timeout: ISSUE_TIMEOUT,
      });
      if (Option.isNone(auth) || auth.value.authorized !== true) return yield* stop("Closure authorization expired or denied");
      if (auth.value.issueKey !== p.issueKey) return yield* stop("Closure authorization issue key mismatch");
      if (auth.value.commitSha !== reviewedCommit) return yield* stop("Closure authorization must name the exact reviewed commit");
      if (auth.value.branch !== p.branch) return yield* stop("Closure authorization branch mismatch");

      const repo = yield* wait("repo-verified", {
        returns: Schema.Struct({ branch: Schema.String, headSha: Schema.String, clean: Schema.Boolean, ancestryOk: Schema.Boolean, uncommitted: Schema.Number }),
        timeout: GATE_TIMEOUT,
      });
      if (Option.isNone(repo)) return yield* stop("Repo verification expired");
      const repoCheck = validateRepoState(repo.value, { branch: p.branch, commitSha: reviewedCommit });
      if (!repoCheck.ok) return yield* stop(`Repo verification rejected: ${repoCheck.error}`);
      const before = yield* issueRead("closure-before");
      if (!before.ok) return yield* stop(`Issue read failed before close: ${before.error}`);
      const closed = yield* step("issue-close", {
        returns: Schema.Struct({ ok: Schema.Boolean, error: Schema.optional(Schema.String) }),
      }, Effect.gen(function* () {
        return yield* Effect.match(issues.setState(address, "closed"), {
          onFailure: (error) => ({ ok: false, error: String(error) }),
          onSuccess: () => ({ ok: true }),
        });
      }));
      if (!closed.ok) {
        yield* store.entry(storeKey("native-close-error"), Schema.String).set(String(closed.error ?? "unknown"));
        const receipt = yield* wait("external-closure-receipt", { returns: ExternalClosureSchema, timeout: ISSUE_TIMEOUT });
        if (Option.isNone(receipt)) return yield* stop("External closure receipt expired; #34 remains open");
        const valid = validateExternalClosureReceipt(receipt.value);
        if (!valid.ok) return yield* stop(`External closure receipt rejected: ${valid.error}`);
      }
      let after = yield* issueRead("closure-after");
      if (!after.ok || after.state !== "closed") {
        const ready = yield* wait("closure-readback", {
          returns: Schema.Struct({ ready: Schema.Boolean, state: Schema.String }),
          timeout: ISSUE_TIMEOUT,
        });
        if (Option.isNone(ready) || ready.value.ready !== true || ready.value.state !== "closed") {
          return yield* stop("Native issue read did not confirm closure; no bypass");
        }
        after = yield* issueRead("closure-after-2");
      }
      if (!after.ok || after.state !== "closed") return yield* stop(`Issue did not verify as closed: ${after.error ?? after.state}`);
      const closure = closureAllowed({
        decision: String(decision.decision),
        approved,
        blocking,
        authorized: true,
        issueState: after.state,
        reviewedCommit,
        authCommit: auth.value.commitSha,
        branchOk: auth.value.branch === p.branch,
      });
      if (!closure.ok) return yield* stop(`Closure rejected: ${closure.error}`);
      yield* commentOnce("closure", [
        `<!-- t3-team-v23:issue-${p.issueKey}:closure:1 -->`,
        `Issue #${p.issueKey} closed by the authorized V2.3 loop at reviewed commit \`${reviewedCommit}\`.`,
        `Review approved; no P0/P1; branch \`${p.branch}\`.`,
      ].join("\n"));

      const request = finalPushRequest({ branch: p.branch, commitSha: reviewedCommit, taskId: p.taskId });
      yield* step("record-push-request", { returns: Schema.String }, Effect.gen(function* () {
        yield* store.entry(storeKey("push-key"), Schema.String).set(request.key);
        return request.key;
      }));
      const push = yield* wait("push-receipt", { returns: PushReceiptSchema, timeout: ISSUE_TIMEOUT });
      if (Option.isNone(push)) return yield* stop("Push receipt expired; request is stored");
      if (push.value.pushed !== true || push.value.force !== false) return yield* stop("Push receipt is not a completed non-force push");
      if (push.value.branch !== p.branch || push.value.commitSha !== reviewedCommit || push.value.remoteSha !== reviewedCommit) {
        return yield* stop("Push receipt does not verify the exact reviewed commit");
      }
      return yield* step("finish", {
        returns: Schema.Struct({ taskId: Schema.String, mode: Schema.String, commitSha: Schema.String, pushKey: Schema.String, force: Schema.Boolean }),
      }, Effect.succeed({ taskId: p.taskId, mode: p.mode, commitSha: reviewedCommit, pushKey: request.key, force: false }));
    };

    if (p.mode === "resume-review") {
      const resume = validateResumeProvenance(p.resume, {
        leaderThreadId: p.leader.threadId,
        advisorThreadId: p.advisor.threadId,
        workerThreadIds: p.workers.map((worker) => worker.threadId),
        issueKey: p.issueKey,
      }, allowance);
      if (!resume.ok || resume.value === undefined) return yield* stop(`Resume provenance rejected: ${resume.error}`);
      const resumeWorker = p.workers.find((worker) => worker.threadId === resume.value!.worker.threadId);
      if (resumeWorker === undefined || resumeWorker.seat !== resume.value.worker.seat || resumeWorker.worktree !== resume.value.worker.worktree) {
        return yield* stop("Resume worker identity does not match the payload roster");
      }
      if (p.previousRunId !== KNOWN_34.priorRunId) return yield* stop("previousRunId is not the known #34 checkpoint");
      if (p.issueProjectId !== KNOWN_34.projectId || p.issueScope !== KNOWN_34.scope
        || p.issueTracker !== KNOWN_34.tracker || p.issueHost !== KNOWN_34.host
        || p.branch !== KNOWN_34.branch) {
        return yield* stop("Resume scope/project/tracker/branch does not match the known #34 checkpoint");
      }
      if (resume.value.integratedCommitSha !== KNOWN_34.commit || p.baseSha !== KNOWN_34.commit) {
        return yield* stop("Resume commit is not the known #34 integrated commit");
      }
      if (resume.value.consumedPaidCalls !== KNOWN_34.consumedPaidCalls
        || p.priorConsumedPaidCalls !== resume.value.consumedPaidCalls) {
        return yield* stop("Consumed paid calls must be exactly 3 and match provenance");
      }
      const prior = resume.value.priorEvidence;
      if (prior === undefined || [prior.advisorInitial, prior.leaderPlan, prior.workerResult].some((text) => text.trim() === "")) {
        return yield* stop("priorEvidence (advisorInitial, leaderPlan, workerResult) is required for resume-review");
      }
      const lockKey = `betabattery/team-v23/issue-34/resume-lock/${KNOWN_34.priorRunId}/${KNOWN_34.commit}`;
      const lock = yield* step("resume-lock", {
        returns: Schema.Struct({ ok: Schema.Boolean, owner: Schema.optional(Schema.String) }),
      }, Effect.gen(function* () {
        const current = yield* store.entry(lockKey, Schema.String).get;
        if (!Option.isNone(current)) return { ok: current.value === run.id, owner: current.value };
        const updated = yield* store.entry(lockKey, Schema.String).update((value) => unwrapStore(value) ?? run.id);
        const owner = Option.isNone(updated) ? undefined : updated.value;
        return { ok: owner === run.id, owner };
      }));
      if (!lock.ok) return yield* stop(`Duplicate resume already claimed by run ${lock.owner ?? "unknown"}`);
      yield* step("save-resume", { returns: Schema.String }, Effect.gen(function* () {
        yield* store.entry(storeKey("resume"), Schema.String).set(JSON.stringify({ previousRunId: p.previousRunId, ...resume.value }));
        return p.previousRunId;
      }));
      return yield* finishFromCommit(
        resume.value.integratedCommitSha,
        [resume.value.worker.threadId],
        JSON.stringify(resume.value.priorEvidence ?? {
          note: "provenance checkpoint only; prior evidence not supplied",
          provenanceSource: resume.value.provenanceSource,
        }),
      );
    }

    const decision = preflightDecision(p.preflight, { paidRunEnabled: p.paidRun && allowance > 0 });
    if (decision.action !== "proceed" || decision.seat === undefined) return yield* stop("Normal path requires an available Leader route");
    if (decision.seat !== leaderSeat) return yield* stop("Preflight available Leader differs from the configured thread seat");
    yield* verifySeat("leader-plan", leaderSeat, p.leader.threadId, p.leader.worktree);
    yield* requireAvailable("leader-plan", leaderSeat, p.leader.threadId, p.leader.worktree);
    const planReply = yield* agentCall(
      "leader-plan/0",
      leaderSeat,
      p.leader.threadId,
      [
        "You are the Active Leader. Return only JSON.",
        '{"leaderSeat":"neonHigh|solXhigh|solApiXhigh","workers":[{"seat":"lunaMax|lunaApiMax|hydrogenHigh|deepseekFlashHigh","threadId":"...","worktree":"/absolute/path","brief":"seven-field brief"}],"concurrency":1,"reviewSeat":"<different model>"}',
        `Task ${p.taskId}; issue #${p.issueKey}.`,
        `Roster: ${p.workers.map((w) => `${w.seat}:${w.threadId}:${w.worktree}`).join("; ")}`,
      ].join("\n"),
      "30 minutes",
    );
    if (planReply.outcome !== "done") return yield* stop(`Leader plan failed: ${planReply.reason}`);
    let planRaw: unknown;
    try {
      planRaw = extractJson(String(planReply.value));
    } catch (error) {
      return yield* stop(`Leader plan is not valid JSON: ${String(error)}`);
    }
    const plan = validateRoundPlan(planRaw, SEAT_IDS, { paidRunEnabled: p.paidRun && allowance > 0 });
    if (!plan.ok || plan.value === undefined) return yield* stop(`Round plan rejected: ${plan.error}`);
    if (plan.value.leaderSeat !== leaderSeat) return yield* stop("Plan leader differs from verified leader");
    for (const worker of plan.value.workers) {
      if (!isWorkerSeat(worker.seat)) return yield* stop("Plan worker seat is not allowed");
      const roster = p.workers.find((candidate) => candidate.threadId === worker.threadId);
      if (roster === undefined || roster.seat !== worker.seat || roster.worktree !== worker.worktree) {
        return yield* stop("Plan worker is not in the roster");
      }
      yield* verifySeat(`worker/${worker.threadId}`, worker.seat, worker.threadId, worker.worktree);
      yield* requireAvailable(`worker/${worker.threadId}`, worker.seat, worker.threadId, worker.worktree);
    }
    const workerResults = yield* Effect.forEach(plan.value.workers, (worker, index) =>
      Effect.gen(function* () {
        const reply = yield* agentCall(`worker/${index}`, worker.seat, worker.threadId, worker.brief, WORKER_TIMEOUT);
        return { worker, reply };
      }), { concurrency: plan.value.concurrency });
    for (const { worker, reply } of workerResults) {
      if (reply.outcome !== "done") {
        if (looksLikeQuota(String(reply.reason))) return yield* stop(`Worker quota failure; controller must configure the same thread and resume: ${reply.reason}`);
        return yield* stop(`Worker failed; hold for raw source evidence: ${reply.reason}`);
      }
      if ((reply.thread?.threadId ?? "") !== worker.threadId) return yield* stop("Worker thread identity changed");
    }
    const evidence = yield* wait("worker-evidence/0", {
      returns: Schema.Struct({ workers: Schema.Array(Schema.Struct({
        seat: Schema.String, threadId: Schema.String, worktree: Schema.String, commitSha: Schema.String,
        tests: Schema.Array(Schema.Struct({ command: Schema.String, exitCode: Schema.Number })),
        changedFiles: Schema.Array(Schema.String), note: Schema.optional(Schema.String),
      })) }),
      timeout: WORKER_TIMEOUT,
    });
    if (Option.isNone(evidence)) return yield* stop("Worker evidence expired");
    const evidenceCheck = validateWorkerEvidence(evidence.value, plan.value.workers.map((w) => ({ seat: w.seat, threadId: w.threadId, worktree: w.worktree })));
    if (!evidenceCheck.ok) return yield* stop(`Worker evidence rejected: ${evidenceCheck.error}`);
    const integration = yield* wait("integration/0", { returns: Schema.Struct({ commitSha: Schema.String }), timeout: GATE_TIMEOUT });
    if (Option.isNone(integration) || !/^[0-9a-f]{40}$/.test(integration.value.commitSha)) return yield* stop("Integration commit is missing");
    return yield* finishFromCommit(
      integration.value.commitSha,
      plan.value.workers.map((w) => w.threadId),
      JSON.stringify({ note: "normal path: current round evidence precedes review" }),
    );
  }),
);
