// Manual-only V2.2: preflight quota evidence, native issue read/comment with
// receipt fallback, durable blocked-state waiting, same-thread recovery gates,
// pinned review, and a final push receipt. No triggers, no automatic model switch.
const { workflow, step, wait, store, stop, within, agent, issues } = T3;

import {
  SEAT_IDS,
  identifySeat,
  isApiSeat,
  paidCallAllowed,
  reviewerAllowed,
  validateRoundPlan,
  workerOrder,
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
  bothLeaderCandidatesBlocked,
  earliestVerifiedReset,
  isFresh,
  isWorkerSeat,
  looksLikeQuota,
  preflightDecision,
  secondsUntil,
  validateQuotaEvidence,
} from "./quota-evidence.ts";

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
const SlurmTerminalSchema = Schema.Struct({
  event: Schema.Literal("slurm-terminal"),
  jobId: Schema.String,
  state: Schema.String,
  exitCode: Schema.String,
  terminal: Schema.Boolean,
});
const CommentReceiptSchema = Schema.Struct({
  posted: Schema.Boolean,
  marker: Schema.String,
  commentId: Schema.String,
  url: Schema.String,
});
const PushReceiptSchema = Schema.Struct({
  pushed: Schema.Boolean,
  branch: Schema.String,
  commitSha: Schema.String,
  remoteSha: Schema.String,
  force: Schema.Boolean,
});
const RecoverySchema = Schema.Struct({ preflight: QuotaSchema, verification: VerifySchema });
const FailureEvidenceSchema = Schema.Struct({
  threadId: Schema.String,
  activity: Schema.String,
  resolved: Schema.Boolean,
});

const GATE_TIMEOUT = "30 minutes";
const WORKER_TIMEOUT = "2 hours";
const ISSUE_TIMEOUT = "14 days";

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
  return {
    projectId: p.issueProjectId,
    tracker: p.issueTracker,
    host: p.issueHost,
    scope: p.issueScope,
    key: p.issueKey,
  };
}

function issueStateOf(detail: unknown): string {
  const value = detail as { state?: { category?: unknown } | unknown };
  if (value && typeof value === "object" && value.state && typeof value.state === "object") {
    const category = (value.state as { category?: unknown }).category;
    if (typeof category === "string") return category;
  }
  if (value && typeof value === "object" && typeof (value as { state?: unknown }).state === "string") {
    return String((value as { state: string }).state);
  }
  return "";
}

function callAgent(name: string, threadId: string, brief: string, timeout: string) {
  return within(`team-agent/${name}`, { limit: 1 }, agent.try(name, {
    thread: { threadId },
    brief,
    timeout,
  }));
}

function commentBody(p: { taskId: string; issueKey: string }, context: {
  leaderSeat: string;
  advisorSeat: string;
  leaderThread: string;
  advisorThread: string;
  leaderWorktree: string;
  evidence: unknown[];
  earliestReset?: string;
  previousRunId?: string;
}): string {
  return [
    "<!-- t3-team-v22:issue-34:quota-block:1 -->",
    `**T3 team V2.2 quota-blocked status** (\`${p.taskId}\`, issue #${p.issueKey})`,
    "",
    "Both allowed Leader/Advisor families are currently blocked; the durable run is **WAITING**, not completed.",
    `- Leader: \`${context.leaderSeat}\` thread \`${context.leaderThread}\` worktree \`${context.leaderWorktree}\``,
    `- Advisor: \`${context.advisorSeat}\` thread \`${context.advisorThread}\``,
    `- Earliest verified reset: \`${context.earliestReset ?? "unknown"}\` (only verified timestamps are used)`,
    `- Previous run: \`${context.previousRunId ?? "n/a"}\``,
    "",
    "Evidence (raw provider text preserved; no model output):",
    "```json",
    JSON.stringify(context.evidence, null, 2),
    "```",
    "",
    "Next gate: signal `quota-ready` with fresh quota evidence after a real reset/readback. The workflow will not call any model while blocked.",
  ].join("\n");
}

workflow(
  "betabattery-team-v22",
  {
    version: 1,
    payload: Schema.Struct({
      taskId: Schema.String,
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
      blockedPath: Schema.Boolean,
      previousRunId: Schema.optional(Schema.String),
      slurmJob: Schema.optional(Schema.Struct({ jobId: Schema.String, state: Schema.String, exitCode: Schema.String })),
      maxRounds: Schema.optional(Schema.Number),
      dryRun: Schema.Boolean,
    }),
    concurrency: 1,
    resumeAfter: [],
  },
  Effect.fn(function* (p, run) {
    const maxRounds = p.maxRounds ?? Number.MAX_SAFE_INTEGER;
    const storeKey = (suffix: string) => `betabattery/team-v22/${run.id}/${suffix}`;
    const address = issueAddress(p);

    if (p.dryRun) {
      const checks = yield* step("dry/policy", {
        returns: Schema.Struct({ ok: Schema.Boolean, detail: Schema.String }),
      }, Effect.sync(() => {
        const blockedNeon = {
          seatId: "neonHigh", family: "antigravity", instanceId: "antigravity", threadId: "dry-neon", worktree: "/dry/neon",
          observedAt: new Date().toISOString(), rawError: "quota reached", reset: { kind: "verified", at: new Date(Date.now() + 3600_000).toISOString(), raw: "1h" },
          status: "blocked", source: "dry fixture",
        };
        const blockedSol = { ...blockedNeon, seatId: "solXhigh", family: "codex", instanceId: "codex", threadId: "dry-sol" };
        const apiAvailable = { ...blockedNeon, seatId: "solApiXhigh", family: "codex", instanceId: "codex_2", threadId: "dry-api", status: "available" };
        const results = {
          apiDisabledRejected: paidCallAllowed({ seatId: "solApiXhigh", paidRunEnabled: false, allowance: 2, used: 0 }).ok === false,
          apiBudgetRequired: paidCallAllowed({ seatId: "solApiXhigh", paidRunEnabled: true, allowance: 0, used: 0 }).ok === false,
          apiAllowed: paidCallAllowed({ seatId: "solApiXhigh", paidRunEnabled: true, allowance: 2, used: 0 }).ok === true,
          apiExhausted: paidCallAllowed({ seatId: "solApiXhigh", paidRunEnabled: true, allowance: 2, used: 2 }).ok === false,
          apiSeatRecognized: identifySeat({ instanceId: "codex_2", model: "gpt-6.2-sol", options: [{ id: "reasoningEffort", value: "xhigh" }] }) === "solApiXhigh",
          serviceTierDefaultOk: identifySeat({ instanceId: "codex_2", model: "gpt-6-luna", options: [{ id: "reasoningEffort", value: "max" }, { id: "serviceTier", value: "default" }] }) === "lunaApiMax",
          priorityTierRejected: identifySeat({ instanceId: "codex_2", model: "gpt-6-luna", options: [{ id: "reasoningEffort", value: "max" }, { id: "serviceTier", value: "priority" }] }) === undefined,
          thirdLeaderOnlyWhenPaid: preflightDecision([blockedNeon, blockedSol, apiAvailable], { paidRunEnabled: false }).action === "park"
            && preflightDecision([blockedNeon, blockedSol, apiAvailable], { paidRunEnabled: true }).seat === "solApiXhigh",
          apiNotAvailableWithoutEvidence: preflightDecision([blockedNeon, blockedSol], { paidRunEnabled: true }).action === "park",
          reviewerSameModelRejected: reviewerAllowed("solApiXhigh", "solXhigh").ok === false,
          workerApiNeedsPaid: workerOrder(["lunaMax", "lunaApiMax"], { paidRunEnabled: false }).join(",") === "lunaMax"
            && workerOrder(["lunaMax", "lunaApiMax"], { paidRunEnabled: true }).join(",") === "lunaMax,lunaApiMax",
        };
        return { ok: Object.values(results).every(Boolean), detail: JSON.stringify(results) };
      }));
      if (!checks.ok) return yield* stop(`V2.2 dry policy checks failed: ${checks.detail}`);
      return yield* step("dry/finish", {
        returns: Schema.Struct({ dryRun: Schema.Boolean, taskId: Schema.String, detail: Schema.String }),
      }, Effect.succeed({ dryRun: true, taskId: p.taskId, detail: checks.detail }));
    }

    const agentCall = function* (name: string, seat: string, threadId: string, brief: string, timeout: string) {
      if (isApiSeat(seat)) {
        const verdict = yield* step(`paid-check/${name}`, {
          returns: Schema.Struct({ ok: Schema.Boolean, used: Schema.Number, error: Schema.optional(Schema.String) }),
        }, Effect.gen(function* () {
          const current = yield* store.entry(storeKey("paid-used"), Schema.Number).get;
          const used = Option.isNone(current) ? 0 : current.value;
          const check = paidCallAllowed({
            seatId: seat,
            paidRunEnabled: p.paidRun,
            allowance: p.paidCallAllowance,
            used,
          });
          return check.ok ? { ok: true, used } : { ok: false, used, error: check.error };
        }));
        if (!verdict.ok) return yield* stop(`Paid call denied (${name}/${seat}): ${verdict.error}`);
        yield* step(`paid-record/${name}`, { returns: Schema.Number }, Effect.gen(function* () {
          const current = yield* store.entry(storeKey("paid-used"), Schema.Number).get;
          const used = (Option.isNone(current) ? 0 : current.value) + 1;
          yield* store.entry(storeKey("paid-used"), Schema.Number).set(used);
          return used;
        }));
      }
      return yield* callAgent(name, threadId, brief, timeout);
    };

    const preflight = yield* step("preflight", {
      returns: Schema.Struct({
        action: Schema.String,
        seat: Schema.optional(Schema.String),
        earliestReset: Schema.optional(Schema.String),
        error: Schema.optional(Schema.String),
        bothBlocked: Schema.Boolean,
      }),
    }, Effect.sync(() => {
      const decision = preflightDecision(p.preflight, { paidRunEnabled: p.paidRun && p.paidCallAllowance > 0 });
      const both = bothLeaderCandidatesBlocked(p.preflight);
      return {
        action: decision.action,
        seat: decision.seat,
        earliestReset: decision.earliestReset,
        error: decision.error,
        bothBlocked: both.ok,
      };
    }));
    if (preflight.error !== undefined) return yield* stop(`Preflight evidence rejected: ${preflight.error}`);
    if (preflight.action === "proceed" && preflight.seat === undefined) return yield* stop("Preflight found no available leader");

    yield* step("save-preflight", { returns: Schema.String }, Effect.gen(function* () {
      yield* store.entry(storeKey("preflight"), Schema.String).set(JSON.stringify(p.preflight));
      yield* store.entry(storeKey("identities"), Schema.String).set(JSON.stringify({
        leader: p.leader,
        advisor: p.advisor,
        reviewer: p.reviewer,
        workers: p.workers,
      }));
      return "saved";
    }));

    if (p.blockedPath && preflight.action !== "proceed") {
      if (!preflight.bothBlocked) return yield* stop("blockedPath requires both subscription Leader candidates blocked");

      if (p.slurmJob !== undefined) {
        const slurm = yield* wait(`slurm-terminal/${p.slurmJob.jobId}`, { returns: SlurmTerminalSchema, timeout: ISSUE_TIMEOUT });
        if (Option.isNone(slurm)) return yield* stop("Slurm terminal proof expired; preserve original job id");
        const value = slurm.value;
        if (value.jobId !== p.slurmJob.jobId || value.terminal !== true) return yield* stop("Slurm gate rejected the job proof");
        if (value.state !== p.slurmJob.state || value.exitCode !== p.slurmJob.exitCode) {
          return yield* stop("Slurm terminal state does not match the recorded existing job");
        }
        yield* step("save-slurm", { returns: Schema.String }, Effect.gen(function* () {
          yield* store.entry(storeKey("slurm-terminal"), Schema.String).set(JSON.stringify(value));
          return "saved";
        }));
      }

      const marker = "<!-- t3-team-v22:issue-34:quota-block:1 -->";
      const dedupeKey = "betabattery/team-v22/issue-34/quota-block/1";
      const body = commentBody(p, {
        leaderSeat: p.leader.seat,
        advisorSeat: p.advisor.seat,
        leaderThread: p.leader.threadId,
        advisorThread: p.advisor.threadId,
        leaderWorktree: p.leader.worktree,
        evidence: p.preflight,
        earliestReset: preflight.earliestReset,
        previousRunId: p.previousRunId,
      });

      const already = yield* store.entry(dedupeKey, Schema.String).get;
      if (Option.isNone(already)) {
        const posted = yield* step("issue-comment", {
          returns: Schema.Struct({ ok: Schema.Boolean, error: Schema.optional(Schema.String) }),
        }, Effect.gen(function* () {
          return yield* Effect.match(issues.comment(address, body), {
            onFailure: (error) => ({ ok: false, error: String(error) }),
            onSuccess: () => ({ ok: true }),
          });
        }));
        if (posted.ok) {
          yield* step("record-comment", { returns: Schema.String }, Effect.gen(function* () {
            yield* store.entry(dedupeKey, Schema.String).set(marker);
            return marker;
          }));
        } else {
          yield* step("save-pending-comment", { returns: Schema.String }, Effect.gen(function* () {
            yield* store.entry(storeKey("pending-comment"), Schema.String).set(body);
            return "saved";
          }));
          const receipt = yield* wait("issue-comment-receipt", { returns: CommentReceiptSchema, timeout: ISSUE_TIMEOUT });
          if (Option.isNone(receipt)) return yield* stop("Issue comment receipt expired; pending comment is stored");
          if (receipt.value.posted !== true || receipt.value.marker !== marker) return yield* stop("Issue comment receipt rejected");
          yield* step("record-comment-receipt", { returns: Schema.String }, Effect.gen(function* () {
            yield* store.entry(dedupeKey, Schema.String).set(receipt.value.commentId);
            return receipt.value.commentId;
          }));
        }
      }

      while (true) {
        const earliest = earliestVerifiedReset(p.preflight);
        const seconds = earliest === undefined ? 3600 : (secondsUntil(earliest, new Date()) ?? 3600);
        const timeout = `${Math.max(60, Math.min(seconds, 7 * 24 * 3600))} seconds`;
        const quota = yield* wait("quota-ready", { returns: Schema.Array(QuotaSchema), timeout });
        if (Option.isNone(quota)) {
          const recheck = yield* wait("quota-evidence-recheck", { returns: Schema.Array(QuotaSchema), timeout: "1 hour" });
          if (Option.isNone(recheck)) continue;
          const decision = preflightDecision(recheck.value, { paidRunEnabled: p.paidRun && p.paidCallAllowance > 0 });
          if (decision.action === "proceed") return yield* stop("Quota recovered; start a new V2.2 run with the fresh evidence and configured thread");
          continue;
        }
        const decision = preflightDecision(quota.value, { paidRunEnabled: p.paidRun && p.paidCallAllowance > 0 });
        if (decision.action === "proceed") {
          yield* step("save-recovery", { returns: Schema.String }, Effect.gen(function* () {
            yield* store.entry(storeKey("quota-recovered"), Schema.String).set(JSON.stringify(quota.value));
            return "saved";
          }));
          return yield* stop("Quota recovered; start a new V2.2 run with fresh evidence and configured thread");
        }
      }
    }

    if (preflight.action !== "proceed" || preflight.seat === undefined) {
      return yield* stop("Leader preflight is blocked; use blockedPath=true for the durable waiting path");
    }

    const issueRead = yield* step("issue-read-preflight", {
      returns: Schema.Struct({ ok: Schema.Boolean, state: Schema.String, url: Schema.optional(Schema.String), error: Schema.optional(Schema.String) }),
    }, Effect.gen(function* () {
      return yield* Effect.match(issues.read(address), {
        onFailure: (error) => ({ ok: false, state: "", error: String(error) }),
        onSuccess: (detail) => ({ ok: true, state: issueStateOf(detail), url: (detail as { url?: string }).url }),
      });
    }));
    if (!issueRead.ok) return yield* stop(`Issue read failed; refusing model calls without real issue state: ${issueRead.error}`);

    let leaderSeat = p.leader.seat;
    if (isApiSeat(leaderSeat) && (!p.paidRun || p.paidCallAllowance < 1)) {
      return yield* stop("API leader seat requires an explicit paid run and bounded allowance");
    }
    if (preflight.seat !== leaderSeat) {
      return yield* stop(`Preflight available leader ${preflight.seat} differs from configured leader thread seat ${leaderSeat}`);
    }
    let pendingTasks: string[] = [];
    let initialAdvice = "";
    let round = 0;
    let lastCommit = p.baseSha;
    let lastReviewedCommit = p.baseSha;
    let reviewsComplete = false;
    let blockingFindings = false;
    let closed = false;
    let finalRequest: ReturnType<typeof finalPushRequest> | undefined;

    const verifySeat = function* (label: string, seat: string, threadId: string, worktree: string) {
      const event = yield* wait(`verify/${label}`, { returns: VerifySchema, timeout: GATE_TIMEOUT });
      if (Option.isNone(event)) return yield* stop(`Verification gate expired: ${label}`);
      const check = verifyThreadEvent(event.value, {
        seatId: seat as never,
        threadId,
        worktree,
      });
      if (!check.ok) return yield* stop(`Verification failed at ${label}: ${check.error}`);
      return event.value;
    };

    const requireAvailable = function* (label: string, seat: string, threadId: string, worktree: string) {
      const event = yield* wait(`preflight/${label}`, { returns: QuotaSchema, timeout: GATE_TIMEOUT });
      if (Option.isNone(event)) return yield* stop(`Quota preflight expired: ${label}`);
      const checked = validateQuotaEvidence(event.value, seat);
      if (!checked.ok) return yield* stop(`Quota preflight rejected at ${label}: ${checked.error}`);
      if (event.value.status !== "available") return yield* stop(`Seat ${seat} is not available at ${label}`);
      if (event.value.threadId !== threadId) return yield* stop(`Quota preflight thread changed at ${label}`);
      if (event.value.worktree !== undefined && event.value.worktree !== "" && event.value.worktree !== worktree) {
        return yield* stop(`Quota preflight worktree changed at ${label}`);
      }
      if (!isFresh(event.value.observedAt, new Date(), 15)) return yield* stop(`Quota preflight is stale at ${label}`);
      if (isApiSeat(seat) && (!p.paidRun || p.paidCallAllowance < 1)) {
        return yield* stop(`API seat ${seat} requires an explicit paid run and bounded allowance at ${label}`);
      }
      return event.value;
    };

    while (!closed) {
      if (round > 0 && round % 5 === 0) {
        const checkpoint = yield* wait(`round-checkpoint/${round}`, {
          returns: Schema.Struct({ proceed: Schema.Boolean, note: Schema.optional(Schema.String) }),
          timeout: ISSUE_TIMEOUT,
        });
        if (Option.isNone(checkpoint) || checkpoint.value.proceed !== true) return yield* stop("Round checkpoint was not approved");
      }

      yield* verifySeat(`leader/${round}`, leaderSeat, p.leader.threadId, p.leader.worktree);
      yield* requireAvailable(`leader/${round}`, leaderSeat, p.leader.threadId, p.leader.worktree);

      if (round === 0) {
        yield* verifySeat(`advisor-initial/${round}`, p.advisor.seat, p.advisor.threadId, p.advisor.worktree);
        yield* requireAvailable(`advisor-initial/${round}`, p.advisor.seat, p.advisor.threadId, p.advisor.worktree);
        const advice = yield* agentCall(
          `advisor-initial/${round}`,
          p.advisor.seat,
          p.advisor.threadId,
          [
            "You are the Advisor. Advisory only: do not dispatch, edit, or claim science passed.",
            `Task ${p.taskId}; issue #${p.issueKey}.`,
            "Identify missing evidence, risky assumptions and the smallest independent work slices.",
            "Reply with concise advice for the Leader.",
          ].join("\n"),
          "30 minutes",
        );
        if (advice.outcome !== "done") return yield* stop(`Initial advisor failed: ${advice.reason}`);
        if ((advice.thread?.threadId ?? "") !== p.advisor.threadId) return yield* stop("Advisor thread identity changed");
        initialAdvice = String(advice.value);
        yield* step("save-advice-initial", { returns: Schema.String }, Effect.gen(function* () {
          yield* store.entry(storeKey(`advice/initial/${round}`), Schema.String).set(initialAdvice);
          return initialAdvice;
        }));
      }

      const roster = p.workers.map((worker) => `${worker.seat}:${worker.threadId}:${worker.worktree}`).join("\n");
      const planReply = yield* agentCall(
        `leader-plan/${round}`,
        leaderSeat,
        p.leader.threadId,
        [
          "You are the Active Leader. Return only JSON, no prose.",
          '{"leaderSeat":"neonHigh|solXhigh|solApiXhigh","workers":[{"seat":"lunaMax|lunaApiMax|hydrogenHigh|deepseekFlashHigh","threadId":"...","worktree":"/absolute/path","brief":"seven-field brief"}],"concurrency":1,"reviewSeat":"<allowed seat whose model differs from yours>"}',
          `Task ${p.taskId}; issue #${p.issueKey}; round ${round + 1}.`,
          `Allowed worker roster (seat:thread:worktree), choose only from it:\n${roster}`,
          "Each worker brief must include role, goal, background, files, constraints, acceptance commands, report format.",
          `Persistent nextTasks from the previous decision: ${JSON.stringify(pendingTasks)}`,
          initialAdvice === "" ? "" : `Initial advisor note: ${initialAdvice}`,
          "Use distinct threads/worktrees. Do not invent availability; every seat is preflight-verified.",
        ].join("\n"),
        "30 minutes",
      );
      if (planReply.outcome !== "done") return yield* stop(`Leader plan failed: ${planReply.reason}`);
      if ((planReply.thread?.threadId ?? "") !== p.leader.threadId) return yield* stop("Leader thread identity changed");

      let planRaw: unknown;
      try {
        planRaw = extractJson(String(planReply.value));
      } catch (error) {
        return yield* stop(`Leader plan is not valid JSON: ${String(error)}`);
      }
      const plan = validateRoundPlan(planRaw, SEAT_IDS, { paidRunEnabled: p.paidRun && p.paidCallAllowance > 0 });
      if (!plan.ok || plan.value === undefined) return yield* stop(`Round plan rejected: ${plan.error}`);
      if (plan.value.leaderSeat !== leaderSeat) return yield* stop("Plan leader differs from verified leader");
      for (const worker of plan.value.workers) {
        const rosterEntry = p.workers.find((candidate) => candidate.threadId === worker.threadId);
        if (rosterEntry === undefined || rosterEntry.seat !== worker.seat || rosterEntry.worktree !== worker.worktree) {
          return yield* stop(`Plan worker is not in the preflight roster: ${worker.threadId}`);
        }
        if (!isWorkerSeat(worker.seat)) return yield* stop("Plan worker seat is not allowed");
      }
      const distinct = new Set(plan.value.workers.map((worker) => worker.threadId));
      if (distinct.size !== plan.value.workers.length) return yield* stop("Plan reuses a worker thread");
      if (plan.value.workers.length > p.workers.length) return yield* stop("Plan exceeds the preflight worker roster");

      for (const [index, worker] of plan.value.workers.entries()) {
        yield* verifySeat(`worker/${round}/${index}`, worker.seat, worker.threadId, worker.worktree);
        yield* requireAvailable(`worker/${round}/${index}`, worker.seat, worker.threadId, worker.worktree);
      }

      const initialResults = yield* Effect.forEach(plan.value.workers, (worker, index) =>
        Effect.gen(function* () {
          const reply = yield* agentCall(`worker/${round}/${index}`, worker.seat, worker.threadId, worker.brief, WORKER_TIMEOUT);
          return { worker, index, reply };
        }), { concurrency: plan.value.concurrency });

      const workerResults: { index: number; threadId: string; ok: boolean; reply?: string; reason?: string }[] = [];
      for (const item of initialResults) {
        if (item.reply.outcome === "done" && (item.reply.thread?.threadId ?? "") === item.worker.threadId) {
          workerResults.push({ index: item.index, threadId: item.worker.threadId, ok: true, reply: String(item.reply.value) });
          continue;
        }
        const reason = item.reply.outcome === "failed" ? String(item.reply.reason) : "worker thread identity changed";
        if (looksLikeQuota(reason)) {
          const recovery = yield* wait(`recovery/${round}/${item.index}`, { returns: RecoverySchema, timeout: ISSUE_TIMEOUT });
          if (Option.isNone(recovery)) return yield* stop(`Worker recovery gate expired for ${item.worker.threadId}`);
          const checked = validateQuotaEvidence(recovery.value.preflight);
          if (!checked.ok) return yield* stop(`Worker recovery evidence rejected: ${checked.error}`);
          if (!isWorkerSeat(recovery.value.preflight.seatId) || recovery.value.preflight.seatId === item.worker.seat) {
            return yield* stop("Worker recovery evidence must name a different allowed worker seat");
          }
          if (recovery.value.preflight.status !== "available") return yield* stop("Worker recovery seat is still blocked");
          const verify = verifyThreadEvent(recovery.value.verification, {
            threadId: item.worker.threadId,
            worktree: item.worker.worktree,
          });
          if (!verify.ok) return yield* stop(`Worker recovery verification failed: ${verify.error}`);
          const retry = yield* agentCall(`worker-recovery/${round}/${item.index}`, recovery.value.preflight.seatId, item.worker.threadId, item.worker.brief, WORKER_TIMEOUT);
          if (retry.outcome !== "done" || (retry.thread?.threadId ?? "") !== item.worker.threadId) {
            return yield* stop(`Worker recovery failed after one bounded retry: ${retry.outcome === "failed" ? retry.reason : "thread changed"}`);
          }
          workerResults.push({ index: item.index, threadId: item.worker.threadId, ok: true, reply: String(retry.value) });
          continue;
        }
        const evidence = yield* wait(`failure-evidence/${round}/${item.index}`, { returns: FailureEvidenceSchema, timeout: "1 hour" });
        if (Option.isNone(evidence)) return yield* stop(`No thread activity evidence for generic worker failure: ${reason}`);
        if (evidence.value.threadId !== item.worker.threadId) return yield* stop("Failure evidence thread mismatch");
        if (evidence.value.resolved !== true) return yield* stop(`Generic worker failure held: ${evidence.value.activity}`);
        workerResults.push({ index: item.index, threadId: item.worker.threadId, ok: true, reply: evidence.value.activity });
      }

      const failed = workerResults.filter((result) => !result.ok);
      if (failed.length > 0) return yield* stop(`Worker failures: ${failed.map((result) => result.reason).join("; ")}`);

      const evidenceEvent = yield* wait(`worker-evidence/${round}`, {
        returns: Schema.Struct({
          workers: Schema.Array(Schema.Struct({
            seat: Schema.String,
            threadId: Schema.String,
            worktree: Schema.String,
            commitSha: Schema.String,
            tests: Schema.Array(Schema.Struct({ command: Schema.String, exitCode: Schema.Number })),
            changedFiles: Schema.Array(Schema.String),
            note: Schema.optional(Schema.String),
          })),
        }),
        timeout: WORKER_TIMEOUT,
      });
      if (Option.isNone(evidenceEvent)) return yield* stop(`Worker evidence expired for round ${round}`);
      const evidenceCheck = validateWorkerEvidence(
        evidenceEvent.value,
        plan.value.workers.map((worker) => ({ seat: worker.seat, threadId: worker.threadId, worktree: worker.worktree })),
      );
      if (!evidenceCheck.ok) return yield* stop(`Worker evidence rejected: ${evidenceCheck.error}`);

      const integrationEvent = yield* wait(`integration/${round}`, {
        returns: Schema.Struct({ commitSha: Schema.String }),
        timeout: GATE_TIMEOUT,
      });
      if (Option.isNone(integrationEvent)) return yield* stop(`Integration gate expired for round ${round}`);
      if (!/^[0-9a-f]{40}$/.test(integrationEvent.value.commitSha)) return yield* stop("Integrated commit is not a full SHA");
      lastCommit = integrationEvent.value.commitSha;

      yield* verifySeat(`reviewer/${round}`, plan.value.reviewSeat, p.reviewer.threadId, p.reviewer.worktree);
      yield* requireAvailable(`reviewer/${round}`, plan.value.reviewSeat, p.reviewer.threadId, p.reviewer.worktree);
      const reviewReply = yield* agentCall(
        `review/${round}`,
        plan.value.reviewSeat,
        p.reviewer.threadId,
        [
          "You are a read-only reviewer on a separate thread. Do not edit files or run writes.",
          `Review only this round at pinned commit ${lastCommit}.`,
          'Return only JSON: {"verdict":"approve|changes|block","findings":[{"severity":"P0|P1|P2|P3","summary":"...","evidence":"..."}]}',
          `Task ${p.taskId}; issue #${p.issueKey}.`,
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
        reviewerSeat: plan.value.reviewSeat,
        reviewerThreadId: p.reviewer.threadId,
        pinnedCommitSha: lastCommit,
        readOnly: true,
        verdict: reviewRecord.verdict,
        findings: Array.isArray(reviewRecord.findings)
          ? reviewRecord.findings.map((finding) => ({ severity: finding.severity, summary: finding.summary, evidence: finding.evidence }))
          : reviewRecord.findings,
      }, {
        pinnedCommitSha: lastCommit,
        reviewerSeat: plan.value.reviewSeat,
        leaderSeat,
        leaderThreadId: p.leader.threadId,
        workerThreadIds: plan.value.workers.map((worker) => worker.threadId),
      });
      if (!review.ok) return yield* stop(`Review rejected: ${review.error}`);
      reviewsComplete = true;
      lastReviewedCommit = lastCommit;
      blockingFindings = Array.isArray(reviewRecord.findings)
        && reviewRecord.findings.some((finding) => finding.severity === "P0" || finding.severity === "P1");

      yield* verifySeat(`advisor-review/${round}`, p.advisor.seat, p.advisor.threadId, p.advisor.worktree);
      yield* requireAvailable(`advisor-review/${round}`, p.advisor.seat, p.advisor.threadId, p.advisor.worktree);
      const advisorReply = yield* agentCall(
        `advisor-review/${round}`,
        p.advisor.seat,
        p.advisor.threadId,
        [
          "You are the Advisor. Do not dispatch, edit, or claim science passed.",
          `Review at ${lastCommit}: ${JSON.stringify(reviewRaw)}`,
          `Blocking findings present: ${blockingFindings}. Give the Leader the smallest targeted fix or say no further work.`,
        ].join("\n"),
        "30 minutes",
      );
      if (advisorReply.outcome !== "done") return yield* stop(`Post-review advisor failed: ${advisorReply.reason}`);
      if ((advisorReply.thread?.threadId ?? "") !== p.advisor.threadId) return yield* stop("Advisor thread identity changed");

      const decisionReply = yield* agentCall(
        `leader-decision/${round}`,
        leaderSeat,
        p.leader.threadId,
        [
          "You are the Active Leader. Decide from evidence, review and advisor note.",
          `Advisor: ${String(advisorReply.value)}`,
          `Review: ${JSON.stringify(reviewRaw)}`,
          `Blocking findings: ${blockingFindings}.`,
          'Return only JSON: {"decision":"continue|close","nextTasks":["..."]}',
          "Close only when the real issue is closed, the round is validated and no P0/P1 remains.",
        ].join("\n"),
        "30 minutes",
      );
      if (decisionReply.outcome !== "done") return yield* stop(`Leader decision failed: ${decisionReply.reason}`);
      if ((decisionReply.thread?.threadId ?? "") !== p.leader.threadId) return yield* stop("Leader thread identity changed after decision");
      let decisionRaw: unknown;
      try {
        decisionRaw = extractJson(String(decisionReply.value));
      } catch (error) {
        return yield* stop(`Leader decision is not valid JSON: ${String(error)}`);
      }
      const decision = decisionRaw as { decision?: unknown; nextTasks?: unknown };
      if (decision.decision !== "continue" && decision.decision !== "close") return yield* stop("Leader decision is invalid");
      if (Array.isArray(decision.nextTasks)) pendingTasks = decision.nextTasks.map(String);
      yield* step("save-next-tasks", { returns: Schema.String }, Effect.gen(function* () {
        yield* store.entry(storeKey(`nextTasks/${round}`), Schema.String).set(JSON.stringify(pendingTasks));
        return JSON.stringify(pendingTasks);
      }));

      const read = yield* step(`issue-read/${round}`, {
        returns: Schema.Struct({ ok: Schema.Boolean, state: Schema.String, error: Schema.optional(Schema.String) }),
      }, Effect.gen(function* () {
        return yield* Effect.match(issues.read(address), {
          onFailure: (error) => ({ ok: false, state: "", error: String(error) }),
          onSuccess: (detail) => ({ ok: true, state: issueStateOf(detail) }),
        });
      }));
      if (!read.ok) return yield* stop(`Issue read failed; not inferring closure: ${read.error}`);
      const readCheck = validateIssueState({
        source: "connector:read_issue",
        key: p.issueKey,
        state: read.state === "closed" ? "closed" : "open",
        observedAt: new Date().toISOString(),
      }, p.issueKey);
      if (!readCheck.ok) return yield* stop(`Issue state rejected: ${readCheck.error}`);
      closed = readCheck.closed === true;

      if (decision.decision === "close") {
        if (!closed) return yield* stop("Leader asked to close but the issue is actually open");
        if (blockingFindings) return yield* stop("P0/P1 findings remain; final decision blocked");
        if (!reviewsComplete) return yield* stop("Reviews are not complete");
        break;
      }
      if (closed) return yield* stop("Issue closed externally without this loop's close decision; stop for controller");
      round += 1;
      if (round >= maxRounds) {
        const checkpoint = yield* wait(`round-checkpoint/${round}`, {
          returns: Schema.Struct({ proceed: Schema.Boolean }),
          timeout: ISSUE_TIMEOUT,
        });
        if (Option.isNone(checkpoint) || checkpoint.value.proceed !== true) return yield* stop("Checkpoint not approved");
      }
    }

    if (!closed) return yield* stop("Loop ended without an actually closed issue");

    const authEvent = yield* wait("final-authorization", {
      returns: Schema.Struct({ authorized: Schema.Boolean, issueKey: Schema.String, commitSha: Schema.String, branch: Schema.String }),
      timeout: ISSUE_TIMEOUT,
    });
    if (Option.isNone(authEvent)) return yield* stop("Final authorization expired");
    if (authEvent.value.authorized !== true) return yield* stop("Final push is not authorized");
    if (authEvent.value.issueKey !== p.issueKey) return yield* stop("Final authorization issue key mismatch");
    if (authEvent.value.branch !== p.branch) return yield* stop("Final authorization branch mismatch");
    if (authEvent.value.commitSha !== lastReviewedCommit) return yield* stop("Final authorization must name the exact last reviewed commit");
    if (blockingFindings) return yield* stop("P0/P1 findings block the final push");

    const repoEvent = yield* wait("repo-verified", {
      returns: Schema.Struct({ branch: Schema.String, headSha: Schema.String, clean: Schema.Boolean, ancestryOk: Schema.Boolean, uncommitted: Schema.Number }),
      timeout: GATE_TIMEOUT,
    });
    if (Option.isNone(repoEvent)) return yield* stop("Repo verification expired");
    const repo = validateRepoState(repoEvent.value, { branch: p.branch, commitSha: authEvent.value.commitSha });
    if (!repo.ok) return yield* stop(`Repo verification rejected: ${repo.error}`);

    finalRequest = finalPushRequest({ branch: p.branch, commitSha: authEvent.value.commitSha, taskId: p.taskId });
    yield* step("record-final-request", { returns: Schema.String }, Effect.gen(function* () {
      yield* store.entry(storeKey("final-push-key"), Schema.String).set(finalRequest!.key);
      return finalRequest!.key;
    }));

    const push = yield* wait("push-receipt", { returns: PushReceiptSchema, timeout: ISSUE_TIMEOUT });
    if (Option.isNone(push)) return yield* stop("Push receipt expired; final request is stored");
    if (push.value.pushed !== true || push.value.force !== false) return yield* stop("Push receipt is not a completed non-force push");
    if (push.value.branch !== p.branch) return yield* stop("Push receipt branch mismatch");
    if (push.value.commitSha !== authEvent.value.commitSha || push.value.remoteSha !== authEvent.value.commitSha) {
      return yield* stop("Push receipt does not verify the exact commit");
    }

    return yield* step("finish", {
      returns: Schema.Struct({
        taskId: Schema.String,
        branch: Schema.String,
        commitSha: Schema.String,
        pushKey: Schema.String,
        force: Schema.Boolean,
        dryRun: Schema.Boolean,
      }),
    }, Effect.succeed({
      taskId: p.taskId,
      branch: p.branch,
      commitSha: authEvent.value.commitSha,
      pushKey: finalRequest.key,
      force: false,
      dryRun: p.dryRun,
    }));
  }),
);
