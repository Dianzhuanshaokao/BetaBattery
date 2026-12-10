// Manual-only durable closed loop for the BetaBattery five-seat team.
// It never starts itself; external controller gates perform model configuration,
// issue reads, repo checks and the single final push. No triggers, no fallbacks.
import {
  ADVISOR,
  DEFAULT_LEADER,
  MAX_ROUNDS,
  SEAT_IDS,
  identifySeat,
  mayPush,
  reviewerAllowed,
  validateRoundPlan,
  verifyThreadEvent,
} from "./model-policy.ts";
const { workflow, step, wait, store, stop, within, agent } = T3;

import {
  finalPushRequest,
  nextRound,
  validateIssueState,
  validateRepoState,
  validateReviewEvidence,
  validateWorkerEvidence,
} from "./team-loop.ts";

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

const WorkerPlanSchema = Schema.Struct({
  seat: Schema.String,
  threadId: Schema.String,
  worktree: Schema.String,
  brief: Schema.String,
});

const IntegrationSchema = Schema.Struct({ commitSha: Schema.String, threadId: Schema.optional(Schema.String) });

const IssueStateSchema = Schema.Struct({
  source: Schema.String,
  key: Schema.String,
  state: Schema.String,
  observedAt: Schema.String,
  url: Schema.optional(Schema.String),
});

const RepoSchema = Schema.Struct({
  branch: Schema.String,
  headSha: Schema.String,
  clean: Schema.Boolean,
  ancestryOk: Schema.Boolean,
  uncommitted: Schema.Number,
});

const FinalAuthorizationSchema = Schema.Struct({
  authorized: Schema.Boolean,
  issueKey: Schema.String,
  commitSha: Schema.String,
  branch: Schema.String,
});

const WorkerRosterSchema = Schema.Struct({
  seat: Schema.String,
  threadId: Schema.String,
  worktree: Schema.String,
});

const WORKER_TIMEOUT = "2 hours";
const GATE_TIMEOUT = "30 minutes";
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

function callAgent(name: string, threadId: string, brief: string) {
  return within(`team-agent/${name}`, { limit: 1 }, agent.try(name, {
    thread: { threadId },
    brief,
    timeout: WORKER_TIMEOUT,
  }));
}

workflow(
  "betabattery-team-v2",
  {
    version: 1,
    payload: Schema.Struct({
      taskId: Schema.String,
      issueProject: Schema.String,
      issueKey: Schema.String,
      branch: Schema.String,
      baseSha: Schema.String,
      leader: WorkerRosterSchema,
      advisor: WorkerRosterSchema,
      reviewer: WorkerRosterSchema,
      workers: Schema.Array(WorkerRosterSchema),
      maxRounds: Schema.Number,
      dryRun: Schema.Boolean,
    }),
    concurrency: 1,
    resumeAfter: [],
  },
  Effect.fn(function* (p, run) {
    const maxRounds = Math.min(Math.max(Math.trunc(p.maxRounds), 1), MAX_ROUNDS);
    const storeKey = (suffix: string) => `betabattery/team-v2/${run.id}/${suffix}`;

    if (p.dryRun) {
      const validated = yield* step("dry/policy", {
        returns: Schema.Struct({
          leaderPlan: Schema.Boolean,
          workerEvidence: Schema.Boolean,
          review: Schema.Boolean,
          issueClosed: Schema.Boolean,
          pushAllowed: Schema.Boolean,
          seats: Schema.Array(Schema.String),
        }),
      }, Effect.sync(() => {
        const leaderSeat = DEFAULT_LEADER;
        const reviewerSeat = ADVISOR;
        const plan = validateRoundPlan({
          leaderSeat,
          workers: [{
            seat: "lunaMax",
            threadId: "dry-worker-thread",
            worktree: "/dry/worker",
            brief: "dry run",
          }],
          concurrency: 1,
          reviewSeat: reviewerSeat,
        }, SEAT_IDS);
        const workerEvidence = validateWorkerEvidence({
          workers: [{
            seat: "lunaMax",
            threadId: "dry-worker-thread",
            worktree: "/dry/worker",
            commitSha: "a".repeat(40),
            tests: [{ command: "node --test", exitCode: 0 }],
            changedFiles: ["workflows/example.ts"],
          }],
        }, [{ seat: "lunaMax", threadId: "dry-worker-thread", worktree: "/dry/worker" }]);
        const review = validateReviewEvidence({
          reviewerSeat,
          reviewerThreadId: "dry-review-thread",
          pinnedCommitSha: "a".repeat(40),
          readOnly: true,
          verdict: "approve",
          findings: [],
        }, {
          pinnedCommitSha: "a".repeat(40),
          reviewerSeat,
          leaderSeat,
          leaderThreadId: "dry-leader-thread",
          workerThreadIds: ["dry-worker-thread"],
        });
        const issue = validateIssueState({
          source: "connector:read_issue",
          key: "dry-issue",
          state: "closed",
          observedAt: new Date().toISOString(),
        }, "dry-issue");
        const push = mayPush({
          issueState: "closed",
          issueCloseAuthorized: true,
          reviewsComplete: true,
          writesIntegrated: true,
          repoClean: true,
          ancestryOk: true,
          pushCount: 0,
          commitSha: "a".repeat(40),
        });
        return {
          leaderPlan: plan.ok,
          workerEvidence: workerEvidence.ok,
          review: review.ok && reviewerAllowed(reviewerSeat, leaderSeat).ok,
          issueClosed: issue.ok && issue.closed === true,
          pushAllowed: push.ok,
          seats: SEAT_IDS.slice(),
        };
      }));
      const allOk = validated.leaderPlan && validated.workerEvidence && validated.review
        && validated.issueClosed && validated.pushAllowed;
      if (!allOk) return yield* stop("Dry-run policy validation failed");
      return yield* step("dry/finish", {
        returns: Schema.Struct({ dryRun: Schema.Boolean, taskId: Schema.String, seats: Schema.Array(Schema.String) }),
      }, Effect.succeed({ dryRun: true, taskId: p.taskId, seats: validated.seats }));
    }

    const leaderThread = p.leader.threadId;
    const leaderSeatNow = () => p.leader.seat;
    let lastCommit = p.baseSha;
    let reviewsComplete = false;
    let round = 0;
    let closed = false;
    let finalRequest: ReturnType<typeof finalPushRequest> | undefined;

    const gate = function* (name: string, expectedSeat: string, expectedThread: string, expectedWorktree: string) {
      const event = yield* wait(name, { returns: VerifySchema, timeout: GATE_TIMEOUT });
      if (Option.isNone(event)) return yield* stop(`Verification gate expired: ${name}`);
      const check = verifyThreadEvent(event.value, {
        seatId: expectedSeat as never,
        threadId: expectedThread,
        worktree: expectedWorktree,
      });
      if (!check.ok) return yield* stop(`Verification failed at ${name}: ${check.error}`);
      return event.value;
    };

    while (round < maxRounds && !closed) {
      const leaderEvent = yield* gate(
        `verify/leader/${round}`,
        leaderSeatNow(),
        leaderThread,
        p.leader.worktree,
      );
      const currentLeaderSeat = identifySeat(leaderEvent.modelSelection);
      if (currentLeaderSeat === undefined) return yield* stop("Leader seat is not one of the five allowed seats");

      const planReply = yield* callAgent(
        `leader-plan/${round}`,
        leaderThread,
        [
          "You are the Active Leader. Return only a JSON object, no prose:",
          '{"leaderSeat":"neonHigh|solXhigh","workers":[{"seat":"lunaMax|hydrogenHigh|deepseekFlashHigh","threadId":"...","worktree":"/absolute/path","brief":"..."}],"concurrency":1,"reviewSeat":"<allowed seat whose model differs from yours>"}',
          `Task: ${p.taskId}. Issue: ${p.issueKey}. Round: ${round + 1}/${maxRounds}.`,
          "Use 1-3 independent worker slices. Same-family parallel is allowed. Every worker thread and worktree is fixed by the controller.",
          "Keep worker worktrees independent and read-only during review. Do not claim a science result as passed.",
        ].join("\n"),
      );
      if (planReply.outcome !== "done") return yield* stop(`Leader plan failed: ${planReply.reason}`);
      if ((planReply.thread?.threadId ?? "") !== leaderThread) return yield* stop("Leader thread identity changed");

      let planRaw: unknown;
      try {
        planRaw = extractJson(String(planReply.value));
      } catch (error) {
        return yield* stop(`Leader plan is not valid JSON: ${String(error)}`);
      }
      const plan = validateRoundPlan(planRaw, SEAT_IDS);
      if (!plan.ok || plan.value === undefined) return yield* stop(`Round plan rejected: ${plan.error}`);
      if (plan.value.leaderSeat !== currentLeaderSeat) return yield* stop("Leader seat in plan differs from verified seat");
      if (plan.value.concurrency > plan.value.workers.length) return yield* stop("Plan concurrency exceeds worker count");

      for (const [index, worker] of plan.value.workers.entries()) {
        yield* gate(`verify/worker/${round}/${index}`, worker.seat, worker.threadId, worker.worktree);
      }

      const workerResults = yield* Effect.forEach(plan.value.workers, (worker, index) =>
        Effect.gen(function* () {
          const reply = yield* callAgent(`worker/${round}/${index}`, worker.threadId, worker.brief);
          if (reply.outcome !== "done") {
            return { ok: false, index, threadId: worker.threadId, reason: String(reply.reason) };
          }
          if ((reply.thread?.threadId ?? "") !== worker.threadId) {
            return { ok: false, index, threadId: worker.threadId, reason: "worker thread identity changed" };
          }
          return { ok: true, index, threadId: worker.threadId, reply: String(reply.value) };
        }), { concurrency: plan.value.concurrency });

      const failedWorkers = workerResults.filter((result) => !result.ok);
      if (failedWorkers.length > 0) {
        return yield* stop(
          "Worker failure requires controller evidence and seat handling; no automatic migration: "
            + failedWorkers.map((result) => `${result.threadId}: ${result.reason}`).join("; "),
        );
      }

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

      const integrationEvent = yield* wait(`integration/${round}`, { returns: IntegrationSchema, timeout: GATE_TIMEOUT });
      if (Option.isNone(integrationEvent)) return yield* stop(`Integration gate expired for round ${round}`);
      if (!/^[0-9a-f]{40}$/.test(integrationEvent.value.commitSha)) return yield* stop("Integrated commit is not a full SHA");
      lastCommit = integrationEvent.value.commitSha;

      yield* gate(`verify/reviewer/${round}`, plan.value.reviewSeat, p.reviewer.threadId, p.reviewer.worktree);
      const reviewReply = yield* callAgent(
        `review/${round}`,
        p.reviewer.threadId,
        [
          "You are a read-only reviewer on a separate thread. Do not edit files, run writes, or change the repo.",
          `Review only this round's changes at pinned commit ${lastCommit}.`,
          "Return only JSON: {\"verdict\":\"approve|changes|block\",\"findings\":[{\"severity\":\"P0|P1|P2|P3\",\"summary\":\"...\",\"evidence\":\"...\"}]}",
          `Issue: ${p.issueKey}. Task: ${p.taskId}.`,
          "Cite file paths, lines and commands. P0/P1 block; P2/P3 do not.",
        ].join("\n"),
      );
      if (reviewReply.outcome !== "done") return yield* stop(`Review failed: ${reviewReply.reason}`);
      if ((reviewReply.thread?.threadId ?? "") !== p.reviewer.threadId) return yield* stop("Reviewer thread identity changed");
      let reviewRaw: unknown;
      try {
        reviewRaw = extractJson(String(reviewReply.value));
      } catch (error) {
        return yield* stop(`Review is not valid JSON: ${String(error)}`);
      }
      const reviewRecord = reviewRaw as {
        verdict?: unknown;
        findings?: { severity?: unknown; summary?: unknown; evidence?: unknown }[];
      };
      const review = validateReviewEvidence({
        reviewerSeat: plan.value.reviewSeat,
        reviewerThreadId: p.reviewer.threadId,
        pinnedCommitSha: lastCommit,
        readOnly: true,
        verdict: reviewRecord.verdict,
        findings: Array.isArray(reviewRecord.findings)
          ? reviewRecord.findings.map((finding) => ({
            severity: finding.severity,
            summary: finding.summary,
            evidence: finding.evidence,
          }))
          : reviewRecord.findings,
      }, {
        pinnedCommitSha: lastCommit,
        reviewerSeat: plan.value.reviewSeat,
        leaderSeat: currentLeaderSeat,
        leaderThreadId: leaderThread,
        workerThreadIds: plan.value.workers.map((worker) => worker.threadId),
      });
      if (!review.ok) return yield* stop(`Review rejected: ${review.error}`);
      reviewsComplete = true;

      yield* gate(`verify/advisor/${round}`, p.advisor.seat, p.advisor.threadId, p.advisor.worktree);
      const advisorReply = yield* callAgent(
        `advice/${round}`,
        p.advisor.threadId,
        [
          "You are the Advisor. Do not dispatch, edit, or claim science passed.",
          `Review verdict at ${lastCommit}: ${JSON.stringify(reviewRaw)}`,
          "Give a short critique and any missing evidence the Leader must request.",
        ].join("\n"),
      );

      const decisionReply = yield* callAgent(
        `leader-decision/${round}`,
        leaderThread,
        [
          "You are the Active Leader. Decide the next round using worker evidence and the review.",
          `Advisor note: ${advisorReply.outcome === "done" ? String(advisorReply.value) : "unavailable"}`,
          `Review: ${JSON.stringify(reviewRaw)}`,
          "Return only JSON: {\"decision\":\"continue|close\",\"nextTasks\":[...]}",
          "Close only if the actual issue is closed and the current round is validated. Never infer a science pass from code.",
        ].join("\n"),
      );
      if (decisionReply.outcome !== "done") return yield* stop(`Leader decision failed: ${decisionReply.reason}`);
      if ((decisionReply.thread?.threadId ?? "") !== leaderThread) return yield* stop("Leader thread identity changed after decision");

      let decisionRaw: unknown;
      try {
        decisionRaw = extractJson(String(decisionReply.value));
      } catch (error) {
        return yield* stop(`Leader decision is not valid JSON: ${String(error)}`);
      }
      const decision = (decisionRaw as { decision?: unknown }).decision;
      if (decision !== "continue" && decision !== "close") return yield* stop("Leader decision is invalid");

      const issueEvent = yield* wait(`issue-state/${round}`, { returns: IssueStateSchema, timeout: ISSUE_TIMEOUT });
      if (Option.isNone(issueEvent)) return yield* stop(`Issue state read expired for round ${round}`);
      const issue = validateIssueState(issueEvent.value, p.issueKey);
      if (!issue.ok) return yield* stop(`Issue state rejected: ${issue.error}`);
      closed = issue.closed === true;

      const next = nextRound({
        round,
        maxRounds,
        issueClosed: closed,
        leaderDecision: decision,
        reviewsComplete,
      });
      if (next.action === "exhausted") return yield* stop(next.error ?? "Round budget exhausted");
      if (next.action === "close" && !closed) return yield* stop("Leader asked to close but the issue is still open");
      if (next.action === "close") break;
      round += 1;
    }

    if (!closed) return yield* stop("Team loop ended without an actually closed issue");

    const authEvent = yield* wait("final-authorization", { returns: FinalAuthorizationSchema, timeout: ISSUE_TIMEOUT });
    if (Option.isNone(authEvent)) return yield* stop("Final authorization expired");
    if (authEvent.value.authorized !== true) return yield* stop("Final push is not authorized");
    if (authEvent.value.issueKey !== p.issueKey) return yield* stop("Final authorization issue key mismatch");
    if (authEvent.value.branch !== p.branch) return yield* stop("Final authorization branch mismatch");
    if (!/^[0-9a-f]{40}$/.test(authEvent.value.commitSha)) return yield* stop("Final authorization commit is not a full SHA");

    const repoEvent = yield* wait("repo-verified", { returns: RepoSchema, timeout: GATE_TIMEOUT });
    if (Option.isNone(repoEvent)) return yield* stop("Repo verification expired");
    const repo = validateRepoState(repoEvent.value, { branch: p.branch, commitSha: authEvent.value.commitSha });
    if (!repo.ok) return yield* stop(`Repo verification rejected: ${repo.error}`);

    const pushCheck = mayPush({
      issueState: "closed",
      issueCloseAuthorized: true,
      reviewsComplete,
      writesIntegrated: true,
      repoClean: repo.ok,
      ancestryOk: repo.ok,
      pushCount: 0,
      commitSha: authEvent.value.commitSha,
    });
    if (!pushCheck.ok) return yield* stop(`Final push rejected: ${pushCheck.error}`);
    finalRequest = finalPushRequest({ branch: p.branch, commitSha: authEvent.value.commitSha, taskId: p.taskId });

    yield* step("record-final-request", { returns: Schema.String }, Effect.gen(function* () {
      yield* store.entry(storeKey("final-push-key"), Schema.String).set(finalRequest!.key);
      return finalRequest!.key;
    }));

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
      dryRun: false,
    }));
  }),
);
