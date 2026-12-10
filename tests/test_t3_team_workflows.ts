import test from "node:test";
import assert from "node:assert/strict";
import {
  ADVISOR,
  SEATS,
  SEAT_IDS,
  advisorPlan,
  identifySeat,
  idempotencyKey,
  leaderQuotaDecision,
  mayPush,
  quotaDecision,
  retryBudget,
  reviewerAllowed,
  validateRoundPlan,
  verifyThreadEvent,
  workerMigration,
  workerOrder,
} from "../workflows/model-policy.ts";
import {
  nextRound,
  validateIssueState,
  validateRepoState,
  validateReviewEvidence,
  validateWorkerEvidence,
} from "../workflows/team-loop.ts";
import {
  bridgeSignalPayload,
  ordinaryWaitPlan,
  parseJobId,
  parseSacctOutput,
  signalCommand,
  terminalVerificationPlan,
} from "../workflows/slurm-bridge.ts";

const SHA = "a".repeat(40);

test("exactly five allowed seats and no silent defaults", () => {
  assert.deepEqual(SEAT_IDS, ["solXhigh", "neonHigh", "lunaMax", "hydrogenHigh", "deepseekFlashHigh"]);
  for (const id of SEAT_IDS) {
    assert.equal(identifySeat({ instanceId: SEATS[id].instanceId, model: SEATS[id].model, options: SEATS[id].options }), id);
  }
  assert.equal(identifySeat({ instanceId: "claudeAgent", model: "deepseek-v4-flash", options: [{ id: "effort", value: "low" }] }), undefined);
  assert.equal(identifySeat({ instanceId: "codex", model: "gpt-6-luna", options: [{ id: "reasoningEffort", value: "high" }] }), undefined);
  assert.equal(identifySeat({ instanceId: "codex", model: "gpt-6.2-sol", options: [{ id: "reasoningEffort", value: "high" }] }), undefined);
  assert.equal(identifySeat({ instanceId: "antigravity", model: "gemini-4-hydrogen", options: [{ id: "thought_level", value: "high" }, { id: "extra", value: "x" }] }), undefined);
});

test("worker priority and quota migration never invent a paid fallback", () => {
  assert.deepEqual(workerOrder(["deepseekFlashHigh", "hydrogenHigh", "lunaMax", "solXhigh"]), ["lunaMax", "hydrogenHigh", "deepseekFlashHigh"]);
  assert.deepEqual(workerMigration("lunaMax", ["lunaMax", "hydrogenHigh", "deepseekFlashHigh"]), { action: "switch", seatId: "hydrogenHigh" });
  assert.deepEqual(workerMigration("hydrogenHigh", ["hydrogenHigh"]), { action: "park", reason: "no allowed worker seat is available; park durable wait" });
  assert.equal(workerMigration("lunaMax", ["neonHigh"]).action, "park");
});

test("quota thresholds <=5h sleep, >5h heuristic switch, unknown awaits", () => {
  assert.equal(quotaDecision({ kind: "other", resetKnown: false }).action, "hold");
  assert.deepEqual(quotaDecision({ kind: "quota", resetKnown: false }), { action: "await-signal", reason: "reset time unknown; do not guess, await external signal" });
  assert.deepEqual(quotaDecision({ kind: "quota", resetKnown: true, resetHours: 5 }), { action: "durable-sleep", seconds: 18000 });
  assert.deepEqual(quotaDecision({ kind: "quota", resetKnown: true, resetHours: 4.5 }), { action: "durable-sleep", seconds: 16200 });
  const weekly = quotaDecision({ kind: "quota", resetKnown: true, resetHours: 30 });
  assert.equal(weekly.action, "switch-model");
  if (weekly.action === "switch-model") assert.match(weekly.reason, /heuristic/);
  assert.equal(quotaDecision({ kind: "quota", resetKnown: true, resetHours: 30, allUnavailable: true }).action, "park");
  assert.equal(quotaDecision({ kind: "quota", resetKnown: true, resetHours: -1 }).action, "await-signal");
});

test("leader and advisor switches stay inside the five seats", () => {
  const neon = leaderQuotaDecision("neonHigh", { kind: "quota", resetKnown: true, resetHours: 20 });
  assert.equal(neon.action, "switch-model");
  if (neon.action === "switch-model") assert.equal(neon.replacement, "solXhigh");
  const sol = leaderQuotaDecision("solXhigh", { kind: "quota", resetKnown: true, resetHours: 20 });
  if (sol.action === "switch-model") assert.equal(sol.replacement, "neonHigh");
  assert.equal(leaderQuotaDecision("neonHigh", { kind: "quota", resetKnown: false }).action, "await-signal");

  const normal = advisorPlan({ solWeeklyBlocked: false, neonAvailable: true, leaderSeat: "neonHigh" });
  assert.equal(normal.seatId, ADVISOR);
  assert.equal(normal.fallbackUsed, false);
  assert.equal(normal.independent, true);
  const fallback = advisorPlan({ solWeeklyBlocked: true, neonAvailable: true, leaderSeat: "neonHigh" });
  assert.equal(fallback.seatId, "neonHigh");
  assert.equal(fallback.fallbackUsed, true);
  assert.equal(fallback.independent, false);
  assert.equal(advisorPlan({ solWeeklyBlocked: true, neonAvailable: false, leaderSeat: "neonHigh" }).action, "park");
  const solLeader = advisorPlan({ solWeeklyBlocked: false, neonAvailable: true, leaderSeat: "solXhigh" });
  assert.equal(solLeader.independent, false, "same model must not be called independent");
});

test("reviewer model must differ from the current leader; no rigid family rule", () => {
  assert.equal(reviewerAllowed("neonHigh", "solXhigh").ok, true);
  assert.equal(reviewerAllowed("lunaMax", "solXhigh").ok, true);
  assert.equal(reviewerAllowed("solXhigh", "solXhigh").ok, false);
  assert.match(reviewerAllowed("solXhigh", "solXhigh").error ?? "", /differ/);
  assert.equal(reviewerAllowed("notASeat", "solXhigh").ok, false);
});

test("round plans validate seats, concurrency, unique threads and review independence", () => {
  const worker = { seat: "lunaMax", threadId: "t1", worktree: "/work/w1", brief: "do slice" };
  const valid = validateRoundPlan({ leaderSeat: "neonHigh", workers: [worker], concurrency: 1, reviewSeat: "solXhigh" }, SEAT_IDS as unknown as string[]);
  assert.equal(valid.ok, true);
  const sameReview = validateRoundPlan({ leaderSeat: "neonHigh", workers: [worker], concurrency: 1, reviewSeat: "neonHigh" }, SEAT_IDS as unknown as string[]);
  assert.equal(sameReview.ok, false);
  const badSeat = validateRoundPlan({ leaderSeat: "neonHigh", workers: [{ ...worker, seat: "neonHigh" }], concurrency: 1, reviewSeat: "solXhigh" }, SEAT_IDS as unknown as string[]);
  assert.equal(badSeat.ok, false);
  const badConcurrency = validateRoundPlan({ leaderSeat: "neonHigh", workers: [worker], concurrency: 2, reviewSeat: "solXhigh" }, SEAT_IDS as unknown as string[]);
  assert.equal(badConcurrency.ok, false);
  const duplicate = validateRoundPlan({ leaderSeat: "neonHigh", workers: [worker, { ...worker, seat: "hydrogenHigh" }], concurrency: 2, reviewSeat: "solXhigh" }, SEAT_IDS as unknown as string[]);
  assert.equal(duplicate.ok, false);
  const unavailable = validateRoundPlan({ leaderSeat: "neonHigh", workers: [worker], concurrency: 1, reviewSeat: "solXhigh" }, ["neonHigh"] as unknown as string[]);
  assert.equal(unavailable.ok, false);
});

test("thread verification fails closed on model, thread or worktree drift", () => {
  const event = {
    threadId: "thread-1",
    worktree: "/work/one",
    modelSelection: { instanceId: "antigravity", model: "gemini-4-neon", options: [{ id: "thought_level", value: "high" }] },
    checkedAt: "2026-12-10T12:00:00Z",
    source: "t3_thread_configure:read",
  };
  assert.equal(verifyThreadEvent(event, { seatId: "neonHigh" as never, threadId: "thread-1", worktree: "/work/one" }).ok, true);
  assert.equal(verifyThreadEvent({ ...event, threadId: "thread-2" }, { threadId: "thread-1" }).ok, false);
  assert.equal(verifyThreadEvent({ ...event, worktree: "relative" }, {}).ok, false);
  assert.equal(verifyThreadEvent({ ...event, checkedAt: "not-a-date" }, {}).ok, false);
  assert.equal(verifyThreadEvent({ ...event, modelSelection: { instanceId: "antigravity", model: "gemini-4-neon", options: [{ id: "thought_level", value: "low" }] } }, {}).ok, false);
});

test("worker evidence is pinned, same-thread, same-worktree and test-backed", () => {
  const expected = [{ seat: "lunaMax", threadId: "w1", worktree: "/work/w1" }];
  const good = {
    workers: [{ seat: "lunaMax", threadId: "w1", worktree: "/work/w1", commitSha: SHA, tests: [{ command: "node --test", exitCode: 0 }], changedFiles: ["a.ts"] }],
  };
  assert.equal(validateWorkerEvidence(good, expected).ok, true);
  assert.equal(validateWorkerEvidence({ workers: [{ ...good.workers[0], tests: [] }] }, expected).ok, false);
  assert.equal(validateWorkerEvidence({ workers: [{ ...good.workers[0], threadId: "w2" }] }, expected).ok, false);
  assert.equal(validateWorkerEvidence({ workers: [{ ...good.workers[0], worktree: "/work/other" }] }, expected).ok, false);
  assert.equal(validateWorkerEvidence({ workers: [{ ...good.workers[0], commitSha: "abc" }] }, expected).ok, false);
});

test("review evidence requires read-only, pinned commit, separate thread and valid findings", () => {
  const expected = { pinnedCommitSha: SHA, reviewerSeat: "solXhigh", leaderSeat: "neonHigh", leaderThreadId: "leader", workerThreadIds: ["w1"] };
  const good = {
    reviewerSeat: "solXhigh",
    reviewerThreadId: "reviewer",
    pinnedCommitSha: SHA,
    readOnly: true,
    verdict: "approve",
    findings: [],
  };
  assert.equal(validateReviewEvidence(good, expected).ok, true);
  assert.equal(validateReviewEvidence({ ...good, readOnly: false }, expected).ok, false);
  assert.equal(validateReviewEvidence({ ...good, pinnedCommitSha: "b".repeat(40) }, expected).ok, false);
  assert.equal(validateReviewEvidence({ ...good, reviewerThreadId: "leader" }, expected).ok, false);
  assert.equal(validateReviewEvidence({ ...good, reviewerThreadId: "w1" }, expected).ok, false);
  assert.equal(validateReviewEvidence({ ...good, findings: [{ severity: "P9", summary: "x", evidence: "y" }] }, expected).ok, false);
});

test("issue state must be a real connector read, not a model claim", () => {
  const read = { source: "connector:read_issue", key: "42", state: "closed", observedAt: "2026-12-10T12:00:00Z" };
  assert.equal(validateIssueState(read, "42").ok, true);
  assert.equal(validateIssueState(read, "42").closed, true);
  assert.equal(validateIssueState({ ...read, source: "leader-claim" }, "42").ok, false);
  assert.equal(validateIssueState({ ...read, key: "41" }, "42").ok, false);
  assert.equal(validateIssueState({ ...read, state: "in-progress" }, "42").ok, false);
});

test("closed loop needs closure, authorization, reviews, integration, clean tree and no duplicate push", () => {
  const base = {
    issueState: "closed",
    issueCloseAuthorized: true,
    reviewsComplete: true,
    writesIntegrated: true,
    repoClean: true,
    ancestryOk: true,
    pushCount: 0,
    commitSha: SHA,
  };
  assert.equal(mayPush(base).ok, true);
  assert.equal(mayPush({ ...base, issueState: "open" }).ok, false);
  assert.equal(mayPush({ ...base, issueCloseAuthorized: false }).ok, false);
  assert.equal(mayPush({ ...base, reviewsComplete: false }).ok, false);
  assert.equal(mayPush({ ...base, writesIntegrated: false }).ok, false);
  assert.equal(mayPush({ ...base, repoClean: false }).ok, false);
  assert.equal(mayPush({ ...base, ancestryOk: false }).ok, false);
  assert.equal(mayPush({ ...base, pushCount: 1 }).ok, false);
  assert.equal(mayPush({ ...base, commitSha: "abc" }).ok, false);
});

test("round close requires actual closure and completed reviews", () => {
  assert.deepEqual(nextRound({ round: 0, maxRounds: 3, issueClosed: true, leaderDecision: "close", reviewsComplete: true }), { action: "close" });
  assert.equal(nextRound({ round: 0, maxRounds: 3, issueClosed: false, leaderDecision: "close", reviewsComplete: true }).action, "continue");
  assert.equal(nextRound({ round: 0, maxRounds: 3, issueClosed: true, leaderDecision: "close", reviewsComplete: false }).action, "continue");
  assert.equal(nextRound({ round: 2, maxRounds: 3, issueClosed: false, leaderDecision: "continue", reviewsComplete: true }).action, "exhausted");
});

test("repo verification and final push request are single-shot and non-force", () => {
  const event = { branch: "feat/t3-team-workflow", headSha: SHA, clean: true, ancestryOk: true, uncommitted: 0 };
  assert.equal(validateRepoState(event, { branch: "feat/t3-team-workflow", commitSha: SHA }).ok, true);
  assert.equal(validateRepoState({ ...event, clean: false }, { branch: "feat/t3-team-workflow", commitSha: SHA }).ok, false);
  assert.equal(validateRepoState({ ...event, uncommitted: 1 }, { branch: "feat/t3-team-workflow", commitSha: SHA }).ok, false);
  const request = { action: "push" as const, branch: "feat/t3-team-workflow", commitSha: SHA, force: false as const, key: "task/final-push/" + SHA };
  assert.equal(request.force, false);
});

test("idempotency keys are stable and safe; retries are bounded", () => {
  assert.equal(idempotencyKey(["task/1", 2, "evidence update"]), "task-1/2/evidence-update");
  assert.equal(idempotencyKey(["task/1", 2, "evidence update"]), idempotencyKey(["task/1", 2, "evidence update"]));
  assert.equal(retryBudget(0).allow, true);
  assert.equal(retryBudget(1).allow, false);
  assert.match(retryBudget(0).note, /built-in/);
});

test("Slurm bridge verifies existing terminal jobs without submitting or cancelling", () => {
  assert.equal(parseJobId("12345").ok, true);
  assert.equal(parseJobId("12345_7").ok, true);
  assert.equal(parseJobId("12345; rm -rf /").ok, false);
  assert.equal(parseJobId("$(id)").ok, false);

  const noSacct = terminalVerificationPlan("12345", { sacct: false, squeueWait: true });
  assert.equal(noSacct.ok, false);
  const withSacct = terminalVerificationPlan("12345", { sacct: true, squeueWait: false });
  assert.equal(withSacct.ok, true);
  if (withSacct.ok) assert.deepEqual(withSacct.command, ["sacct", "-n", "-P", "-j", "12345", "--format=JobIDRaw,State,ExitCode"]);

  assert.equal(ordinaryWaitPlan("12345", { sacct: true, squeueWait: false }).ok, false);
  const waitPlan = ordinaryWaitPlan("12345", { sacct: true, squeueWait: true });
  assert.equal(waitPlan.ok, true);
  if (waitPlan.ok) assert.deepEqual(waitPlan.command, ["squeue", "--wait", "12345"]);

  const parsed = parseSacctOutput("12345|COMPLETED|0:0\n12345.batch|COMPLETED|0:0\n");
  assert.equal(parsed.ok, true);
  assert.equal(parsed.rows?.[0].terminal, true);
  assert.equal(parseSacctOutput("12345|RUNNING|0:0").rows?.[0].terminal, false);
  assert.equal(parseSacctOutput("").ok, false);

  assert.throws(() => bridgeSignalPayload({ jobId: "12345", state: "RUNNING", exitCode: "0:0" }), /non-terminal/);
  assert.deepEqual(bridgeSignalPayload({ jobId: "12345", state: "FAILED", exitCode: "1:0" }), {
    event: "slurm-terminal", jobId: "12345", state: "FAILED", exitCode: "1:0", terminal: true,
  });
  assert.throws(() => signalCommand({ runId: "run;bad", waitName: "w", payload: {} }), /unsafe/);
});
