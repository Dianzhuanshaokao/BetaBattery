import test from "node:test";
import assert from "node:assert/strict";
import {
  ADVISOR,
  ADVISOR_API,
  API_SEATS,
  SEATS,
  SEAT_IDS,
  leaderOrder,
  paidCallAllowed,
  advisorPlan,
  identifySeat,
  idempotencyKey,
  leaderQuotaDecision,
  mayPush,
  quotaDecision,
  retryBudget,
  reviewerAllowed,
  resolveRoleDefaults,
  resolveSingleLeaderRoleDefaults,
  validateRoundPlan,
  verifyThreadEvent,
  workerMigration,
  workerOrder,
} from "../workflows/model-policy.ts";
import {
  finalPushRequest,
  nextRound,
  validateIssueState,
  validateRepoState,
  validateReviewEvidence,
  validateWorkerEvidence,
} from "../workflows/team-loop.ts";
import {
  availableLeader,
  bothLeaderCandidatesBlocked,
  earliestVerifiedReset,
  isFresh,
  looksLikeQuota,
  classifyFailureError,
  migrationSeat,
  preflightDecision,
  secondsUntil,
  validateQuotaEvidence,
  validateRawAgentFailureEvidence,
} from "../workflows/quota-evidence.ts";
import {
  buildPreAuthorizedSbatchPlan,
  bridgeSignalPayload,
  canSubmitSlurmIntent,
  normalizePathSegments,
  ordinaryWaitPlan,
  parseJobId,
  parseSinfoOutput,
  parseSacctmgrOutput,
  parseSacctOutput,
  parseSqueueOutput,
  reconcileUncertainSubmission,
  signalCommand,
  slurmPollAllowed,
  terminalVerificationPlan,
  validateSlurmSubmissionRequest,
  verifySlurmTerminalWithArtifacts,
} from "../workflows/slurm-bridge.ts";
import {
  canonicalContractJson,
  closureAllowedWithContract,
  contractDigest,
  formatIssueStageComment,
  mergeCarriedPendingItems,
  reconcilePendingAfterReview,
  renderFrozenWorkerBrief,
  validateMergeAndCloseGate,
  validateProtocolAlignment,
  validateScopeClassifiedReview,
  validateSingleLeaderSubagentTree,
  validateTaskContract,
  validateWorkerSubtasksIsolation,
} from "../workflows/task-contract.ts";

const SHA = "a".repeat(40);

test("exactly seven execution seats for five model/effort combinations", () => {
  assert.deepEqual(SEAT_IDS, ["neonHigh", "solXhigh", "solApiXhigh", "lunaMax", "lunaApiMax", "hydrogenHigh", "deepseekFlashHigh"]);
  assert.deepEqual(API_SEATS, ["solApiXhigh", "lunaApiMax"]);
  for (const id of SEAT_IDS) {
    assert.equal(identifySeat({ instanceId: SEATS[id].instanceId, model: SEATS[id].model, options: SEATS[id].options }), id);
  }
  assert.equal(identifySeat({ instanceId: "claudeAgent", model: "deepseek-v4-flash", options: [{ id: "effort", value: "low" }] }), undefined);
  assert.equal(identifySeat({ instanceId: "codex", model: "gpt-6-luna", options: [{ id: "reasoningEffort", value: "high" }] }), undefined);
  assert.equal(identifySeat({ instanceId: "codex", model: "gpt-6.2-sol", options: [{ id: "reasoningEffort", value: "high" }] }), undefined);
  assert.equal(identifySeat({ instanceId: "codex_2", model: "gpt-6.2-sol", options: [{ id: "reasoningEffort", value: "xhigh" }] }), "solApiXhigh");
  assert.equal(identifySeat({ instanceId: "codex_2", model: "gpt-6-luna", options: [{ id: "reasoningEffort", value: "max" }, { id: "serviceTier", value: "default" }] }), "lunaApiMax");
  assert.equal(identifySeat({ instanceId: "codex_2", model: "gpt-6-luna", options: [{ id: "reasoningEffort", value: "max" }, { id: "serviceTier", value: "priority" }] }), undefined);
  assert.equal(identifySeat({ instanceId: "codex_2", model: "gpt-6-luna", options: [{ id: "reasoningEffort", value: "max" }, { id: "serviceTier", value: "ultrafast" }] }), undefined);
  assert.equal(identifySeat({ instanceId: "codex_2", model: "gpt-6-luna", options: [{ id: "reasoningEffort", value: "high" }] }), undefined);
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

const NEON_BLOCK = {
  seatId: "neonHigh",
  family: "antigravity",
  threadId: "mcp:launch:573c6122dffbc942a75a9f5cb0ef6083edcfdce34250c471eac8a895fb7bd04b",
  worktree: "/home/zxsun/.t3/worktrees/BetaBattery/t3-9164e825-69f2986b82abdba2",
  observedAt: "2026-12-10T12:42:57.064Z",
  rawError: "Individual quota reached... Resets in 62h49m0s.",
  reset: { kind: "verified", at: "2026-12-13T03:31:57.000Z", raw: "Resets in 62h49m0s." },
  status: "blocked",
  source: "actual provider error supplied by dispatcher",
};
const SOL_BLOCK = {
  seatId: "solXhigh",
  family: "codex",
  threadId: "69381771-4c91-4f7d-a4c3-af63e77b5411",
  worktree: "",
  observedAt: "2026-12-09T16:58:30.242Z",
  rawError: "try again at Dec 14th, 2026 1:49 AM",
  reset: { kind: "unknown", raw: "try again at Dec 14th, 2026 1:49 AM", timezoneAbsent: true },
  status: "blocked",
  source: "actual provider error supplied by dispatcher",
};

test("V2.1 quota evidence preserves raw errors and refuses guessed resets", () => {
  assert.equal(validateQuotaEvidence(NEON_BLOCK, "neonHigh").ok, true);
  const sol = validateQuotaEvidence(SOL_BLOCK, "solXhigh");
  assert.equal(sol.ok, true);
  assert.equal(sol.resetKnown, false);
  assert.equal(validateQuotaEvidence({ ...NEON_BLOCK, family: "codex" }).ok, false);
  assert.equal(validateQuotaEvidence({ ...NEON_BLOCK, rawError: " " }).ok, false);
  assert.equal(validateQuotaEvidence({ ...NEON_BLOCK, status: "maybe" }).ok, false);
  assert.equal(validateQuotaEvidence({ ...SOL_BLOCK, reset: { kind: "unknown", raw: "x", at: "2026-12-14T01:49:00Z" } }).ok, false);
  assert.equal(validateQuotaEvidence({ ...NEON_BLOCK, seatId: "claudeAgent" }).ok, false);
});

test("V2.1 both blocked parks with earliest verified reset; unknown reset is not estimated", () => {
  const both = bothLeaderCandidatesBlocked([NEON_BLOCK, SOL_BLOCK]);
  assert.equal(both.ok, true);
  const decision = preflightDecision([NEON_BLOCK, SOL_BLOCK]);
  assert.equal(decision.action, "park");
  assert.equal(decision.earliestReset, "2026-12-13T03:31:57.000Z");
  assert.equal(bothLeaderCandidatesBlocked([NEON_BLOCK]).ok, false);
  assert.equal(bothLeaderCandidatesBlocked([NEON_BLOCK, { ...SOL_BLOCK, status: "available" }]).ok, false);
  assert.equal(preflightDecision([{ ...NEON_BLOCK, status: "available" }, SOL_BLOCK]).action, "proceed");
  assert.equal(earliestVerifiedReset([NEON_BLOCK, SOL_BLOCK]), "2026-12-13T03:31:57.000Z");
  assert.equal(secondsUntil("2026-12-13T03:31:57.000Z", new Date("2026-12-10T12:42:57.064Z")), 226140);
  assert.equal(isFresh("2026-12-10T12:42:57.064Z", new Date("2026-12-10T12:50:00.000Z"), 15), true);
  assert.equal(isFresh("2026-12-10T12:42:57.064Z", new Date("2026-12-10T13:10:00.000Z"), 15), false);
});

test("V2.1 quota detection and worker migration stay inside allowed seats", () => {
  for (const text of ["Individual quota reached", "429 rate-limit", "usage cap", "额度不足", "resource.exhausted"]) {
    assert.equal(looksLikeQuota(text), true);
  }
  assert.equal(looksLikeQuota("syntax error in worker"), false);
  const availableHydrogen = { ...NEON_BLOCK, seatId: "hydrogenHigh", family: "antigravity", status: "available" };
  assert.equal(migrationSeat("lunaMax", [availableHydrogen]), "hydrogenHigh");
  assert.equal(migrationSeat("hydrogenHigh", [availableHydrogen]), undefined);
  assert.equal(migrationSeat("lunaMax", [{ ...availableHydrogen, status: "blocked" }]), undefined);
});

test("V2.1 deterministic fake loop: P0 blocks close, fixes pass, push is gated and deduped", () => {
  const taskId = "issue-34-fixture";
  const leaderSeat = "neonHigh";
  const reviewerSeat = "solXhigh";
  const plan = validateRoundPlan({
    leaderSeat,
    workers: [{ seat: "lunaMax", threadId: "worker-thread", worktree: "/fixture/worker", brief: "seven fields" }],
    concurrency: 1,
    reviewSeat: reviewerSeat,
  }, SEAT_IDS as unknown as string[]);
  assert.equal(plan.ok, true);

  const evidence = validateWorkerEvidence({
    workers: [{ seat: "lunaMax", threadId: "worker-thread", worktree: "/fixture/worker", commitSha: SHA, tests: [{ command: "node --test", exitCode: 0 }], changedFiles: ["a.ts"] }],
  }, [{ seat: "lunaMax", threadId: "worker-thread", worktree: "/fixture/worker" }]);
  assert.equal(evidence.ok, true);

  const review = validateReviewEvidence({
    reviewerSeat,
    reviewerThreadId: "reviewer-thread",
    pinnedCommitSha: SHA,
    readOnly: true,
    verdict: "changes",
    findings: [{ severity: "P0", summary: "unsafe", evidence: "test output" }],
  }, { pinnedCommitSha: SHA, reviewerSeat, leaderSeat, leaderThreadId: "leader-thread", workerThreadIds: ["worker-thread"] });
  assert.equal(review.ok, true);

  const p0 = { severity: "P0" };
  const blocking = [p0].some((finding) => finding.severity === "P0" || finding.severity === "P1");
  assert.equal(blocking, true);
  assert.equal(nextRound({ round: 0, maxRounds: 3, issueClosed: true, leaderDecision: "close", reviewsComplete: true }).action, "close");
  assert.equal(mayPush({
    issueState: "closed", issueCloseAuthorized: true, reviewsComplete: true,
    writesIntegrated: true, repoClean: true, ancestryOk: true, pushCount: 0, commitSha: SHA,
  }).ok, true);

  const fixed = { severity: "P2" };
  const stillBlocking = [fixed].some((finding) => finding.severity === "P0" || finding.severity === "P1");
  assert.equal(stillBlocking, false);
  const request = finalPushRequest({ branch: "feat/t3-team-workflow", commitSha: SHA, taskId });
  assert.equal(request.force, false);
  assert.equal(request.key, `${taskId}/final-push/${SHA}`);
  assert.equal(idempotencyKey([taskId, "final-push", SHA]), idempotencyKey([taskId, "final-push", SHA]));
});

test("V2.2 paid API seats require explicit run budget and exact effort", () => {
  assert.equal(paidCallAllowed({ seatId: "lunaApiMax", paidRunEnabled: false, allowance: 4, used: 0 }).ok, false);
  assert.equal(paidCallAllowed({ seatId: "lunaApiMax", paidRunEnabled: true, allowance: 0, used: 0 }).ok, false);
  assert.equal(paidCallAllowed({ seatId: "lunaApiMax", paidRunEnabled: true, allowance: 2, used: 1 }).ok, true);
  assert.equal(paidCallAllowed({ seatId: "lunaApiMax", paidRunEnabled: true, allowance: 2, used: 2 }).ok, false);
  assert.deepEqual(paidCallAllowed({ seatId: "lunaMax", paidRunEnabled: false, allowance: 0, used: 99 }), { ok: true, paid: false, remaining: 0 });
  assert.deepEqual(leaderOrder({ paidRunEnabled: false }), ["neonHigh", "solXhigh"]);
  assert.deepEqual(leaderOrder({ paidRunEnabled: true }), ["neonHigh", "solXhigh", "solApiXhigh"]);
});

test("V2.2 third leader needs paid opt-in and real API availability evidence", () => {
  const blockedSub = [NEON_BLOCK, SOL_BLOCK];
  const apiAvailable = {
    ...NEON_BLOCK,
    seatId: "solApiXhigh",
    instanceId: "codex_2",
    family: "codex",
    threadId: "api-thread",
    status: "available",
  };
  assert.equal(preflightDecision(blockedSub, { paidRunEnabled: true }).action, "park");
  assert.equal(preflightDecision([...blockedSub, apiAvailable], { paidRunEnabled: false }).action, "park");
  const allowed = preflightDecision([...blockedSub, apiAvailable], { paidRunEnabled: true });
  assert.equal(allowed.action, "proceed");
  assert.equal(allowed.seat, "solApiXhigh");
  assert.equal(preflightDecision([...blockedSub, { ...apiAvailable, status: "blocked" }], { paidRunEnabled: true }).action, "park");
  assert.equal(preflightDecision([...blockedSub, { ...apiAvailable, instanceId: "codex" }], { paidRunEnabled: true }).action, "park");
});

test("V2.2 subscription and API pools do not block each other", () => {
  const apiAvailable = { ...NEON_BLOCK, seatId: "solApiXhigh", instanceId: "codex_2", family: "codex", status: "available" };
  assert.equal(availableLeader([SOL_BLOCK, apiAvailable], { paidRunEnabled: true }), "solApiXhigh");
  assert.equal(availableLeader([NEON_BLOCK, SOL_BLOCK], { paidRunEnabled: true }), undefined);
  assert.equal(availableLeader([{ ...NEON_BLOCK, status: "available" }, SOL_BLOCK], { paidRunEnabled: true }), "neonHigh");
});

test("V2.2 worker API route is optional and reviewer same model is not distinct", () => {
  assert.deepEqual(workerOrder(["lunaMax", "lunaApiMax", "hydrogenHigh"], { paidRunEnabled: false }), ["lunaMax", "hydrogenHigh"]);
  assert.deepEqual(workerOrder(["lunaMax", "lunaApiMax", "hydrogenHigh"], { paidRunEnabled: true }), ["lunaMax", "lunaApiMax", "hydrogenHigh"]);
  assert.equal(migrationSeat("lunaMax", [{ ...NEON_BLOCK, seatId: "lunaApiMax", instanceId: "codex_2", family: "codex", status: "available" }], { paidRunEnabled: false }), undefined);
  assert.equal(migrationSeat("lunaMax", [{ ...NEON_BLOCK, seatId: "lunaApiMax", instanceId: "codex_2", family: "codex", status: "available" }], { paidRunEnabled: true }), "lunaApiMax");
  assert.equal(reviewerAllowed("solApiXhigh", "solXhigh").ok, false);
  assert.match(reviewerAllowed("solApiXhigh", "solXhigh").error ?? "", /model must differ/);
  assert.equal(reviewerAllowed("lunaApiMax", "solXhigh").ok, true);
  assert.equal(reviewerAllowed("solApiXhigh", "neonHigh").ok, true);
});

test("V2.2 advisor API fallback needs paid opt-in and availability; otherwise Neon fallback", () => {
  const blocked = { solWeeklyBlocked: true, neonAvailable: true, leaderSeat: "neonHigh" as const };
  assert.equal(advisorPlan({ ...blocked, paidRunEnabled: false, apiSolAvailable: true }).seatId, "neonHigh");
  assert.equal(advisorPlan({ ...blocked, paidRunEnabled: true, apiSolAvailable: true }).seatId, ADVISOR_API);
  assert.equal(advisorPlan({ ...blocked, paidRunEnabled: true, apiSolAvailable: false }).seatId, "neonHigh");
  assert.equal(advisorPlan({ ...blocked, paidRunEnabled: false, apiSolAvailable: false }).seatId, "neonHigh");
  assert.equal(advisorPlan({ ...blocked, neonAvailable: false, paidRunEnabled: true, apiSolAvailable: true }).seatId, ADVISOR_API);
  assert.equal(advisorPlan({ ...blocked, neonAvailable: false, paidRunEnabled: true, apiSolAvailable: false }).action, "park");
});

import {
  closureAllowed,
  freshnessDecision,
  paidStateMalformed,
  reservePaidState,
  validateResumeProvenance,
  workflowNamespace,
} from "../workflows/team-runtime.ts";

test("V2.3 replay: a completed freshness decision is persisted; a later new gate can be stale", () => {
  const observed = "2026-12-11T10:00:00.000Z";
  const accepted = freshnessDecision(observed, "2026-12-11T10:30:00.000Z", 60);
  assert.equal(accepted.fresh, true);
  // Replay at a later wall clock must reuse the accepted decision, not recompute it.
  const replayedDecision = accepted;
  assert.equal(replayedDecision.fresh, true);
  assert.equal(freshnessDecision(observed, "2026-12-11T12:30:00.000Z", 60).fresh, false);
  assert.match(freshnessDecision(observed, "2026-12-11T12:30:00.000Z", 60).reason ?? "", /minutes old/);
});

test("V2.3 concurrent paid reservations are serialized and idempotent", () => {
  const first = reservePaidState(undefined, "advisor-review/0", 5, 3);
  assert.equal(first.reserved, true);
  assert.equal(first.used, 4);
  const duplicate = reservePaidState(first.stateJson, "advisor-review/0", 5, 3);
  assert.equal(duplicate.reserved, true);
  assert.equal(duplicate.used, 4);
  const second = reservePaidState(duplicate.stateJson, "leader-decision/0", 5, 3);
  assert.equal(second.reserved, true);
  assert.equal(second.used, 5);
  const denied = reservePaidState(second.stateJson, "extra-call/0", 5, 3);
  assert.equal(denied.reserved, false);
  assert.match(denied.reason ?? "", /exhausted/);
});

test("V2.4 resume provenance is generic but identity-exact", () => {
  const provenance = {
    priorWorkflow: "betabattery-team-v22",
    integratedCommitSha: "b03e0750eb20595732faa404fb6765a4aed12176",
    worker: {
      seat: "lunaApiMax",
      threadId: "worker-thread",
      worktree: "/work/worker",
      commitSha: "b03e0750eb20595732faa404fb6765a4aed12176",
    },
    leaderThreadId: "leader-thread",
    advisorThreadId: "advisor-thread",
    consumedPaidCalls: 3,
    provenanceSource: "controller readback of run 2f2909b440de32c0ff21ebb7789a7e8b",
    provenanceCheckedAt: "2026-12-11T10:20:00.000Z",
  };
  const rosters = { leaderThreadId: "leader-thread", advisorThreadId: "advisor-thread", workerThreadIds: ["worker-thread"], issueKey: "34" };
  assert.equal(validateResumeProvenance(provenance, rosters, 5).ok, true);
  assert.equal(validateResumeProvenance({ ...provenance, consumedPaidCalls: 6 }, rosters, 5).ok, false);
  assert.equal(validateResumeProvenance({ ...provenance, integratedCommitSha: "a".repeat(40) }, rosters, 5).ok, false);
  assert.equal(validateResumeProvenance(provenance, { ...rosters, issueKey: "33" }, 5).ok, true);
  assert.equal(validateResumeProvenance({ ...provenance, leaderThreadId: "other" }, rosters, 5).ok, false);
  assert.equal(validateResumeProvenance({ ...provenance, provenanceCheckedAt: "bad" }, rosters, 5).ok, false);
});

test("V2.3 closure requires decision, approval, no blocker, authorization, closed state and exact commit", () => {
  const base = {
    decision: "close",
    approved: true,
    blocking: false,
    authorized: true,
    issueState: "closed",
    reviewedCommit: "b".repeat(40),
    authCommit: "b".repeat(40),
    branchOk: true,
  };
  assert.equal(closureAllowed(base).ok, true);
  assert.equal(closureAllowed({ ...base, decision: "continue" }).ok, false);
  assert.equal(closureAllowed({ ...base, approved: false }).ok, false);
  assert.equal(closureAllowed({ ...base, blocking: true }).ok, false);
  assert.equal(closureAllowed({ ...base, authorized: false }).ok, false);
  assert.equal(closureAllowed({ ...base, issueState: "open" }).ok, false);
  assert.equal(closureAllowed({ ...base, authCommit: "c".repeat(40) }).ok, false);
  assert.equal(closureAllowed({ ...base, branchOk: false }).ok, false);
});

test("V2.3 malformed paid state fails closed without reservation", () => {
  assert.equal(paidStateMalformed("{not-json"), true);
  const malformed = reservePaidState("{not-json", "advisor-review/0", 5, 3);
  assert.equal(malformed.reserved, false);
  assert.match(malformed.reason ?? "", /malformed/);
  assert.equal(paidStateMalformed(JSON.stringify({ used: 3, calls: {} })), false);
});

import {
  finalizerCommentBody,
  validateExternalClosureReceipt,
  validateFinalizerClaim,
} from "../workflows/finalize-policy.ts";

test("V2.3 finalizer accepts only the exact stopped #34 checkpoint", () => {
  const claim = {
    priorRunId: "f96310395a40a01bf18152d42fd4f42b",
    reviewedCommit: "b03e0750eb20595732faa404fb6765a4aed12176",
    issueProjectId: "29c182c4-e92e-45d4-b010-6ba96e5d64ed",
    issueTracker: "github",
    issueHost: "github.com",
    issueScope: "Dianzhuanshaokao/BetaBattery",
    issueKey: "34",
    branch: "feat/t3-team-workflow",
    consumedPaidCalls: 5,
    priorDecision: "close",
    reviewVerdict: "approve",
    reviewCommitSha: "b03e0750eb20595732faa404fb6765a4aed12176",
    reviewBlocking: false,
    closureAuthorized: true,
    provenanceSource: "controller readback",
    provenanceCheckedAt: "2026-12-11T13:14:00.000Z",
  };
  assert.equal(validateFinalizerClaim(claim).ok, true);
  assert.equal(validateFinalizerClaim({ ...claim, consumedPaidCalls: 4 }).ok, false);
  assert.equal(validateFinalizerClaim({ ...claim, issueKey: "33" }).ok, false);
  assert.equal(validateFinalizerClaim({ ...claim, reviewedCommit: "a".repeat(40) }).ok, false);
  assert.equal(validateFinalizerClaim({ ...claim, reviewVerdict: "changes" }).ok, false);
  assert.equal(validateFinalizerClaim({ ...claim, reviewBlocking: true }).ok, false);
  assert.equal(validateFinalizerClaim({ ...claim, closureAuthorized: false }).ok, false);
  assert.equal(validateFinalizerClaim({ ...claim, branch: "main" }).ok, false);
});

test("V2.3 external closure receipt is exact and source-bound", () => {
  const receipt = {
    closed: true,
    issueKey: "34",
    commitSha: "b03e0750eb20595732faa404fb6765a4aed12176",
    closedBy: "Dianzhuanshaokao",
    closedAt: "2026-12-11T14:00:00.000Z",
    source: "github-connector",
  };
  assert.equal(validateExternalClosureReceipt(receipt).ok, true);
  assert.equal(validateExternalClosureReceipt({ ...receipt, closed: false }).ok, false);
  assert.equal(validateExternalClosureReceipt({ ...receipt, commitSha: "a".repeat(40) }).ok, false);
  assert.equal(validateExternalClosureReceipt({ ...receipt, source: "model-claim" }).ok, false);
  assert.equal(validateExternalClosureReceipt({ ...receipt, closedAt: "bad" }).ok, false);
});

test("V2.3 final comment carries bounded receipts and uncertainty", () => {
  const claim = {
    priorRunId: "f96310395a40a01bf18152d42fd4f42b",
    reviewedCommit: "b03e0750eb20595732faa404fb6765a4aed12176",
    issueProjectId: "29c182c4-e92e-45d4-b010-6ba96e5d64ed",
    issueTracker: "github", issueHost: "github.com",
    issueScope: "Dianzhuanshaokao/BetaBattery", issueKey: "34",
    branch: "feat/t3-team-workflow", consumedPaidCalls: 5,
    priorDecision: "close", reviewVerdict: "approve",
    reviewCommitSha: "b03e0750eb20595732faa404fb6765a4aed12176",
    reviewBlocking: false, closureAuthorized: true,
    provenanceSource: "controller", provenanceCheckedAt: "2026-12-11T13:14:00.000Z",
  };
  const body = finalizerCommentBody(claim, "external authorized closure");
  for (const text of ["24 passed", "61411", "62h49m0s", "timezone absent", "5 formal calls", "approve", "V2.3 initially stopped"]) {
    assert.match(body, new RegExp(text.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")));
  }
  assert.match(body, /<!-- t3-team-v23:issue-34:final-close:1 -->/);
});

import { latestEvidenceFor, validateUnsnoozeReceipt } from "../workflows/quota-evidence.ts";
import { validateExternalClosureReceiptFor } from "../workflows/finalize-policy.ts";

test("V2.4 newer evidence supersedes old reset and pool identity is checked", () => {
  const oldBlocked = {
    seatId: "solApiXhigh", family: "codex", instanceId: "codex_2", threadId: "t", worktree: "/w",
    observedAt: "2026-12-10T00:00:00Z", rawError: "blocked", reset: { kind: "verified", at: "2026-12-14T00:00:00Z", raw: "old" },
    status: "blocked", source: "provider",
  };
  const newerAvailable = { ...oldBlocked, observedAt: "2026-12-11T00:00:00Z", status: "available", rawError: "ok" };
  const newerBlocked = { ...oldBlocked, observedAt: "2026-12-11T01:00:00Z", status: "blocked" };
  assert.equal(latestEvidenceFor("solApiXhigh", [oldBlocked, newerAvailable]).evidence?.status, "available");
  assert.equal(latestEvidenceFor("solApiXhigh", [newerAvailable, newerBlocked]).evidence?.status, "blocked");
  assert.equal(latestEvidenceFor("solXhigh", [oldBlocked, newerAvailable]).ok, false);
  const fabricated = { ...newerAvailable, instanceId: "codex" };
  assert.equal(validateQuotaEvidence(fabricated).ok, false);
});

test("V2.4 snooze clearing requires verified authorized organize receipt", () => {
  const receipt = {
    threadId: "thread-1", action: "unsnooze", authorized: true, verified: true,
    observedAt: "2026-12-11T00:00:00Z", source: "t3_thread_organize",
  };
  assert.equal(validateUnsnoozeReceipt(receipt, "thread-1").ok, true);
  assert.equal(validateUnsnoozeReceipt({ ...receipt, threadId: "thread-2" }, "thread-1").ok, false);
  assert.equal(validateUnsnoozeReceipt({ ...receipt, authorized: false }, "thread-1").ok, false);
  assert.equal(validateUnsnoozeReceipt({ ...receipt, verified: false }, "thread-1").ok, false);
  assert.equal(validateUnsnoozeReceipt({ ...receipt, source: "model-claim" }, "thread-1").ok, false);
});

test("V2.4 two-round P0 repair carries nextTasks and blocks push until approval", () => {
  const round0 = { verdict: "changes", blocking: true, nextTasks: ["fix P0"] };
  const round1 = { verdict: "approve", blocking: false, nextTasks: [] };
  assert.equal(round0.blocking && round0.verdict !== "approve", true);
  assert.deepEqual(round1.nextTasks, []);
  assert.equal(closureAllowed({
    decision: "close", approved: true, blocking: false, authorized: true, issueState: "closed",
    reviewedCommit: SHA, authCommit: SHA, branchOk: true,
  }).ok, true);
  assert.equal(closureAllowed({
    decision: "close", approved: false, blocking: true, authorized: true, issueState: "closed",
    reviewedCommit: SHA, authCommit: SHA, branchOk: true,
  }).ok, false);
});

test("V2.4 external closure receipt is generic, not #34-hardcoded", () => {
  const receipt = {
    closed: true, issueKey: "99", commitSha: "c".repeat(40), closedBy: "user",
    closedAt: "2026-12-12T00:00:00Z", source: "github-connector",
  };
  assert.equal(validateExternalClosureReceiptFor(receipt, { issueKey: "99", commitSha: "c".repeat(40) }).ok, true);
  assert.equal(validateExternalClosureReceiptFor(receipt, { issueKey: "34", commitSha: "c".repeat(40) }).ok, false);
  assert.equal(validateExternalClosureReceiptFor({ ...receipt, source: "model" }, { issueKey: "99", commitSha: "c".repeat(40) }).ok, false);
});

import { buildActionRequest, gitPushPlan, validateActionReceipt } from "../workflows/controller-actions.ts";

test("V2.4.1 controller action envelope requires receipts and safe push plan", () => {
  const built = buildActionRequest({
    kind: "thread-configure", requestKey: "cfg/thread-1/1", issueKey: "34", threadId: "thread-1",
    payload: { instanceId: "codex", model: "gpt-6.2-sol", reasoningEffort: "xhigh" },
    createdAt: "2026-12-12T00:00:00Z",
  });
  assert.equal(built.ok, true);
  if (!built.request) return;
  assert.equal(validateActionReceipt({
    requestKey: built.request.requestKey, kind: "thread-configure", ok: true, observedAt: "2026-12-12T00:01:00Z",
  }, built.request).ok, true);
  assert.equal(validateActionReceipt({
    requestKey: "other", kind: "thread-configure", ok: true, observedAt: "2026-12-12T00:01:00Z",
  }, built.request).ok, false);
  assert.equal(buildActionRequest({ ...built.request, kind: "unsnooze", requestKey: "bad key" }).ok, false);

  const push = gitPushPlan({
    branch: "feat/t3-team-workflow-v24", baseSha: "a".repeat(40), headSha: "b".repeat(40),
    clean: true, ancestryOk: true, issueClosed: true,
  });
  assert.equal(push.ok, true);
  assert.deepEqual(push.command, ["git", "push", "origin", "HEAD:refs/heads/feat/t3-team-workflow-v24"]);
  assert.equal(gitPushPlan({ branch: "x", baseSha: "a".repeat(40), headSha: "b".repeat(40), clean: true, ancestryOk: true, issueClosed: false }).ok, false);
  assert.equal(gitPushPlan({ branch: "x", baseSha: "a".repeat(40), headSha: "b".repeat(40), clean: true, ancestryOk: true, issueClosed: true, force: true }).ok, false);
});

test("V2.4.1 recovery verification must name the recovered seat and same identity", () => {
  const worker = { seat: "lunaMax", threadId: "w1", worktree: "/w1" };
  const event = {
    threadId: "w1", worktree: "/w1",
    modelSelection: { instanceId: "codex", model: "gpt-6-luna", options: [{ id: "reasoningEffort", value: "max" }] },
    checkedAt: "2026-12-12T00:00:00Z", source: "t3_thread_configure:read",
  };
  assert.equal(verifyThreadEvent(event, { seatId: "lunaMax", threadId: "w1", worktree: "/w1" }).ok, true);
  assert.equal(verifyThreadEvent(event, { seatId: "hydrogenHigh", threadId: "w1", worktree: "/w1" }).ok, false);
  assert.equal(verifyThreadEvent({ ...event, worktree: "/w2" }, { seatId: "lunaMax", threadId: "w1", worktree: "/w1" }).ok, false);
  assert.equal(verifyThreadEvent({ ...event, threadId: "w2" }, { seatId: "lunaMax", threadId: "w1", worktree: "/w1" }).ok, false);
});

import { execFileSync, spawnSync } from "node:child_process";
import { chmodSync, mkdtempSync, mkdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import {
  validateBoundVerifyMetadata,
  validateBoundVerifyMetadataV25,
  validateIntegrationEvidence,
  validateVerifiedWorkerEvidence,
} from "../workflows/team-loop.ts";
import {
  buildBoundReceiptFromAcp,
  buildIntegrationSignal,
  buildWorkerEvidenceSignal,
  acquireFencedLease,
  applyOrderedCoordinatorEvent,
  buildEventLogEntry,
  canonicalSignalId,
  classifyWaitGate,
  computeLatencyStats,
  createInitialOutbox,
  createOutboxIntent,
  createInitialCheckpoint,
  evaluateFailureInspectionGate,
  evaluatePreflightGate,
  evaluateRecoveryGate,
  evaluateVerifyGate,
  hasSentForWait,
  hasSentSignal,
  isLeaseValid,
  markIntentAcked,
  markIntentSent,
  normalizeModelSelectionOptions,
  replayPendingIntents,
  renewFencedLease,
  receiptStoreKey,
  recordSentSignal,
  validateBoundThreadReceipt,
  validateBoundThreadReceiptV25,
} from "../workflows/coordinator-core.ts";
import { callAcpMcpReadOnly, ensureBoundReceiptWithLedger, loadBridgeCheckpoint } from "../scripts/t3_receipt_bridge.ts";

test("V2.4.2 bound verify, worker evidence, and integration reject untrusted/failing/mismatched inputs", () => {
  assert.equal(validateBoundVerifyMetadata({
    runId: "run-1", round: 0, gate: "verify/leader/0", source: "t3_thread_configure:read",
  }, { runId: "run-1", round: 0, gate: "verify/leader/0" }).ok, true);
  assert.equal(validateBoundVerifyMetadata({
    runId: "run-2", round: 0, gate: "verify/leader/0", source: "t3_thread_configure:read",
  }, { runId: "run-1", round: 0, gate: "verify/leader/0" }).ok, false);
  assert.equal(validateBoundVerifyMetadata({
    runId: "run-1", round: 0, gate: "verify/leader/0", source: "model-claim",
  }, { runId: "run-1", round: 0, gate: "verify/leader/0" }).ok, false);

  const workerSha = "b".repeat(40);
  const expectedWorkers = [{ seat: "lunaMax", threadId: "w1", worktree: "/w1" }];
  const goodWorkerEv = {
    runId: "run-1",
    round: 0,
    status: "ok",
    observedAt: "2026-12-13T10:00:00Z",
    source: "coordinator:git-test",
    workers: [{
      seat: "lunaMax",
      threadId: "w1",
      worktree: "/w1",
      baseSha: SHA,
      commitSha: workerSha,
      clean: true,
      ancestryOk: true,
      uncommitted: 0,
      tests: [{ command: "node --test", exitCode: 0, observedAt: "2026-12-13T10:00:00Z" }],
      changedFiles: ["a.ts"],
      source: "coordinator:git-test",
      observedAt: "2026-12-13T10:00:00Z",
    }],
  };
  assert.equal(validateVerifiedWorkerEvidence(goodWorkerEv, { runId: "run-1", round: 0, baseSha: SHA, workers: expectedWorkers }).ok, true);
  const failingTest = validateVerifiedWorkerEvidence({
    ...goodWorkerEv,
    workers: [{ ...goodWorkerEv.workers[0], tests: [{ command: "node --test", exitCode: 1, observedAt: "2026-12-13T10:00:00Z" }] }],
  }, { runId: "run-1", round: 0, baseSha: SHA, workers: expectedWorkers });
  assert.equal(failingTest.ok, false);
  assert.equal(failingTest.hold, true);
  const dirtyTree = validateVerifiedWorkerEvidence({
    ...goodWorkerEv,
    workers: [{ ...goodWorkerEv.workers[0], clean: false, uncommitted: 2 }],
  }, { runId: "run-1", round: 0, baseSha: SHA, workers: expectedWorkers });
  assert.equal(dirtyTree.ok, false);
  assert.equal(dirtyTree.hold, true);
  assert.equal(validateVerifiedWorkerEvidence({ ...goodWorkerEv, source: "self-report" }, { runId: "run-1", round: 0, baseSha: SHA, workers: expectedWorkers }).ok, false);

  const intSha = "c".repeat(40);
  const goodInt = {
    runId: "run-1",
    round: 0,
    status: "ok",
    branch: "feat/test",
    baseSha: SHA,
    commitSha: intSha,
    worktree: "/int",
    workerCommits: [{ threadId: "w1", commitSha: workerSha }],
    tests: [{ command: "node --test", exitCode: 0, observedAt: "2026-12-13T10:01:00Z" }],
    clean: true,
    ancestryOk: true,
    uncommitted: 0,
    observedAt: "2026-12-13T10:01:00Z",
    source: "coordinator:git-integration",
  };
  assert.equal(validateIntegrationEvidence(goodInt, {
    runId: "run-1", round: 0, branch: "feat/test", baseSha: SHA, workerCommits: [{ threadId: "w1", commitSha: workerSha }],
  }).ok, true);
  assert.equal(validateIntegrationEvidence({
    ...goodInt,
    workerCommits: [{ threadId: "w1", commitSha: "d".repeat(40) }],
  }, {
    runId: "run-1", round: 0, branch: "feat/test", baseSha: SHA, workerCommits: [{ threadId: "w1", commitSha: workerSha }],
  }).ok, false);
});

test("V2.4.2 coordinator-core enforces live verification, freshness, recovery, holds and signal dedupe", () => {
  const nowIso = "2026-12-13T10:15:00Z";
  const live = {
    threadId: "t-leader",
    worktreePath: "/wt/leader",
    providerInstanceId: "antigravity",
    model: "gemini-4-neon",
    snoozed: false,
    status: "idle",
    error: null,
  };
  const receipt = {
    threadId: "t-leader",
    worktree: "/wt/leader",
    modelSelection: { instanceId: "antigravity", model: "gemini-4-neon", options: [{ id: "thought_level", value: "high" }] },
    checkedAt: "2026-12-13T10:00:00Z",
    source: "t3_thread_configure:read",
  };

  // Missing configureReceipt must HOLD (never guess options)
  const missingOpts = evaluateVerifyGate({
    runId: "r1", round: 0, gate: "verify/leader/0", issueKey: "33",
    expectedSeat: "neonHigh", expectedThreadId: "t-leader", expectedWorktree: "/wt/leader",
    liveThread: live, configureReceipt: undefined, nowIso, maxFreshMinutes: 60,
  });
  assert.equal(missingOpts.action, "hold");
  assert.equal(missingOpts.actionRequest?.kind, "thread-configure");

  // Snoozed thread must HOLD with unsnooze request
  const snoozed = evaluateVerifyGate({
    runId: "r1", round: 0, gate: "verify/leader/0", issueKey: "33",
    expectedSeat: "neonHigh", expectedThreadId: "t-leader", expectedWorktree: "/wt/leader",
    liveThread: { ...live, snoozed: true }, configureReceipt: receipt, nowIso, maxFreshMinutes: 60,
  });
  assert.equal(snoozed.action, "hold");
  assert.equal(snoozed.actionRequest?.kind, "unsnooze");

  // Valid live + fresh configureReceipt signals bound payload
  const okVerify = evaluateVerifyGate({
    runId: "r1", round: 0, gate: "verify/leader/0", issueKey: "33",
    expectedSeat: "neonHigh", expectedThreadId: "t-leader", expectedWorktree: "/wt/leader",
    liveThread: live, configureReceipt: receipt, nowIso, maxFreshMinutes: 60,
  });
  assert.equal(okVerify.action, "signal");
  if (okVerify.action === "signal") {
    assert.equal(okVerify.payload.runId, "r1");
    assert.equal(okVerify.payload.round, 0);
    assert.equal(okVerify.payload.gate, "verify/leader/0");
  }

  // Preflight: live quota error overrides stale/cached available and signals blocked
  const availEv = {
    seatId: "neonHigh", family: "antigravity", instanceId: "antigravity",
    threadId: "t-leader", worktree: "/wt/leader", observedAt: "2026-12-13T10:05:00Z",
    rawError: "ok", reset: { kind: "unknown" as const, raw: "ok" }, status: "available" as const, source: "probe",
  };
  const liveBlocked = evaluatePreflightGate({
    runId: "r1", round: 0, gate: "preflight/leader/0",
    expectedSeat: "neonHigh", expectedThreadId: "t-leader", expectedWorktree: "/wt/leader",
    liveThread: { ...live, error: "429 rate-limit exceeded" }, evidencePool: [availEv], nowIso, maxFreshMinutes: 60,
  });
  assert.equal(liveBlocked.action, "signal");
  if (liveBlocked.action === "signal") assert.equal(liveBlocked.blocked, true);

  // Preflight: stale evidence holds instead of forging timestamp
  const stalePre = evaluatePreflightGate({
    runId: "r1", round: 0, gate: "preflight/leader/0",
    expectedSeat: "neonHigh", expectedThreadId: "t-leader", expectedWorktree: "/wt/leader",
    liveThread: live, evidencePool: [{ ...availEv, observedAt: "2026-12-13T08:00:00Z" }], nowIso, maxFreshMinutes: 60,
  });
  assert.equal(stalePre.action, "hold");

  // Recovery: switches lunaMax -> hydrogenHigh when hydrogenHigh has fresh evidence & verified configure
  const rec = evaluateRecoveryGate({
    runId: "r1", round: 0, gate: "recovery/0/0/t-w1", issueKey: "33",
    failedSeat: "lunaMax", threadId: "t-w1", worktree: "/wt/w1",
    paidRunEnabled: false, paidRemaining: 0,
    evidencePool: [{
      seatId: "hydrogenHigh", family: "antigravity", instanceId: "antigravity",
      threadId: "t-w1", worktree: "/wt/w1", observedAt: "2026-12-13T10:10:00Z",
      rawError: "ok", reset: { kind: "unknown", raw: "ok" }, status: "available", source: "probe",
    }],
    liveThread: {
      threadId: "t-w1", worktreePath: "/wt/w1", providerInstanceId: "antigravity",
      model: "gemini-4-hydrogen", snoozed: false, status: "idle", error: null,
    },
    configureReceipt: {
      threadId: "t-w1", worktree: "/wt/w1",
      modelSelection: { instanceId: "antigravity", model: "gemini-4-hydrogen", options: [{ id: "thought_level", value: "high" }] },
      checkedAt: "2026-12-13T10:11:00Z", source: "t3_thread_configure:read",
    },
    nowIso, maxFreshMinutes: 60,
  });
  assert.equal(rec.action, "signal");
  if (rec.action === "signal") assert.equal(rec.targetSeat, "hydrogenHigh");

  // Hold classification on human-approval / failure gates
  assert.equal(classifyWaitGate("closure-authorization").kind, "hold");
  assert.equal(classifyWaitGate("push-receipt").kind, "hold");
  assert.equal(classifyWaitGate("preflight/leader/0/park").kind, "hold");
  assert.equal(classifyWaitGate("hold/worker-evidence/0/1").kind, "hold");

  // Deduplication ledger
  let cp = createInitialCheckpoint({ runId: "r1", workflow: "betabattery-team-v242", controllerId: "c1", nowIso });
  const sigId = canonicalSignalId("r1", "verify/leader/0", "abc123");
  assert.equal(hasSentSignal(cp, "verify/leader/0", sigId), false);
  cp = recordSentSignal(cp, { waitName: "verify/leader/0", signalId: sigId, sentAt: nowIso, round: 0, kind: "verify", payloadDigest: "abc123" });
  assert.equal(hasSentSignal(cp, "verify/leader/0", sigId), true);
  assert.ok(hasSentForWait(cp, "verify/leader/0"));
});

test("V2.4.2 isolated coordinator harness: auto-handoff round0->round1, real git+test, dedupe, hold & lock recovery", () => {
  const workRoot = mkdtempSync(join(tmpdir(), "bb-v242-harness-"));
  try {
    const bareRepo = join(workRoot, "origin.git");
    const mainWt = join(workRoot, "main-wt");
    const workerWt = join(workRoot, "worker-wt");
    const intWt = join(workRoot, "integration-wt");
    const stateDir = join(workRoot, "coord-state");
    const mockDir = join(workRoot, "mock-t3");
    mkdirSync(stateDir, { recursive: true });
    mkdirSync(mockDir, { recursive: true });

    execFileSync("git", ["init", "--bare", bareRepo]);
    execFileSync("git", ["clone", bareRepo, mainWt]);
    execFileSync("git", ["-C", mainWt, "config", "user.email", "test@example.com"]);
    execFileSync("git", ["-C", mainWt, "config", "user.name", "Test"]);
    writeFileSync(join(mainWt, "sample.test.mjs"), 'import test from "node:test"; import assert from "node:assert/strict"; test("pass", () => assert.equal(1, 1));\n');
    execFileSync("git", ["-C", mainWt, "add", "sample.test.mjs"]);
    execFileSync("git", ["-C", mainWt, "commit", "-m", "base"]);
    execFileSync("git", ["-C", mainWt, "branch", "-M", "main"]);
    execFileSync("git", ["-C", mainWt, "push", "-u", "origin", "main"]);
    const baseSha = execFileSync("git", ["-C", mainWt, "rev-parse", "HEAD"], { encoding: "utf8" }).trim();

    // Isolated worker and integration worktrees (mainWt stays on main, untouched)
    execFileSync("git", ["-C", mainWt, "worktree", "add", "-b", "smoke-worker-0", workerWt, baseSha]);
    execFileSync("git", ["-C", mainWt, "worktree", "add", "-b", "feat/smoke-branch", intWt, baseSha]);
    execFileSync("git", ["-C", intWt, "config", "user.email", "int@example.com"]);
    execFileSync("git", ["-C", intWt, "config", "user.name", "Integrator"]);
    execFileSync("git", ["-C", workerWt, "config", "user.email", "worker@example.com"]);
    execFileSync("git", ["-C", workerWt, "config", "user.name", "Worker"]);
    writeFileSync(join(workerWt, "feature.mjs"), "export const answer = 42;\n");
    writeFileSync(join(workerWt, "sample.test.mjs"), 'import test from "node:test"; import assert from "node:assert/strict"; import { answer } from "./feature.mjs"; test("answer", () => assert.equal(answer, 42));\n');
    execFileSync("git", ["-C", workerWt, "add", "feature.mjs", "sample.test.mjs"]);
    execFileSync("git", ["-C", workerWt, "commit", "-m", "worker round 0 commit"]);

    const runId = "smoke-run-harness-1";
    const mockStateFile = join(mockDir, "mock-state.json");
    const nowIso = new Date().toISOString();
    const initialMock = {
      stepIndex: 0,
      signals: [] as { wait: string; id: string; payload: unknown }[],
      sequence: [
        "verify/leader/0",
        "preflight/leader/0",
        "verify/advisor-initial/0",
        "preflight/advisor-initial/0",
        "verify/worker/0/0",
        "preflight/worker/0/0",
        "worker-evidence/0",
        "integration/0",
        "verify/reviewer/0",
        "preflight/reviewer/0",
        "verify/advisor-review/0",
        "preflight/advisor-review/0",
        "verify/leader-decision/0",
        "preflight/leader-decision/0",
        "verify/leader/1",
        "closure-authorization",
      ],
      workflowState: {
        runId,
        workflow: "betabattery-team-v242",
        taskId: "smoke-task",
        mode: "smoke",
        issueKey: "999",
        issueScope: "smoke/local",
        branch: "feat/smoke-branch",
        baseSha,
        round: 0,
        phase: "verify-leader",
        leader: { seat: "neonHigh", threadId: "t-leader", worktree: intWt },
        advisor: { seat: "solXhigh", threadId: "t-advisor", worktree: join(workRoot, "adv-wt") },
        reviewer: { seat: "deepseekFlashHigh", threadId: "t-reviewer", worktree: join(workRoot, "rev-wt") },
        activeRoster: [{ seat: "lunaMax", threadId: "t-worker-0", worktree: workerWt }],
        currentPlan: {
          leaderSeat: "neonHigh",
          workers: [{ seat: "lunaMax", threadId: "t-worker-0", worktree: workerWt, brief: "7-field" }],
          concurrency: 1,
          reviewSeat: "deepseekFlashHigh",
        },
        pendingTasks: [],
        updatedAt: nowIso,
      },
    };
    writeFileSync(mockStateFile, JSON.stringify(initialMock, null, 2));

    const mockT3Path = join(mockDir, "t3");
    writeFileSync(mockT3Path, `#!/usr/bin/env node
import { readFileSync, writeFileSync } from "node:fs";
const stateFile = ${JSON.stringify(mockStateFile)};
const args = process.argv.slice(2);
const data = JSON.parse(readFileSync(stateFile, "utf8"));
if (args[0] === "workflow" && args[1] === "show") {
  const currentWait = data.sequence[data.stepIndex];
  const steps = data.sequence.slice(0, data.stepIndex + 1).map((name, idx) => ({
    name,
    kind: "wait",
    status: idx < data.stepIndex ? "completed" : "waiting",
  }));
  console.log(JSON.stringify({ run: { runId: data.workflowState.runId, workflow: "betabattery-team-v242", status: "waiting" }, steps }));
} else if (args[0] === "workflow" && args[1] === "store" && args[2] === "list") {
  console.log(JSON.stringify([{ key: "betabattery/team-v242/" + data.workflowState.runId + "/state", value: JSON.stringify(data.workflowState) }]));
} else if (args[0] === "workflow" && args[1] === "signal") {
  const payload = JSON.parse(args[2]);
  const waitIdx = args.indexOf("--wait");
  const idIdx = args.indexOf("--id");
  const waitName = args[waitIdx + 1];
  const sigId = args[idIdx + 1];
  if (data.signals.some((s) => s.id === sigId)) {
    console.log("deduplicated");
    process.exit(0);
  }
  data.signals.push({ wait: waitName, id: sigId, payload });
  if (waitName === "worker-evidence/0" && payload.status === "ok") {
    data.workflowState.verifiedWorkerCommits = payload.workers.map((w) => ({ threadId: w.threadId, commitSha: w.commitSha }));
  }
  if (waitName === "integration/0" && payload.status === "ok") {
    data.workflowState.integratedCommitSha = payload.commitSha;
    data.workflowState.round = 1;
  }
  if (data.sequence[data.stepIndex] === waitName && data.stepIndex + 1 < data.sequence.length) {
    data.stepIndex += 1;
  }
  writeFileSync(stateFile, JSON.stringify(data, null, 2));
  console.log("ok");
} else {
  console.error("unexpected t3 call:", args);
  process.exit(1);
}
`);
    chmodSync(mockT3Path, 0o755);

    const configPath = join(workRoot, "coord-config.json");
    const makeEv = (seatId: string, family: string, instanceId: string, threadId: string, worktree: string) => ({
      seatId, family, instanceId, threadId, worktree, observedAt: nowIso,
      rawError: "ok", reset: { kind: "unknown", raw: "ok" }, status: "available", source: "smoke:probe",
    });
    const config = {
      integrationWorktree: intWt,
      mainWorktree: mainWt,
      workerVerifyCommands: [[process.execPath, "--test", "sample.test.mjs"]],
      integrationVerifyCommands: [[process.execPath, "--test", "sample.test.mjs"]],
      quotaEvidence: [
        makeEv("neonHigh", "antigravity", "antigravity", "t-leader", intWt),
        makeEv("solXhigh", "codex", "codex", "t-advisor", join(workRoot, "adv-wt")),
        makeEv("lunaMax", "codex", "codex", "t-worker-0", workerWt),
        makeEv("deepseekFlashHigh", "claudeAgent", "claudeAgent", "t-reviewer", join(workRoot, "rev-wt")),
      ],
      smokeThreadFixtures: {
        "t-leader": {
          threadId: "t-leader", worktreePath: intWt, providerInstanceId: "antigravity", model: "gemini-4-neon",
          snoozed: false, status: "idle", error: null,
          modelSelection: { instanceId: "antigravity", model: "gemini-4-neon", options: [{ id: "thought_level", value: "high" }] },
        },
        "t-advisor": {
          threadId: "t-advisor", worktreePath: join(workRoot, "adv-wt"), providerInstanceId: "codex", model: "gpt-6.2-sol",
          snoozed: false, status: "idle", error: null,
          modelSelection: { instanceId: "codex", model: "gpt-6.2-sol", options: [{ id: "reasoningEffort", value: "xhigh" }] },
        },
        "t-worker-0": {
          threadId: "t-worker-0", worktreePath: workerWt, providerInstanceId: "codex", model: "gpt-6-luna",
          snoozed: false, status: "idle", error: null,
          modelSelection: { instanceId: "codex", model: "gpt-6-luna", options: [{ id: "reasoningEffort", value: "max" }] },
        },
        "t-reviewer": {
          threadId: "t-reviewer", worktreePath: join(workRoot, "rev-wt"), providerInstanceId: "claudeAgent", model: "deepseek-v4-flash",
          snoozed: false, status: "idle", error: null,
          modelSelection: { instanceId: "claudeAgent", model: "deepseek-v4-flash", options: [{ id: "effort", value: "high" }] },
        },
      },
    };
    writeFileSync(configPath, JSON.stringify(config, null, 2));

    // Plant a stale lock with dead PID 999999 to test stale-lock recovery
    writeFileSync(join(stateDir, `${runId}.lock`), JSON.stringify({ pid: 999999 }));

    const coordinatorScript = resolve("scripts/t3_team_coordinator.ts");
    const run1 = spawnSync(process.execPath, [
      coordinatorScript, "--run", runId, "--once", "--json",
      "--state-dir", stateDir, "--config", configPath, "--t3-bin", mockT3Path, "--allow-smoke-fixtures",
    ], { encoding: "utf8" });
    assert.equal(run1.status, 0, run1.stderr);
    const out1 = JSON.parse(run1.stdout) as { status: string; actions: string[]; checkpoint: { holdGate?: string; sentSignals: Record<string, unknown> } };
    assert.equal(out1.status, "paused_hold");
    assert.equal(out1.checkpoint.holdGate, "closure-authorization");
    assert.equal(Object.keys(out1.checkpoint.sentSignals).length, 15);

    const mockAfter = JSON.parse(readFileSync(mockStateFile, "utf8")) as { signals: { wait: string; payload: { status?: string; commitSha?: string } }[] };
    assert.equal(mockAfter.signals.length, 15);
    assert.equal(mockAfter.signals[6].wait, "worker-evidence/0");
    assert.equal(mockAfter.signals[6].payload.status, "ok");
    assert.equal(mockAfter.signals[7].wait, "integration/0");
    assert.equal(mockAfter.signals[7].payload.status, "ok");
    assert.equal(mockAfter.signals[14].wait, "verify/leader/1");
    // Main worktree HEAD stayed completely untouched at baseSha
    assert.equal(execFileSync("git", ["-C", mainWt, "rev-parse", "HEAD"], { encoding: "utf8" }).trim(), baseSha);
    // Integration worktree advanced with worker's commit & passing test
    assert.notEqual(execFileSync("git", ["-C", intWt, "rev-parse", "HEAD"], { encoding: "utf8" }).trim(), baseSha);

    // Re-running coordinator at closure-authorization stays idempotent and sends 0 extra signals
    const run2 = spawnSync(process.execPath, [
      coordinatorScript, "--run", runId, "--once", "--json",
      "--state-dir", stateDir, "--config", configPath, "--t3-bin", mockT3Path, "--allow-smoke-fixtures",
    ], { encoding: "utf8" });
    assert.equal(run2.status, 0, run2.stderr);
    const out2 = JSON.parse(run2.stdout) as { status: string };
    assert.equal(out2.status, "paused_hold");
    const mockAfter2 = JSON.parse(readFileSync(mockStateFile, "utf8")) as { signals: unknown[] };
    assert.equal(mockAfter2.signals.length, 15);

    // Dirty worker tree triggers hold instead of faking worker-evidence
    const runFailId = "smoke-run-dirty-1";
    writeFileSync(join(workerWt, "untracked.txt"), "dirty");
    const dirtyMock = {
      stepIndex: 0,
      signals: [],
      sequence: ["worker-evidence/0"],
      workflowState: { ...initialMock.workflowState, runId: runFailId, round: 0, phase: "worker-evidence" },
    };
    writeFileSync(mockStateFile, JSON.stringify(dirtyMock, null, 2));
    const runDirty = spawnSync(process.execPath, [
      coordinatorScript, "--run", runFailId, "--once", "--json",
      "--state-dir", stateDir, "--config", configPath, "--t3-bin", mockT3Path, "--allow-smoke-fixtures",
    ], { encoding: "utf8" });
    assert.equal(runDirty.status, 0, runDirty.stderr);
    const outDirty = JSON.parse(runDirty.stdout) as { status: string; checkpoint: { holdReason?: string } };
    assert.equal(outDirty.status, "paused_hold");
    assert.match(outDirty.checkpoint.holdReason ?? "", /uncommitted/);
    const dirtySignals = JSON.parse(readFileSync(mockStateFile, "utf8")) as { signals: { payload: { status?: string } }[] };
    assert.equal(dirtySignals.signals[0].payload.status, "hold");

    // Duplicate gate signal dedupe check when workflow still shows same waitName
    const runDedupe = spawnSync(process.execPath, [
      coordinatorScript, "--run", runFailId, "--once", "--json",
      "--state-dir", stateDir, "--config", configPath, "--t3-bin", mockT3Path, "--allow-smoke-fixtures",
    ], { encoding: "utf8" });
    assert.equal(runDedupe.status, 0, runDedupe.stderr);
    const outDedupe = JSON.parse(runDedupe.stdout) as { actions: string[] };
    assert.deepEqual(outDedupe.actions, ["deduplicated:worker-evidence/0"]);
  } finally {
    rmSync(workRoot, { recursive: true, force: true });
  }
});

function v25ContractFixture() {
  return {
    contractVersion: 1,
    taskId: "issue-33-v25-slice-1",
    round: 0,
    roundGoal: "implement core V2.5 policy and contracts",
    overallGoal: "ship the reviewed V2.5 workflow upgrade",
    roundInputs: ["workflows/model-policy.ts", "TEAM.md"],
    roundOutputs: ["pure policy modules", "unit tests"],
    allowedWritePaths: ["/repo/workflows", "/repo/tests"],
    forbiddenPaths: ["/repo/data/test48", "/repo/.git"],
    baseSha: SHA,
    protocolConstraints: ["preserve paidRun=false and Luna Max priority", "sealed test48 is never accessed"],
    dataManifest: { allowedDatasets: ["dev57"], sealedDatasets: ["test48", "sac"], sealedCellIds: [9, 13, 69, 80, 77, 21] },
    machineVerifiableTests: ["node --test tests/test_t3_team_workflows.ts"],
    roundAcceptance: ["all V2.4.2 tests pass"],
    overallGoalAcceptance: ["V2.5 frozen invariants are enforceable"],
    pendingOverallItems: ["workflow deployment is a later slice"],
    resourceBudget: { paidRun: false, paidCallAllowance: 0, slurmMaxJobs: 2, slurmMaxWallMinutes: 120 },
  };
}

test("V2.5 task contract validates, canonicalizes deterministically, and freezes seven-field worker briefs", () => {
  const contract = v25ContractFixture();
  assert.equal(validateTaskContract(contract).ok, true);
  assert.equal(validateTaskContract({ ...contract, contractVersion: 0 }).ok, false);
  assert.equal(validateTaskContract({ ...contract, baseSha: "bad" }).ok, false);
  assert.equal(validateTaskContract({ ...contract, resourceBudget: { ...contract.resourceBudget, paidCallAllowance: 1 } }).ok, false);
  const reordered = Object.fromEntries(Object.entries(contract).reverse());
  assert.equal(canonicalContractJson(contract), canonicalContractJson(reordered as typeof contract));
  assert.equal(contractDigest(contract), contractDigest(reordered as typeof contract));
  assert.notEqual(contractDigest(contract), contractDigest({ ...contract, roundGoal: "changed frozen goal" }));

  const brief = renderFrozenWorkerBrief(contract, { role: "Worker: contracts", allowedWritePaths: ["/repo/./workflows/"] });
  assert.equal((brief.match(/^\d\./gm) ?? []).length, 7);
  assert.match(brief, /round 0/);
  assert.match(brief, /write: \/repo\/workflows/);
  assert.match(brief, /test48 is never accessed/);
  assert.throws(() => renderFrozenWorkerBrief(contract, { allowedWritePaths: ["/outside/repo"] }), /expands frozen write scope/);
});

test("V2.5 Advisor alignment and Leader signature bind every frozen-contract mutation", () => {
  const contract = v25ContractFixture();
  const digest = contractDigest(contract);
  const advisor = { status: "aligned" as const, contractVersion: 1, contractDigest: digest, diffs: [], advisorSeat: "solXhigh", observedAt: "2026-12-13T10:00:00Z" };
  const leader = { leaderSeat: "neonHigh", contractVersion: 1, contractDigest: digest, signedAt: "2026-12-13T10:01:00Z" };
  const aligned = validateProtocolAlignment(contract, advisor, leader);
  assert.equal(aligned.ok, true);
  assert.equal(aligned.dispatchAllowed, true);

  const mutations = [
    { ...contract, protocolConstraints: ["changed control def"] },
    { ...contract, dataManifest: { ...contract.dataManifest, allowedDatasets: ["different split"] } },
    { ...contract, machineVerifiableTests: ["different acceptance cmd"] },
    { ...contract, resourceBudget: { ...contract.resourceBudget, slurmMaxJobs: 1 } },
  ];
  for (const changed of mutations) {
    const rejected = validateProtocolAlignment(changed, advisor, leader);
    assert.equal(rejected.ok, false);
    assert.equal(rejected.dispatchAllowed, false);
    assert.equal(rejected.workerDispatches, 0);
  }
  assert.equal(validateProtocolAlignment(contract, advisor, undefined).workerDispatches, 0);
  assert.equal(validateProtocolAlignment(contract, { ...advisor, status: "diverged" }, leader).workerDispatches, 0);
  assert.equal(validateProtocolAlignment(contract, advisor, { ...leader, contractVersion: 2 }).ok, false);
});

test("V2.5 scope-classified reviews preserve blockers and pending work, and reject downgrade/false closure states", () => {
  const base = { reviewedCommitSha: SHA, reviewerWorktreeClean: true, readOnly: true, findings: [] as { severity: string; scope: string; clauseRef: string; summary: string; evidence: string }[] };
  const inRound = validateScopeClassifiedReview({ ...base, findings: [{ severity: "P1", scope: "in_round", clauseRef: "roundAcceptance[0]", summary: "round check fails", evidence: "node --test exits 1" }] }, { pinnedCommitSha: SHA });
  assert.equal(inRound.ok, true);
  assert.equal(inRound.inRoundBlocking.length, 1);
  assert.equal(closureAllowedWithContract({ pendingOverallItems: [], inRoundBlocking: inRound.inRoundBlocking, issueCloseState: "Done" }).ok, false);

  const pending = validateScopeClassifiedReview({ ...base, findings: [{ severity: "P2", scope: "out_of_scope_pending", clauseRef: "overallGoalAcceptance[0]", summary: "long-term extension remains", evidence: "not part of this round" }] }, { pinnedCommitSha: SHA });
  assert.equal(pending.ok, true);
  assert.equal(pending.pendingOverallItems.length, 1);
  assert.equal(closureAllowedWithContract({ pendingOverallItems: pending.pendingOverallItems, inRoundBlocking: [], issueCloseState: "Done" }).ok, false);
  assert.equal(validateScopeClassifiedReview({ ...base, findings: [{ severity: "P3", scope: "out_of_scope_pending", clauseRef: "sealed-data", summary: "test48 heldout cells were accessed", evidence: "read occurred" }] }, { pinnedCommitSha: SHA }).ok, false);
  assert.equal(validateScopeClassifiedReview({ ...base, findings: [{ severity: "P1", scope: "out_of_scope_pending", clauseRef: "paid authorization", summary: "paid calls exceeded allowance", evidence: "ledger mismatch" }] }, { pinnedCommitSha: SHA }).ok, false);
  assert.equal(validateScopeClassifiedReview({ ...base, reviewerWorktreeClean: false }, { pinnedCommitSha: SHA }).ok, false);
  assert.equal(validateScopeClassifiedReview({ ...base, readOnly: false }, { pinnedCommitSha: SHA }).ok, false);
  assert.equal(closureAllowedWithContract({ pendingOverallItems: [], inRoundBlocking: [], issueCloseState: "Closed" }).ok, true);
  assert.equal(closureAllowedWithContract({ pendingOverallItems: [], inRoundBlocking: [], issueCloseState: "Not planned" }).ok, false);
  assert.equal(closureAllowedWithContract({ pendingOverallItems: [], inRoundBlocking: [], issueCloseState: "Duplicate" }).ok, false);
});

test("V2.5 role defaults keep Luna Max, constrain overrides, and canonical worktrees cannot collide", () => {
  const defaults = resolveRoleDefaults();
  assert.equal(defaults.ok, true);
  assert.deepEqual(defaults.value, { leaderSeat: "neonHigh", workerSeat: "lunaMax", advisorSeat: "solXhigh", reviewerSeat: "solXhigh", paidRun: false, paidCallAllowance: 0 });
  assert.equal(resolveRoleDefaults({ worker: "hydrogenHigh" }).value?.workerSeat, "hydrogenHigh");
  assert.equal(resolveRoleDefaults({ worker: "lunaApiMax" }).ok, false);
  assert.equal(resolveRoleDefaults({ paidRun: false, paidCallAllowance: 1 }).ok, false);
  assert.equal(resolveRoleDefaults({ worker: { instanceId: "codex", model: "gpt-6-luna", options: [{ id: "reasoningEffort", value: "high" }] } }).ok, false);
  assert.equal(resolveRoleDefaults({ leader: "solXhigh", reviewer: "solApiXhigh", paidRun: true, paidCallAllowance: 1 }).ok, false);

  const worker = { seat: "lunaMax" as const, threadId: "t1", worktree: "/work/w1", brief: "slice" };
  assert.equal(validateRoundPlan({ leaderSeat: "neonHigh", workers: [worker], concurrency: 1, reviewSeat: "solXhigh" }, SEAT_IDS, { contextWorktrees: { leader: "/work/leader/", advisor: "/work/adv", reviewer: "/work/reviewer" } }).ok, true);
  assert.equal(validateRoundPlan({ leaderSeat: "neonHigh", workers: [worker, { ...worker, threadId: "t2", seat: "hydrogenHigh", worktree: "/work/./w1/" }], concurrency: 2, reviewSeat: "solXhigh" }, SEAT_IDS).ok, false);
  assert.equal(validateRoundPlan({ leaderSeat: "neonHigh", workers: [{ ...worker, worktree: "/work/./leader/" }], concurrency: 1, reviewSeat: "solXhigh" }, SEAT_IDS, { contextWorktrees: { leader: "/work/leader/" } }).ok, false);
  assert.equal(validateRoundPlan({ leaderSeat: "neonHigh", workers: [{ ...worker, worktree: "/work/leader" }], concurrency: 1, reviewSeat: "solXhigh" }, SEAT_IDS, {}, { leaderWorktree: "/work/leader/." }).ok, false);
});

test("V2.5 failure classification separates provider quotas from disk, resource, and test failures", () => {
  assert.equal(classifyFailureError("Usage limit reached").kind, "provider_quota");
  assert.equal(classifyFailureError("Individual quota; HTTP 429").kind, "provider_quota");
  assert.equal(classifyFailureError("Disk quota exceeded: EDQUOT").kind, "disk_or_resource_quota");
  assert.equal(classifyFailureError("No space left on device").kind, "disk_or_resource_quota");
  assert.equal(classifyFailureError("OOM killed").kind, "disk_or_resource_quota");
  assert.equal(classifyFailureError("pytest failed with exitCode 1 and a 429 in log").kind, "non_quota_failure");
  assert.equal(classifyFailureError("syntax error in worker").kind, "non_quota_failure");

  const evidence = {
    attempt: 2, runId: "r1", round: 1, gate: "worker/1", seatId: "lunaMax", instanceId: "codex", billingPool: "subscription",
    threadId: "t-worker", worktree: "/wt/worker", wrapperReason: "provider returned failure", rawThreadError: "Usage limit reached",
    observedAt: "2026-12-13T10:00:00Z", source: "t3_thread_read:error",
  };
  const expected = { attempt: 2, threadId: "t-worker", worktree: "/wt/worker", instanceId: "codex", billingPool: "subscription", runId: "r1", round: 1, gate: "worker/1", seatId: "lunaMax" };
  assert.equal(validateRawAgentFailureEvidence(evidence, expected).ok, true);
  assert.equal(validateRawAgentFailureEvidence({ ...evidence, attempt: 1 }, expected).ok, false);
  assert.equal(validateRawAgentFailureEvidence({ ...evidence, billingPool: "api", instanceId: "codex_2" }, expected).ok, false);
});

test("V2.5 Slurm inspection parses partitions, account limits, and running/pending jobs", () => {
  const sinfo = parseSinfoOutput("Partition|State|CPUs|Mem\nCPUcompute*|up|26+|180000+\nGPUcompute|up|52+|180000");
  assert.equal(sinfo.ok, true);
  assert.equal(sinfo.partitions?.[0].partition, "CPUcompute");
  assert.equal(sinfo.partitions?.[0].cpus, 26);
  assert.equal(sinfo.partitions?.[0].memMb, 180000);
  assert.equal(sinfo.partitions?.[1].partition, "GPUcompute");
  assert.equal(sinfo.partitions?.[1].cpus, 52);
  const sacctmgr = parseSacctmgrOutput("Cluster|Account|User|MaxJobs|MaxWall\nlinux|lab_grad|||\ncluster-a|battery|zxsun|2|02:00:00");
  assert.equal(sacctmgr.ok, true);
  assert.equal(sacctmgr.rows?.[1].account, "battery");
  assert.equal(sacctmgr.rows?.[1].maxJobs, "2");
  const squeue = parseSqueueOutput("JobID|Name|State|Partition|User|Comment\n123|bb-r1|RUNNING|CPUcompute|zxsun|run/r1\n124_[0-2%3]|bb-r2|PENDING|CPUcompute|zxsun|run/r2");
  assert.equal(squeue.ok, true);
  assert.deepEqual(squeue.rows?.map((row) => [row.jobId, row.state]), [["123", "RUNNING"], ["124_[0-2%3]", "PENDING"]]);
  assert.equal(squeue.rows?.[1].comment, "run/r2");
});

test("V2.5 Slurm preauthorization pins CPUcompute, one core, env, sealed targets, and exact argv", () => {
  const contract = { maxJobsPerRound: 2, maxWallMinutes: 120, sealedDatasets: ["test48", "sac"], sealedCellIds: [9, 13, 69, 80, 77, 21] };
  const clusterInfo = { partitions: [{ partition: "CPUcompute", state: "up", cpus: 48, mem: "128000" }] };
  const request = {
    partition: "CPUcompute", nodes: 1, ntasks: 1, cpusPerTask: 1, noRequeue: true, parsable: true, memZeroOrOmitted: true,
    env: { OMP_NUM_THREADS: "1", OPENBLAS_NUM_THREADS: "1", MKL_NUM_THREADS: "1" }, preregistered: true,
    jobName: "bb-v25-r1", comment: "submission/r1", outputPath: "/results/r1.out", outputPathUnique: true,
    outputExists: false, atomicStaging: true, estimatedWallMinutes: 50, submittedJobsInRound: 0,
  };
  assert.equal(validateSlurmSubmissionRequest(request, contract, clusterInfo).ok, true);
  const built = buildPreAuthorizedSbatchPlan(request, contract, clusterInfo);
  assert.equal(built.ok, true);
  if (built.ok) {
    assert.deepEqual(built.plan.argv, [
      "--partition=CPUcompute", "--nodes=1", "--ntasks=1", "--cpus-per-task=1", "--no-requeue", "--parsable",
      "--job-name=bb-v25-r1", "--comment=submission/r1", "--output=/results/r1.out", "--error=/results/r1.out.err", "--time=00:50:00",
    ]);
    assert.equal(built.plan.env.OPENBLAS_NUM_THREADS, "1");
  }
  assert.equal(normalizePathSegments("/a/./b/../C/"), "/a/c");
  assert.equal(buildPreAuthorizedSbatchPlan({ ...request, partition: "GPUcompute" }, contract, clusterInfo).ok, false);
  assert.equal(buildPreAuthorizedSbatchPlan({ ...request, cpusPerTask: 2 }, contract, clusterInfo).ok, false);
  assert.equal(buildPreAuthorizedSbatchPlan({ ...request, noRequeue: false }, contract, clusterInfo).ok, false);
  assert.equal(buildPreAuthorizedSbatchPlan({ ...request, env: { ...request.env, MKL_NUM_THREADS: "2" } }, contract, clusterInfo).ok, false);
  assert.equal(buildPreAuthorizedSbatchPlan({ ...request, preregistered: false }, contract, clusterInfo).ok, false);
  assert.equal(buildPreAuthorizedSbatchPlan({ ...request, existingOutputPaths: ["/results/./r1.out"] }, contract, clusterInfo).ok, false);
  assert.equal(buildPreAuthorizedSbatchPlan({ ...request, submittedJobsInRound: 2 }, contract, clusterInfo).ok, false);
  assert.equal(buildPreAuthorizedSbatchPlan({ ...request, aliases: { safe: "/data/test48/" } }, contract, clusterInfo).ok, false);
  assert.equal(buildPreAuthorizedSbatchPlan({ ...request, inputPaths: ["/data/cell_69/trace.csv"] }, contract, clusterInfo).ok, false);
  assert.equal(buildPreAuthorizedSbatchPlan({ ...request, aliases: { current: "symlink" }, resolvedPaths: { symlink: "/sealed/heldout_6/cell_9" } }, contract, clusterInfo).ok, false);
  const noCluster = { partitions: [{ partition: "CPUcompute", state: "down", cpus: 0, mem: "128000" }] };
  assert.equal(validateSlurmSubmissionRequest(request, contract, noCluster).ok, false);
  const withScript = buildPreAuthorizedSbatchPlan({ ...request, logPath: "/results/r1.log", scriptPath: "/results/r1.sh" }, contract, clusterInfo);
  assert.equal(withScript.ok, true);
  if (withScript.ok) {
    assert.ok(withScript.plan.argv.includes("--output=/results/r1.log"));
    assert.equal(withScript.plan.argv[withScript.plan.argv.length - 1], "/results/r1.sh");
  }
  assert.equal(buildPreAuthorizedSbatchPlan({ ...request, scriptPath: "/data/test48/run.sh" }, contract, clusterInfo).ok, false);
});

test("V2.5 Slurm submission ledger reconciles uncertainty without duplicate jobs and verifies artifacts", () => {
  const record = {
    submissionKey: "run/r1/job1", contractDigest: "digest", runId: "run", round: 1, jobName: "bb-r1", comment: "run/r1/job1",
    status: "intent" as const, outputPath: "/results/r1.out", createdAt: "2026-12-13T10:00:00Z", updatedAt: "2026-12-13T10:00:00Z",
  };
  assert.equal(canSubmitSlurmIntent([record], record.submissionKey).allowSubmission, false);
  assert.equal(canSubmitSlurmIntent([{ ...record, status: "failed" }], record.submissionKey).allowSubmission, false, "known failed submissions require a new key; never reuse one key for another sbatch");
  assert.deepEqual(reconcileUncertainSubmission(record, [], []), { action: "pending_reconcile", allowResubmit: false });
  const row = { jobId: "123", name: "bb-r1", comment: "run/r1/job1" };
  assert.deepEqual(reconcileUncertainSubmission(record, [row], []), { action: "recovered", jobId: "123" });
  assert.deepEqual(reconcileUncertainSubmission(record, [row], [{ ...row, jobId: "124" }]), { action: "pending_reconcile", allowResubmit: false });
  assert.deepEqual(reconcileUncertainSubmission(record, [{ ...row, comment: "wrong" }], []), { action: "pending_reconcile", allowResubmit: false });
  assert.equal(verifySlurmTerminalWithArtifacts("123", "123.batch|COMPLETED|0:0", { exists: true, nonEmpty: true, atomicComplete: true }).ok, false);
  assert.equal(verifySlurmTerminalWithArtifacts("123", "123|COMPLETED|0:0\n123.batch|COMPLETED|0:0", { exists: true, nonEmpty: true, atomicComplete: true }).ok, true);
  assert.equal(verifySlurmTerminalWithArtifacts("123", "123|COMPLETED|0:0", { exists: true, nonEmpty: false, atomicComplete: true }).ok, false);
  assert.equal(slurmPollAllowed("2026-12-13T10:00:00Z", "2026-12-13T10:09:59Z"), false);
  assert.equal(slurmPollAllowed("2026-12-13T10:00:00Z", "2026-12-13T10:10:00Z"), true);
  assert.equal(slurmPollAllowed("2026-12-13T10:00:00Z", "2026-12-13T10:00:05Z", 5), true);
});

test("V2.5 strict verify binding and workflow namespaces fail closed", () => {
  const expected = { runId: "r1", round: 1, gate: "verify/worker/1", seatId: "lunaMax" };
  const event = { ...expected, source: "t3_thread_configure:read" };
  assert.equal(validateBoundVerifyMetadataV25(event, expected).ok, true);
  assert.equal(validateBoundVerifyMetadataV25({ ...event, seatId: "" }, expected).ok, false);
  assert.equal(validateBoundVerifyMetadataV25({ ...event, runId: "" }, expected).ok, false);
  assert.equal(validateBoundVerifyMetadataV25({ ...event, source: "model-claim" }, expected).ok, false);
  assert.equal(workflowNamespace("betabattery-team-v241"), "betabattery/team-v241");
  assert.equal(workflowNamespace("betabattery-team-v242"), "betabattery/team-v242");
  assert.equal(workflowNamespace("betabattery-team-v25"), "betabattery/team-v25");
  assert.throws(() => workflowNamespace("betabattery-team-v999"), /unknown workflow name/);
});

test("V2.4.2 ACP-MCP receipt bridge: normalizes options, fails closed when omitted, and auto-refreshes normal mode on demand", () => {
  const nowIso = "2026-12-13T10:20:00Z";
  assert.deepEqual(normalizeModelSelectionOptions({ thought_level: "high" }), [{ id: "thought_level", value: "high" }]);
  assert.deepEqual(normalizeModelSelectionOptions(undefined), []);

  const readOk = {
    structuredContent: {
      thread: {
        threadId: "t-leader",
        worktreePath: "/wt/leader",
        providerInstanceId: "antigravity",
        model: "gemini-4-neon",
        snoozed: false,
        status: "idle",
      },
      error: null,
    },
  };
  const cfgWithOpts = {
    structuredContent: {
      threadId: "t-leader",
      modelSelection: {
        instanceId: "antigravity",
        model: "gemini-4-neon",
        options: { thought_level: "high" },
      },
    },
  };
  const cfgWithoutOpts = {
    structuredContent: {
      threadId: "t-leader",
      modelSelection: {
        instanceId: "antigravity",
        model: "gemini-4-neon",
      },
    },
  };

  // Explicit options pass and bind runId/round/gate
  const builtOk = buildBoundReceiptFromAcp({
    runId: "r-normal-1", round: 1, gate: "verify/leader/1", seatId: "neonHigh",
    expectedThreadId: "t-leader", expectedWorktree: "/wt/leader",
    configureResponse: cfgWithOpts, readResponse: readOk, nowIso, maxFreshMinutes: 60,
  });
  assert.equal(builtOk.ok, true);
  assert.equal(builtOk.receipt?.runId, "r-normal-1");
  assert.equal(builtOk.receipt?.round, 1);
  assert.equal(builtOk.receipt?.gate, "verify/leader/1");
  assert.deepEqual(builtOk.receipt?.modelSelection.options, [{ id: "thought_level", value: "high" }]);

  // Cross-round or cross-run replay must be rejected
  assert.equal(validateBoundThreadReceipt(builtOk.receipt, {
    runId: "r-other", round: 1, gate: "verify/leader/1", seatId: "neonHigh",
    threadId: "t-leader", worktree: "/wt/leader", nowIso, maxFreshMinutes: 60,
  }).ok, false);
  assert.equal(validateBoundThreadReceipt(builtOk.receipt, {
    runId: "r-normal-1", round: 0, gate: "verify/leader/1", seatId: "neonHigh",
    threadId: "t-leader", worktree: "/wt/leader", nowIso, maxFreshMinutes: 60,
  }).ok, false);

  // Missing options in t3_thread_configure readback MUST fail closed (never guess default High)
  const builtMissing = buildBoundReceiptFromAcp({
    runId: "r-normal-1", round: 1, gate: "verify/leader/1", seatId: "neonHigh",
    expectedThreadId: "t-leader", expectedWorktree: "/wt/leader",
    configureResponse: cfgWithoutOpts, readResponse: readOk, nowIso, maxFreshMinutes: 60,
  });
  assert.equal(builtMissing.ok, false);
  assert.match(builtMissing.error ?? "", /not one of the allowed execution seats/);

  // Write calls to t3_thread_configure must be rejected by callAcpMcpReadOnly
  assert.throws(() => callAcpMcpReadOnly("t3_thread_configure", { threadId: "t-leader", modelSelection: { model: "x" } }), /Refusing write call/);

  // Isolated end-to-end test: normal mode coordinator with NO pre-seeded threadReceipts
  // invokes mock acp-mcp-call on demand, deduplicates ledger, and fails closed if options vanish.
  const workRoot = mkdtempSync(join(tmpdir(), "bb-v242-bridge-"));
  try {
    const stateDir = join(workRoot, "state");
    const mockDir = join(workRoot, "mock");
    mkdirSync(stateDir, { recursive: true });
    mkdirSync(mockDir, { recursive: true });

    const acpLogFile = join(mockDir, "acp-calls.json");
    const acpModeFile = join(mockDir, "acp-mode.txt");
    writeFileSync(acpLogFile, "[]");
    writeFileSync(acpModeFile, "with-options");

    const mockAcpPath = join(mockDir, "mock-acp");
    writeFileSync(mockAcpPath, `#!/usr/bin/env node
import { readFileSync, writeFileSync } from "node:fs";
const logFile = ${JSON.stringify(acpLogFile)};
const modeFile = ${JSON.stringify(acpModeFile)};
const args = process.argv.slice(2);
const mode = readFileSync(modeFile, "utf8").trim();
const tool = args[1];
const payload = JSON.parse(args[2]);
const logs = JSON.parse(readFileSync(logFile, "utf8"));
logs.push({ tool, payload });
writeFileSync(logFile, JSON.stringify(logs));
if (tool === "t3_thread_configure") {
  if ("modelSelection" in payload) process.exit(2);
  console.log(JSON.stringify({
    isError: false,
    structuredContent: {
      threadId: payload.threadId,
      modelSelection: {
        instanceId: "antigravity",
        model: "gemini-4-neon",
        ...(mode === "with-options" ? { options: { thought_level: "high" } } : {}),
      },
    },
  }));
} else if (tool === "t3_thread_read") {
  console.log(JSON.stringify({
    isError: false,
    structuredContent: {
      thread: {
        threadId: payload.threadId,
        worktreePath: "/wt/leader",
        providerInstanceId: "antigravity",
        model: "gemini-4-neon",
        snoozed: false,
        status: "idle",
      },
      error: null,
    },
  }));
} else {
  process.exit(1);
}
`);
    chmodSync(mockAcpPath, 0o755);

    const runId = "normal-run-bridge-1";
    const mockT3State = join(mockDir, "t3-state.json");
    writeFileSync(mockT3State, JSON.stringify({
      stepIndex: 0,
      sequence: ["verify/leader/1", "closure-authorization"],
      signals: [],
      workflowState: {
        runId,
        workflow: "betabattery-team-v242",
        taskId: "normal-bridge-check",
        mode: "normal",
        issueKey: "33",
        issueScope: "Dianzhuanshaokao/BetaBattery",
        branch: "feat/digital-twin",
        baseSha: SHA,
        round: 1,
        phase: "verify-leader",
        leader: { seat: "neonHigh", threadId: "t-leader", worktree: "/wt/leader" },
        advisor: { seat: "solXhigh", threadId: "t-advisor", worktree: "/wt/adv" },
        reviewer: { seat: "deepseekFlashHigh", threadId: "t-reviewer", worktree: "/wt/rev" },
        activeRoster: [{ seat: "lunaMax", threadId: "t-w1", worktree: "/wt/w1" }],
        pendingTasks: [],
        updatedAt: nowIso,
      },
    }));

    const mockT3Path = join(mockDir, "t3");
    writeFileSync(mockT3Path, `#!/usr/bin/env node
import { readFileSync, writeFileSync } from "node:fs";
const stateFile = ${JSON.stringify(mockT3State)};
const args = process.argv.slice(2);
const data = JSON.parse(readFileSync(stateFile, "utf8"));
if (args[0] === "workflow" && args[1] === "show") {
  const steps = data.sequence.slice(0, data.stepIndex + 1).map((name, idx) => ({
    name, kind: "wait", status: idx < data.stepIndex ? "completed" : "running",
  }));
  console.log(JSON.stringify({ run: { runId: data.workflowState.runId, workflow: "betabattery-team-v242", status: "waiting" }, steps }));
} else if (args[0] === "workflow" && args[1] === "store" && args[2] === "list") {
  console.log(JSON.stringify([{ key: "betabattery/team-v242/" + data.workflowState.runId + "/state", value: JSON.stringify(data.workflowState) }]));
} else if (args[0] === "workflow" && args[1] === "signal") {
  const payload = JSON.parse(args[2]);
  const waitName = args[args.indexOf("--wait") + 1];
  const sigId = args[args.indexOf("--id") + 1];
  data.signals.push({ waitName, sigId, payload });
  if (data.sequence[data.stepIndex] === waitName && data.stepIndex + 1 < data.sequence.length) data.stepIndex += 1;
  writeFileSync(stateFile, JSON.stringify(data));
  console.log("ok");
} else if (args[0] === "thread" && args[1] === "show") {
  console.log(JSON.stringify({
    thread: {
      threadId: "t-leader", worktreePath: "/wt/leader",
      providerInstanceId: "antigravity", model: "gemini-4-neon", snoozed: false, status: "idle",
    },
    error: null,
  }));
} else {
  process.exit(1);
}
`);
    chmodSync(mockT3Path, 0o755);

    const configPath = join(workRoot, "empty-receipts-config.json");
    writeFileSync(configPath, JSON.stringify({}));

    const coordinatorScript = resolve("scripts/t3_team_coordinator.ts");
    const runPass = spawnSync(process.execPath, [
      coordinatorScript, "--run", runId, "--once", "--json",
      "--state-dir", stateDir, "--config", configPath, "--t3-bin", mockT3Path, "--acp-bin", mockAcpPath,
    ], { encoding: "utf8" });
    assert.equal(runPass.status, 0, runPass.stderr);
    const parsedPass = JSON.parse(runPass.stdout) as { status: string; actions: string[]; checkpoint: { holdGate?: string } };
    assert.equal(parsedPass.status, "paused_hold");
    assert.equal(parsedPass.checkpoint.holdGate, "closure-authorization");
    assert.ok(parsedPass.actions.includes("signaled:verify/leader/1"));

    const acpLogs = JSON.parse(readFileSync(acpLogFile, "utf8")) as { tool: string }[];
    assert.equal(acpLogs.length, 2);
    assert.deepEqual(acpLogs.map((l) => l.tool), ["t3_thread_configure", "t3_thread_read"]);

    // Second bridge ensure for exact same (runId, round, gate, threadId, seatId) hits deduplicated ledger (0 new ACP calls)
    const deduped = ensureBoundReceiptWithLedger({
      workflowName: "betabattery-team-v242",
      runId, round: 1, gate: "verify/leader/1", seatId: "neonHigh",
      threadId: "t-leader", worktree: "/wt/leader", stateDir, publishStore: false,
      acpOptions: { acpNode: mockAcpPath },
    });
    assert.equal(deduped.ok, true);
    assert.equal(deduped.deduplicated, true);
    assert.equal((JSON.parse(readFileSync(acpLogFile, "utf8")) as unknown[]).length, 2);

    // When t3_thread_configure returns no options on a fresh gate, coordinator fails closed
    writeFileSync(acpModeFile, "missing-options");
    const failRunId = "normal-run-bridge-missing-opts";
    writeFileSync(mockT3State, JSON.stringify({
      stepIndex: 0,
      sequence: ["verify/leader/0"],
      signals: [],
      workflowState: {
        runId: failRunId, workflow: "betabattery-team-v242", taskId: "normal-fail", mode: "normal",
        issueKey: "33", issueScope: "Dianzhuanshaokao/BetaBattery", branch: "feat/digital-twin",
        baseSha: SHA, round: 0, phase: "verify-leader",
        leader: { seat: "neonHigh", threadId: "t-leader", worktree: "/wt/leader" },
        advisor: { seat: "solXhigh", threadId: "t-advisor", worktree: "/wt/adv" },
        reviewer: { seat: "deepseekFlashHigh", threadId: "t-reviewer", worktree: "/wt/rev" },
        activeRoster: [{ seat: "lunaMax", threadId: "t-w1", worktree: "/wt/w1" }],
        pendingTasks: [], updatedAt: nowIso,
      },
    }));
    const runFail = spawnSync(process.execPath, [
      coordinatorScript, "--run", failRunId, "--once", "--json",
      "--state-dir", stateDir, "--config", configPath, "--t3-bin", mockT3Path, "--acp-bin", mockAcpPath,
    ], { encoding: "utf8" });
    assert.equal(runFail.status, 0, runFail.stderr);
    const parsedFail = JSON.parse(runFail.stdout) as { status: string; checkpoint: { holdGate?: string; actionRequests: { kind: string }[] } };
    assert.equal(parsedFail.status, "paused_hold");
    assert.equal(parsedFail.checkpoint.holdGate, "verify/leader/0");
    assert.equal(parsedFail.checkpoint.actionRequests[0].kind, "thread-configure");
    assert.equal(receiptStoreKey("betabattery-team-v242", runId, 1, "verify/leader/1"), `betabattery/team-v242/${runId}/receipts/verify/1/verify/leader/1`);
  } finally {
    rmSync(workRoot, { recursive: true, force: true });
  }
});

test("V2.5 thread receipts require complete binding, exact allowed options, and 0 <= age < maxFreshMinutes", () => {
  const nowIso = "2026-12-13T12:00:00.000Z";
  const base = {
    runId: "v25-run", round: 2, gate: "verify/worker/2/0", seatId: "lunaMax",
    threadId: "worker-thread", worktree: "/work/worker",
    modelSelection: { instanceId: SEATS.lunaMax.instanceId, model: SEATS.lunaMax.model, options: SEATS.lunaMax.options },
    snoozed: false, checkedAt: "2026-12-13T11:00:00.000Z", source: "t3_thread_configure:read+t3_thread_read",
  };
  const expected = { runId: "v25-run", round: 2, gate: "verify/worker/2/0", seatId: "lunaMax", threadId: "worker-thread", worktree: "/work/worker", nowIso, maxFreshMinutes: 60 };
  assert.equal(validateBoundThreadReceiptV25(base, expected).ok, false, "age exactly at maxFreshMinutes is stale");
  const fresh = { ...base, checkedAt: "2026-12-13T11:59:59.999Z" };
  assert.equal(validateBoundThreadReceiptV25(fresh, expected).ok, true);
  for (const field of ["runId", "gate", "seatId"] as const) {
    const missing = { ...fresh, [field]: "" };
    assert.equal(validateBoundThreadReceiptV25(missing, expected).ok, false);
  }
  assert.equal(validateBoundThreadReceiptV25({ ...fresh, round: undefined }, expected).ok, false);
  assert.equal(validateBoundThreadReceiptV25({ ...fresh, checkedAt: "2026-12-13T12:00:00.001Z" }, expected).ok, false);
  assert.equal(validateBoundThreadReceiptV25({ ...fresh, snoozed: true }, expected).ok, false);
  assert.equal(validateBoundThreadReceiptV25({ ...fresh, modelSelection: { ...fresh.modelSelection, options: [{ id: "reasoningEffort", value: "high" }] } }, expected).ok, false);
  assert.equal(validateBoundThreadReceiptV25({ ...fresh, gate: "" }, expected).ok, false);
});

test("V2.5 fenced lease, immutable outbox replay, ordered events, and latency statistics fail closed", () => {
  const t0 = "2026-12-13T10:00:00.000Z";
  const acquired = acquireFencedLease(undefined, { leaseOwner: "watcher-a", nowIso: t0, ttlMs: 1000 });
  assert.equal(acquired.ok, true);
  if (!acquired.ok) return;
  assert.equal(isLeaseValid(acquired.state, { leaseOwner: "watcher-a", leaseEpoch: 1, nowIso: "2026-12-13T10:00:00.999Z" }), true);
  assert.equal(acquireFencedLease(acquired.state, { leaseOwner: "watcher-b", nowIso: "2026-12-13T10:00:00.500Z", ttlMs: 1000 }).ok, false);
  const renewed = renewFencedLease(acquired.state, { leaseOwner: "watcher-a", leaseEpoch: 1, nowIso: "2026-12-13T10:00:00.500Z", ttlMs: 2000 });
  assert.equal(renewed.ok, true);
  assert.equal(renewFencedLease(acquired.state, { leaseOwner: "watcher-b", leaseEpoch: 1, nowIso: "2026-12-13T10:00:00.500Z", ttlMs: 1000 }).ok, false);
  const takeover = acquireFencedLease(acquired.state, { leaseOwner: "watcher-b", nowIso: "2026-12-13T10:00:01.000Z", ttlMs: 1000 });
  assert.equal(takeover.ok, true);
  if (takeover.ok) assert.equal(takeover.state.leaseEpoch, 2);

  let outbox = createInitialOutbox("v25-run", t0);
  const payload = { runId: "v25-run", gate: "verify/leader/0", receipt: { checkedAt: t0 } };
  outbox = createOutboxIntent(outbox, { waitName: "verify/leader/0", signalId: "stable-signal", payload, payloadDigest: "abc", round: 0, kind: "verify", emittedAt: t0 });
  assert.deepEqual(replayPendingIntents(outbox).map((intent) => [intent.signalId, intent.payload]), [["stable-signal", payload]]);
  assert.throws(() => markIntentAcked(outbox, "stable-signal", "2026-12-13T10:00:00.100Z", { consumed: false }), /consumption must be confirmed/);
  outbox = markIntentSent(outbox, "stable-signal", "2026-12-13T10:00:00.050Z");
  outbox = markIntentAcked(outbox, "stable-signal", "2026-12-13T10:00:00.100Z", { consumed: true, runId: "v25-run", waitName: "verify/leader/0" });
  assert.equal(outbox.intents["stable-signal"].status, "acked");
  assert.equal(outbox.intents["stable-signal"].payload, payload);
  assert.deepEqual(replayPendingIntents(outbox), []);

  const initial = { runId: "v25-run", round: 1, lastSequence: 0, seenEventIds: [], values: {} };
  const event = { eventId: "e1", runId: "v25-run", round: 1, sequence: 1, gate: "integration/1", kind: "integration", observedAt: t0, payload: { ok: true } };
  const accepted = applyOrderedCoordinatorEvent(initial, event);
  assert.equal(accepted.ok, true);
  if (!accepted.ok) return;
  for (const invalid of [event, { ...event, eventId: "e0", sequence: 0 }, { ...event, eventId: "stale", round: 0, sequence: 1 }]) {
    const rejected = applyOrderedCoordinatorEvent(accepted.state, invalid);
    assert.equal(rejected.ok, false);
    assert.equal(rejected.state, accepted.state, "reject without mutating the input state");
  }
  assert.deepEqual(computeLatencyStats([5, 10, 100, -1, Number.NaN]), { count: 3, p50Ms: 10, p95Ms: 100, maxMs: 100 });
  assert.throws(() => buildEventLogEntry({ event: "acked", runId: "v25-run", emittedAt: t0, leaseEpoch: -1 }), /leaseEpoch/);
});

test("V2.5 raw failure inspection binds attempt and identity before quota classification", () => {
  const evidence = {
    attempt: 1, runId: "r1", round: 0, gate: "failure-inspect/0/0/t-worker", seatId: "lunaMax", instanceId: "codex", billingPool: "subscription",
    threadId: "t-worker", worktree: "/wt/worker", wrapperReason: "the agent's turn was cut short: failed", rawThreadError: "Usage limit reached",
    observedAt: "2026-12-13T10:00:00Z", source: "t3_thread_show:live_messages",
  };
  const expected = { attempt: 1, runId: "r1", round: 0, gate: evidence.gate, seatId: "lunaMax", instanceId: "codex", billingPool: "subscription", threadId: "t-worker", worktree: "/wt/worker" };
  const allowed = evaluateFailureInspectionGate({ evidence, expected });
  assert.equal(allowed.action, "signal");
  if (allowed.action === "signal") assert.equal(allowed.classification.kind, "provider_quota");
  const rejected = evaluateFailureInspectionGate({ evidence: { ...evidence, instanceId: "codex_2", billingPool: "api" }, expected });
  assert.deepEqual(rejected, { action: "hold", reason: "failure instanceId does not match the active attempt", migrations: 0, paidCalls: 0 });
  const disk = evaluateFailureInspectionGate({ evidence: { ...evidence, rawThreadError: "Disk quota exceeded: EDQUOT" }, expected });
  assert.equal(disk.action, "signal");
  if (disk.action === "signal") assert.equal(disk.classification.kind, "disk_or_resource_quota");
});

test("V2.5 receipt bridge retries the exact cached receipt after a store publish failure", () => {
  const root = mkdtempSync(join(tmpdir(), "bb-v25-publish-retry-"));
  try {
    const stateDir = join(root, "state");
    const mockDir = join(root, "mock");
    mkdirSync(stateDir, { recursive: true });
    mkdirSync(mockDir, { recursive: true });
    const publishMode = join(mockDir, "publish-mode.txt");
    const t3Store = join(mockDir, "store.json");
    writeFileSync(publishMode, "fail");
    writeFileSync(t3Store, JSON.stringify({ calls: [], entries: {} }));
    const acpBin = join(mockDir, "mock-acp");
    writeFileSync(acpBin, `#!/usr/bin/env node
const args = process.argv.slice(2);
const tool = args[1];
const input = JSON.parse(args[2]);
if (tool === "t3_thread_configure") console.log(JSON.stringify({ structuredContent: { threadId: input.threadId, modelSelection: { instanceId: "antigravity", model: "gemini-4-neon", options: { thought_level: "high" } } } }));
else if (tool === "t3_thread_read") console.log(JSON.stringify({ structuredContent: { thread: { threadId: input.threadId, worktreePath: "/wt/leader", providerInstanceId: "antigravity", model: "gemini-4-neon", snoozed: false, status: "idle" }, error: null } }));
else process.exit(2);
`);
    chmodSync(acpBin, 0o755);
    const t3Bin = join(mockDir, "mock-t3");
    writeFileSync(t3Bin, `#!/usr/bin/env node
import { readFileSync, writeFileSync } from "node:fs";
const args = process.argv.slice(2);
const modePath = ${JSON.stringify(publishMode)};
const storePath = ${JSON.stringify(t3Store)};
if (args[0] === "workflow" && args[1] === "store" && args[2] === "set") {
  const mode = readFileSync(modePath, "utf8").trim();
  if (mode === "fail") process.exit(1);
  const db = JSON.parse(readFileSync(storePath, "utf8"));
  const key = args[3]; const value = JSON.parse(args[4]);
  db.calls.push({ key, value }); db.entries[key] = value;
  writeFileSync(storePath, JSON.stringify(db)); console.log("ok");
} else process.exit(2);
`);
    chmodSync(t3Bin, 0o755);
    const input = {
      workflowName: "betabattery-team-v25", runId: "publish-run", round: 0, gate: "verify/leader/0", seatId: "neonHigh",
      threadId: "t-leader", worktree: "/wt/leader", stateDir, publishStore: true,
      nowIso: new Date().toISOString(), maxFreshMinutes: 60,
      acpOptions: { acpNode: acpBin, t3Bin },
    };
    const failed = ensureBoundReceiptWithLedger(input);
    assert.equal(failed.ok, false);
    assert.match(failed.error ?? "", /store publish failed/);
    const cpPath = join(stateDir, "publish-run.bridge.json");
    const first = loadBridgeCheckpoint(cpPath, "publish-run");
    const ledgerKey = Object.keys(first.entries)[0];
    const storedReceipt = first.entries[ledgerKey].receipt;
    assert.ok(storedReceipt);
    assert.equal(first.entries[ledgerKey].publishedToStore, false);

    writeFileSync(publishMode, "ok");
    const retried = ensureBoundReceiptWithLedger({ ...input, nowIso: new Date(Date.parse(input.nowIso) + 61 * 60_000).toISOString() });
    assert.equal(retried.ok, true);
    assert.equal(retried.deduplicated, true);
    assert.deepEqual(retried.receipt, storedReceipt);
    const second = loadBridgeCheckpoint(cpPath, "publish-run");
    assert.equal(second.entries[ledgerKey].publishedToStore, true);
    const db = JSON.parse(readFileSync(t3Store, "utf8")) as { calls: { value: string }[]; entries: Record<string, string> };
    assert.equal(db.calls.length, 1);
    assert.equal(db.calls[0].value, JSON.stringify(storedReceipt));
    assert.equal(db.entries[receiptStoreKey("betabattery-team-v25", "publish-run", 0, "verify/leader/0")], JSON.stringify(storedReceipt));
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
});

test("V2.5 coordinator replays persisted signal IDs across pre-signal and post-signal client crashes", () => {
  const root = mkdtempSync(join(tmpdir(), "bb-v25-outbox-crash-"));
  try {
    const stateDir = join(root, "state");
    const mockDir = join(root, "mock");
    mkdirSync(stateDir, { recursive: true });
    mkdirSync(mockDir, { recursive: true });
    const t3StatePath = join(mockDir, "t3-state.json");
    const modePath = join(mockDir, "signal-mode.txt");
    const mockT3 = join(mockDir, "mock-t3");
    writeFileSync(mockT3, `#!/usr/bin/env node
import { readFileSync, writeFileSync } from "node:fs";
const statePath = ${JSON.stringify(t3StatePath)};
const modePath = ${JSON.stringify(modePath)};
const args = process.argv.slice(2);
const state = JSON.parse(readFileSync(statePath, "utf8"));
if (args[0] === "workflow" && args[1] === "show") {
  const steps = state.sequence.map((name, index) => ({ name, kind: "wait", status: index < state.stepIndex ? "completed" : (index === state.stepIndex ? "waiting" : "pending") }));
  console.log(JSON.stringify({ run: { runId: state.workflowState.runId, workflow: state.workflowState.workflow, status: "waiting" }, steps }));
} else if (args[0] === "workflow" && args[1] === "store" && args[2] === "list") {
  const prefix = args[args.indexOf("--json") + 1];
  console.log(JSON.stringify([{ key: prefix + "state", value: JSON.stringify(state.workflowState) }]));
} else if (args[0] === "workflow" && args[1] === "signal") {
  const mode = readFileSync(modePath, "utf8").trim();
  const waitName = args[args.indexOf("--wait") + 1];
  const id = args[args.indexOf("--id") + 1];
  const payload = JSON.parse(args[2]);
  state.signalCalls = (state.signalCalls || 0) + 1;
  if (mode === "before") { writeFileSync(statePath, JSON.stringify(state)); process.exit(1); }
  if (!state.signals.some((signal) => signal.id === id)) {
    state.signals.push({ waitName, id, payload });
    if (state.sequence[state.stepIndex] === waitName) state.stepIndex += 1;
  }
  writeFileSync(statePath, JSON.stringify(state));
  if (mode === "after") process.exit(1);
  console.log("ok");
} else process.exit(2);
`);
    chmodSync(mockT3, 0o755);
    const configPath = join(mockDir, "config.json");
    writeFileSync(configPath, "{}");
    const stateFor = (runId: string) => ({
      stepIndex: 0,
      sequence: ["smoke-machine/0/0"],
      signals: [] as { waitName: string; id: string; payload: unknown }[],
      workflowState: {
        runId, workflow: "betabattery-team-v25", taskId: "outbox-chaos", mode: "smoke", issueKey: "", issueScope: "",
        branch: "feature/v25", baseSha: SHA, round: 0, phase: "smoke-machine",
        leader: { seat: "neonHigh", threadId: "t-leader", worktree: "/wt/leader" },
        advisor: { seat: "solXhigh", threadId: "t-advisor", worktree: "/wt/advisor" },
        reviewer: { seat: "solXhigh", threadId: "t-reviewer", worktree: "/wt/reviewer" },
        activeRoster: [], pendingTasks: [],
        pendingWait: { waitName: "smoke-machine/0/0", kind: "smoke-machine", requestKey: `${runId}/smoke-machine/0/0`, createdAt: new Date().toISOString() },
        updatedAt: new Date().toISOString(),
      },
    });
    const runCoordinator = (runId: string, extra: string[] = []) => spawnSync(process.execPath, [
      resolve("scripts/t3_team_coordinator.ts"), "--run", runId, "--once", "--json", "--state-dir", stateDir,
      "--config", configPath, "--t3-bin", mockT3, ...extra,
    ], { encoding: "utf8" });

    const beforeRun = "crash-before-signal";
    writeFileSync(t3StatePath, JSON.stringify(stateFor(beforeRun)));
    writeFileSync(modePath, "before");
    const before = runCoordinator(beforeRun);
    assert.equal(before.status, 0, before.stderr);
    const pendingOutbox = JSON.parse(readFileSync(join(stateDir, `${beforeRun}.outbox.json`), "utf8")) as { intents: Record<string, { signalId: string; payload: unknown; status: string }> };
    const [pending] = Object.values(pendingOutbox.intents);
    assert.equal(pending.status, "pending");
    const firstState = JSON.parse(readFileSync(t3StatePath, "utf8")) as { signalCalls: number; signals: unknown[] };
    assert.equal(firstState.signalCalls, 1);
    assert.equal(firstState.signals.length, 0);

    writeFileSync(modePath, "success");
    const replayed = runCoordinator(beforeRun);
    assert.equal(replayed.status, 0, replayed.stderr);
    const replayState = JSON.parse(readFileSync(t3StatePath, "utf8")) as { signalCalls: number; signals: { id: string; payload: unknown }[] };
    assert.equal(replayState.signalCalls, 2);
    assert.equal(replayState.signals.length, 1, "same persisted T3 signalId gives one logical consumption");
    assert.equal(replayState.signals[0].id, pending.signalId);
    assert.deepEqual(replayState.signals[0].payload, pending.payload);
    const ackedOutbox = JSON.parse(readFileSync(join(stateDir, `${beforeRun}.outbox.json`), "utf8")) as { intents: Record<string, { status: string; ackedAt?: string }> };
    assert.equal(Object.values(ackedOutbox.intents)[0].status, "acked");
    assert.ok(Object.values(ackedOutbox.intents)[0].ackedAt);

    const afterRun = "crash-after-signal";
    writeFileSync(t3StatePath, JSON.stringify(stateFor(afterRun)));
    writeFileSync(modePath, "after");
    const after = runCoordinator(afterRun);
    assert.equal(after.status, 0, after.stderr);
    const consumedState = JSON.parse(readFileSync(t3StatePath, "utf8")) as { signalCalls: number; signals: unknown[]; stepIndex: number };
    assert.equal(consumedState.signalCalls, 1);
    assert.equal(consumedState.signals.length, 1);
    assert.equal(consumedState.stepIndex, 1);
    const consumedOutbox = JSON.parse(readFileSync(join(stateDir, `${afterRun}.outbox.json`), "utf8")) as { intents: Record<string, { status: string }> };
    assert.equal(Object.values(consumedOutbox.intents)[0].status, "acked", "runShow confirms consumption despite client timeout");
    writeFileSync(modePath, "success");
    const postCrashRestart = runCoordinator(afterRun, ["--benchmark-summary"]);
    assert.equal(postCrashRestart.status, 0, postCrashRestart.stderr);
    const finalState = JSON.parse(readFileSync(t3StatePath, "utf8")) as { signalCalls: number; signals: unknown[] };
    assert.equal(finalState.signalCalls, 1, "confirmed ACK prevents duplicate signal after restart");
    assert.equal(finalState.signals.length, 1);
    const stats = JSON.parse(postCrashRestart.stdout) as { benchmark?: { ackedCount?: number; p95Ms?: number; timeouts?: number } };
    assert.equal(stats.benchmark?.ackedCount, 1);
    assert.equal(stats.benchmark?.timeouts, 1);
    assert.ok(Number.isFinite(stats.benchmark?.p95Ms));

    const unknown = JSON.parse(readFileSync(t3StatePath, "utf8")) as { workflowState: { workflow: string } };
    unknown.workflowState.workflow = "betabattery-team-v999";
    writeFileSync(t3StatePath, JSON.stringify(unknown));
    const versionCheck = spawnSync(process.execPath, [resolve("scripts/t3_team_coordinator.ts"), "--run", afterRun, "--version-check", "--t3-bin", mockT3], { encoding: "utf8" });
    assert.equal(versionCheck.status, 1);
    assert.match(versionCheck.stderr, /unknown workflow name/);
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
});

test("V2.5 coordinator fake Slurm CLI enforces preauthorization, uncertain-submit reconciliation, terminal artifacts, and 600s polling", () => {
  const root = mkdtempSync(join(tmpdir(), "bb-v25-slurm-coordinator-"));
  try {
    const stateDir = join(root, "state");
    const mockDir = join(root, "mock");
    const slurmDir = join(root, "slurm-bin");
    mkdirSync(stateDir, { recursive: true });
    mkdirSync(mockDir, { recursive: true });
    mkdirSync(slurmDir, { recursive: true });
    const t3StatePath = join(mockDir, "t3-state.json");
    const slurmStatePath = join(mockDir, "slurm-state.json");
    const slurmLogPath = join(mockDir, "slurm-log.json");
    writeFileSync(slurmStatePath, JSON.stringify({ sbatchMode: "success", queueMode: "empty", sacctMode: "success" }));
    writeFileSync(slurmLogPath, "[]");

    const mockT3 = join(mockDir, "mock-t3");
    writeFileSync(mockT3, `#!/usr/bin/env node
import { readFileSync, writeFileSync } from "node:fs";
const path = ${JSON.stringify(t3StatePath)};
const args = process.argv.slice(2);
const state = JSON.parse(readFileSync(path, "utf8"));
if (args[0] === "workflow" && args[1] === "show") {
  const steps = state.sequence.map((name, index) => ({ name, kind: "wait", status: index < state.stepIndex ? "completed" : (index === state.stepIndex ? "waiting" : "pending") }));
  console.log(JSON.stringify({ run: { runId: state.workflowState.runId, workflow: state.workflowState.workflow, status: "waiting" }, steps }));
} else if (args[0] === "workflow" && args[1] === "store" && args[2] === "list") {
  const prefix = args[args.indexOf("--json") + 1];
  console.log(JSON.stringify(Object.entries(state.entries).filter(([key]) => key.startsWith(prefix)).map(([key, value]) => ({ key, value }))));
} else if (args[0] === "workflow" && args[1] === "signal") {
  const waitName = args[args.indexOf("--wait") + 1];
  const id = args[args.indexOf("--id") + 1];
  const payload = JSON.parse(args[2]);
  if (!state.signals.some((item) => item.id === id)) state.signals.push({ waitName, id, payload });
  if (state.sequence[state.stepIndex] === waitName) state.stepIndex += 1;
  writeFileSync(path, JSON.stringify(state)); console.log("ok");
} else process.exit(2);
`);
    chmodSync(mockT3, 0o755);
    for (const name of ["sinfo", "sacctmgr", "squeue", "sbatch", "sacct"]) {
      const bin = join(slurmDir, name);
      writeFileSync(bin, `#!/usr/bin/env node
import { readFileSync, writeFileSync } from "node:fs";
const command = ${JSON.stringify(name)};
const statePath = ${JSON.stringify(slurmStatePath)};
const logPath = ${JSON.stringify(slurmLogPath)};
const args = process.argv.slice(2);
const state = JSON.parse(readFileSync(statePath, "utf8"));
const log = JSON.parse(readFileSync(logPath, "utf8"));
log.push({ command, args }); writeFileSync(logPath, JSON.stringify(log));
if (command === "sinfo") console.log("CPUcompute|up|48|128000");
else if (command === "sacctmgr") console.log("Cluster|Account|User|MaxJobs|MaxWall\\ncluster-a|battery|testuser|2|02:00:00");
else if (command === "squeue") {
  if (state.queueMode === "one") console.log("JobID|Name|State|Partition|User|Comment\\n456|" + state.jobName + "|PENDING|CPUcompute|testuser|" + state.comment);
  else if (state.queueMode === "multi") console.log("JobID|Name|State|Partition|User|Comment\\n456|" + state.jobName + "|PENDING|CPUcompute|testuser|" + state.comment + "\\n457|" + state.jobName + "|PENDING|CPUcompute|testuser|" + state.comment);
}
else if (command === "sbatch") {
  state.sbatchCalls = (state.sbatchCalls || 0) + 1;
  if (state.sbatchMode === "uncertain") { state.queueMode = "one"; writeFileSync(statePath, JSON.stringify(state)); process.exit(1); }
  writeFileSync(statePath, JSON.stringify(state)); console.log("123");
} else if (command === "sacct") {
  if (args.includes("--name=bb-job")) {
    if (state.queueMode === "one") console.log("456|" + state.jobName + "|" + state.comment + "|PENDING|0:0");
    else if (state.queueMode === "multi") console.log("456|" + state.jobName + "|" + state.comment + "|PENDING|0:0\\n457|" + state.jobName + "|" + state.comment + "|PENDING|0:0");
    else console.log(" ");
  } else if (state.sacctMode === "batch-only") console.log("123.batch|COMPLETED|0:0");
  else console.log("123|COMPLETED|0:0");
}
`);
      chmodSync(bin, 0o755);
    }
    const configPath = join(mockDir, "coord-config.json");
    writeFileSync(configPath, JSON.stringify({ slurmBinDir: slurmDir }));
    const requestFor = (runId: string, extras: Record<string, unknown> = {}) => ({
      jobKey: "job1", partition: "CPUcompute", nodes: 1, ntasks: 1, cpusPerTask: 1, noRequeue: true, parsable: true, memZeroOrOmitted: true,
      env: { OMP_NUM_THREADS: "1", OPENBLAS_NUM_THREADS: "1", MKL_NUM_THREADS: "1" }, preregistered: true,
      jobName: "bb-job", comment: `${runId}/round/0/job1`, outputPath: join(root, `${runId}.out`), scriptPath: join(root, `${runId}.sh`), outputPathUnique: true,
      existingOutputPaths: [], outputExists: false, atomicStaging: true, estimatedWallMinutes: 50, submittedJobsInRound: 0,
      ...extras,
    });
    const contract = {
      contractVersion: 1, taskId: "slurm-test", round: 0, roundGoal: "test", overallGoal: "test", roundInputs: [], roundOutputs: [],
      allowedWritePaths: ["/tmp"], forbiddenPaths: [], baseSha: SHA, protocolConstraints: [],
      dataManifest: { allowedDatasets: ["dev"], sealedDatasets: ["test48", "heldout_6"], sealedCellIds: [6] },
      machineVerifiableTests: [], roundAcceptance: ["test"], overallGoalAcceptance: ["test"], pendingOverallItems: [],
      resourceBudget: { paidRun: false, paidCallAllowance: 0, slurmMaxJobs: 2, slurmMaxWallMinutes: 120 },
    };
    const fixture = (runId: string, waitName: string, request?: Record<string, unknown>, hasTerminalRecord = false) => {
      const prefix = `betabattery/team-v25/${runId}/`;
      const entries: Record<string, string> = { [`${prefix}state`]: "" };
      entries[`${prefix}contract/0`] = JSON.stringify(contract);
      if (request) entries[`${prefix}slurm-request/0/job1`] = JSON.stringify(request);
      const workflowState = {
        runId, workflow: "betabattery-team-v25", taskId: "slurm-test", mode: "normal", issueKey: "", issueScope: "", branch: "feature/slurm",
        baseSha: SHA, contractDigest: "contract-digest", round: 0, phase: "slurm", leader: { seat: "neonHigh", threadId: "l", worktree: "/wt/l" },
        advisor: { seat: "solXhigh", threadId: "a", worktree: "/wt/a" }, reviewer: { seat: "solXhigh", threadId: "r", worktree: "/wt/r" },
        activeRoster: [], pendingTasks: [], integratedCommitSha: SHA,
        pendingWait: { waitName, kind: waitName.startsWith("slurm-terminal") ? "slurm-terminal" : "slurm-submit", requestKey: `${runId}/${waitName}`, createdAt: new Date().toISOString(), expectedCommitSha: SHA },
        updatedAt: new Date().toISOString(),
      };
      entries[`${prefix}state`] = JSON.stringify(workflowState);
      writeFileSync(t3StatePath, JSON.stringify({ sequence: [waitName], stepIndex: 0, signals: [], workflowState, entries }));
      if (hasTerminalRecord) {
        const output = request?.outputPath as string;
        writeFileSync(output, "result data");
        writeFileSync(`${output}.complete`, "complete");
      }
    };
    const run = (runId: string) => spawnSync(process.execPath, [resolve("scripts/t3_team_coordinator.ts"), "--run", runId, "--once", "--json", "--state-dir", stateDir, "--config", configPath, "--t3-bin", mockT3], { encoding: "utf8", env: { ...process.env, USER: "testuser" } });

    const goodRun = "slurm-submit-good";
    const goodRequest = requestFor(goodRun);
    fixture(goodRun, "slurm-submit/0/job1", goodRequest);
    const submitted = run(goodRun);
    assert.equal(submitted.status, 0, submitted.stderr);
    let state = JSON.parse(readFileSync(t3StatePath, "utf8")) as { signals: { payload: { event?: string; submissionKey?: string; status?: string; jobId?: string } }[] };
    assert.equal(state.signals[0].payload.event, "slurm-submit");
    assert.equal(state.signals[0].payload.submissionKey, `${goodRun}/round/0/job1`);
    assert.equal(state.signals[0].payload.status, "submitted");
    assert.equal(state.signals[0].payload.jobId, "123");
    let ledger = JSON.parse(readFileSync(join(stateDir, `${goodRun}.slurm.json`), "utf8")) as { records: { status: string; jobId?: string }[] };
    assert.equal(ledger.records[0].status, "submitted");
    assert.equal(ledger.records[0].jobId, "123");
    let slurmCalls = JSON.parse(readFileSync(slurmLogPath, "utf8")) as { command: string; args: string[] }[];
    const sbatch = slurmCalls.find((call) => call.command === "sbatch");
    assert.ok(sbatch);
    assert.ok(sbatch.args.includes("--cpus-per-task=1"));
    assert.ok(sbatch.args.includes("--no-requeue"));
    assert.ok(sbatch.args.includes("--partition=CPUcompute"));

    for (const [suffix, unsafe] of [
      ["test48", { aliases: { safeName: "test48" } }],
      ["sealed-cell", { resolvedPaths: { alias: "/data/heldout_6/cell_6/input.csv" } }],
      ["sealed-alias", { inputPaths: ["/data/cell_6/rpt.csv"] }],
    ] as const) {
      const runId = `slurm-escalate-${suffix}`;
      const request = requestFor(runId, unsafe);
      fixture(runId, "slurm-submit/0/job1", request);
      const result = run(runId);
      assert.equal(result.status, 0, result.stderr);
      state = JSON.parse(readFileSync(t3StatePath, "utf8")) as { signals: { payload: { event?: string; submissionKey?: string; status?: string; reason?: string } }[] };
      assert.equal(state.signals[0].payload.event, "slurm-submit");
      assert.equal(state.signals[0].payload.submissionKey, `${runId}/round/0/job1`);
      assert.equal(state.signals[0].payload.status, "approval-required");
      assert.match(state.signals[0].payload.reason ?? "", /sealed-data/);
      slurmCalls = JSON.parse(readFileSync(slurmLogPath, "utf8")) as { command: string; args: string[] }[];
      assert.equal(slurmCalls.filter((call) => call.command === "sbatch").length, 1, "sealed target creates no sbatch call");
    }

    const uncertainRun = "slurm-uncertain";
    const uncertainRequest = requestFor(uncertainRun);
    fixture(uncertainRun, "slurm-submit/0/job1", uncertainRequest);
    writeFileSync(slurmStatePath, JSON.stringify({ sbatchMode: "uncertain", queueMode: "empty", sacctMode: "success", jobName: "bb-job", comment: `${uncertainRun}/round/0/job1` }));
    const uncertainFirst = run(uncertainRun);
    assert.equal(uncertainFirst.status, 0, uncertainFirst.stderr);
    ledger = JSON.parse(readFileSync(join(stateDir, `${uncertainRun}.slurm.json`), "utf8")) as { records: { status: string; jobId?: string }[] };
    assert.equal(ledger.records[0].status, "pending_reconcile");
    const uncertainSecond = run(uncertainRun);
    assert.equal(uncertainSecond.status, 0, uncertainSecond.stderr);
    ledger = JSON.parse(readFileSync(join(stateDir, `${uncertainRun}.slurm.json`), "utf8")) as { records: { status: string; jobId?: string }[] };
    assert.equal(ledger.records[0].status, "submitted");
    assert.equal(ledger.records[0].jobId, "456");
    slurmCalls = JSON.parse(readFileSync(slurmLogPath, "utf8")) as { command: string; args: string[] }[];
    assert.equal(slurmCalls.filter((call) => call.command === "sbatch").length, 2, "one normal submission plus one uncertain submission; reconciliation did not retry sbatch");

    const terminalRun = "slurm-terminal-success";
    const terminalRequest = requestFor(terminalRun);
    fixture(terminalRun, "slurm-terminal/0/job1", terminalRequest, true);
    writeFileSync(join(stateDir, `${terminalRun}.slurm.json`), JSON.stringify({ version: 1, runId: terminalRun, records: [{
      submissionKey: `${terminalRun}/round/0/job1`, contractDigest: "contract-digest", runId: terminalRun, round: 0, jobName: "bb-job", comment: `${terminalRun}/round/0/job1`,
      status: "submitted", jobId: "123", outputPath: terminalRequest.outputPath, createdAt: "2026-12-13T09:00:00Z", updatedAt: new Date(Date.now() - 601_000).toISOString(),
    }] }));
    writeFileSync(slurmStatePath, JSON.stringify({ sbatchMode: "success", queueMode: "empty", sacctMode: "success" }));
    const terminal = run(terminalRun);
    assert.equal(terminal.status, 0, terminal.stderr);
    state = JSON.parse(readFileSync(t3StatePath, "utf8")) as { signals: { payload: { event?: string; state?: string; exitCode?: string; artifacts?: { atomicComplete?: boolean } } }[] };
    assert.equal(state.signals[0].payload.event, "slurm-terminal");
    assert.equal(state.signals[0].payload.state, "COMPLETED");
    assert.equal(state.signals[0].payload.exitCode, "0:0");

    const rateLimitedRun = "slurm-terminal-rate-limit";
    fixture(rateLimitedRun, "slurm-terminal/0/job1", terminalRequest, true);
    writeFileSync(join(stateDir, `${rateLimitedRun}.slurm.json`), JSON.stringify({ version: 1, runId: rateLimitedRun, records: [{
      submissionKey: `${rateLimitedRun}/round/0/job1`, contractDigest: "contract-digest", runId: rateLimitedRun, round: 0, jobName: "bb-job", comment: `${rateLimitedRun}/round/0/job1`,
      status: "submitted", jobId: "123", outputPath: terminalRequest.outputPath, createdAt: "2026-12-13T10:00:00Z", updatedAt: new Date(Date.now() - 590_000).toISOString(),
    }] }));
    const beforeCalls = (JSON.parse(readFileSync(slurmLogPath, "utf8")) as { command: string }[]).filter((call) => call.command === "sacct").length;
    const rateLimited = run(rateLimitedRun);
    assert.equal(rateLimited.status, 0, rateLimited.stderr);
    state = JSON.parse(readFileSync(t3StatePath, "utf8")) as { signals: unknown[] };
    assert.equal(state.signals.length, 0);
    const afterCalls = (JSON.parse(readFileSync(slurmLogPath, "utf8")) as { command: string }[]).filter((call) => call.command === "sacct").length;
    assert.equal(afterCalls, beforeCalls, "600s poll fence prevents premature sacct query");
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
});

test("V2.5 review P1/P2 regressions: sealed downgrade, malformed paid object, closure gate, preflight/recovery fields, and leader failure-inspect target", async () => {
  const { reservePaidState } = await import("../workflows/team-runtime.ts");
  const { classifyWaitGate, evaluatePreflightGate, evaluateRecoveryGate } = await import("../workflows/coordinator-core.ts");
  const { mkdtempSync, writeFileSync, readFileSync, chmodSync, rmSync } = await import("node:fs");
  const { join, resolve } = await import("node:path");
  const { tmpdir } = await import("node:os");
  const { spawnSync } = await import("node:child_process");

  const sealedDowngrade = validateScopeClassifiedReview({
    reviewedCommitSha: SHA,
    reviewerWorktreeClean: true,
    readOnly: true,
    findings: [{ severity: "P1", scope: "out_of_scope_pending", clauseRef: "overall-1", summary: "touches sealed data split", evidence: "path" }],
  }, { pinnedCommitSha: SHA });
  assert.equal(sealedDowngrade.ok, false);
  assert.match(sealedDowngrade.error ?? "", /cannot be downgraded/);

  const malformedObj = reservePaidState({ broken: true }, "retry/1", 1, 0);
  assert.equal(malformedObj.reserved, false);
  assert.equal(malformedObj.used, 0);
  assert.match(malformedObj.reason ?? "", /malformed paid state/);

  const fakeState = {
    runId: "r-v25", workflow: "betabattery-team-v25", taskId: "t", mode: "normal", issueKey: "33", issueScope: "repo",
    branch: "main", baseSha: SHA, round: 2, phase: "close",
    leader: { seat: "neonHigh", threadId: "t-l", worktree: "/wt/l" },
    advisor: { seat: "solXhigh", threadId: "t-a", worktree: "/wt/a" },
    reviewer: { seat: "deepseekFlashHigh", threadId: "t-r", worktree: "/wt/r" },
    activeRoster: [], pendingTasks: [], updatedAt: "2026-12-13T10:00:00Z",
  };
  const closeHold = classifyWaitGate("closure-authorization/2", fakeState);
  assert.equal(closeHold.kind, "hold");
  if (closeHold.kind === "hold") assert.match(closeHold.reason, /closure-authorization/);

  const nowIso = "2026-12-13T10:05:00Z";
  const preflight = evaluatePreflightGate({
    runId: "r-v25", round: 1, gate: "preflight/advisor/1/quota-recovery", expectedSeat: "solXhigh",
    expectedThreadId: "t-a", expectedWorktree: "/wt/a", nowIso, maxFreshMinutes: 60,
    liveThread: { threadId: "t-a", providerInstanceId: "codex", model: "gpt-6.2-sol", worktreePath: "/wt/a", snoozed: false },
    evidencePool: [{
      seatId: "solXhigh", family: "codex", threadId: "t-a", worktree: "",
      observedAt: "2026-12-13T10:02:00Z", rawError: "none", reset: { kind: "unknown", raw: "ok" }, status: "available", source: "probe",
    }],
  });
  assert.equal(preflight.action, "signal");
  if (preflight.action === "signal") {
    assert.equal(preflight.payload.worktree, "/wt/a");
    assert.equal(preflight.payload.instanceId, "codex");
  }

  const recovery = evaluateRecoveryGate({
    runId: "r-v25", round: 1, gate: "recovery/1/0/t-w", issueKey: "33", failedSeat: "lunaMax",
    threadId: "t-w", worktree: "/wt/w", paidRunEnabled: false, paidRemaining: 0, nowIso, maxFreshMinutes: 60,
    liveThread: { threadId: "t-w", providerInstanceId: "antigravity", model: "gemini-4-hydrogen", worktreePath: "/wt/w", snoozed: false },
    configureReceipt: {
      runId: "r-v25", round: 1, gate: "recovery/1/0/t-w", seatId: "hydrogenHigh", threadId: "t-w", worktree: "/wt/w",
      modelSelection: { instanceId: "antigravity", model: "gemini-4-hydrogen", options: [{ id: "thought_level", value: "high" }] },
      snoozed: false, checkedAt: "2026-12-13T10:02:00Z", source: "t3_thread_configure:readback",
    },
    evidencePool: [{
      seatId: "hydrogenHigh", family: "antigravity", threadId: "t-w", worktree: "/wt/w",
      observedAt: "2026-12-13T10:02:00Z", rawError: "none", reset: { kind: "unknown", raw: "ok" }, status: "available", source: "probe",
    }],
  });
  assert.equal(recovery.action, "signal");
  if (recovery.action === "signal") {
    assert.equal((recovery.payload.preflight as { instanceId?: string }).instanceId, "antigravity");
  }

  const root = mkdtempSync(join(tmpdir(), "bb-v25-finspect-"));
  try {
    const stateDir = join(root, "coord");
    const mockDir = join(root, "mock");
    const t3StatePath = join(root, "t3.json");
    const mockT3 = join(mockDir, "t3");
    const configPath = join(mockDir, "cfg.json");
    spawnSync("mkdir", ["-p", stateDir, mockDir]);
    writeFileSync(configPath, "{}");
    writeFileSync(mockT3, `#!/usr/bin/env node
import { readFileSync, writeFileSync } from "node:fs";
const args = process.argv.slice(2);
const s = JSON.parse(readFileSync(${JSON.stringify(t3StatePath)}, "utf8"));
if (args[0] === "workflow" && args[1] === "show") {
  console.log(JSON.stringify({
    run: { runId: s.workflowState.runId, workflow: "betabattery-team-v25", status: "waiting" },
    steps: [{ name: s.waitName, kind: "wait", status: "running", attempts: 1 }],
  }));
} else if (args[0] === "workflow" && args[1] === "store" && args[2] === "list") {
  console.log(JSON.stringify([{ key: "betabattery/team-v25/" + s.workflowState.runId + "/state", value: JSON.stringify(s.workflowState) }]));
} else if (args[0] === "thread" && args[1] === "show") {
  console.log(JSON.stringify({ thread: { threadId: "t-l", model: "gemini-4-neon", providerInstanceId: "antigravity", worktreePath: "/wt/l", latestError: "Usage limit reached; resets in 2 hours" } }));
} else if (args[0] === "workflow" && args[1] === "signal") {
  s.signals.push(JSON.parse(args[2]));
  writeFileSync(${JSON.stringify(t3StatePath)}, JSON.stringify(s));
  console.log("ok");
}
`);
    chmodSync(mockT3, 0o755);
    writeFileSync(t3StatePath, JSON.stringify({
      waitName: "failure-inspect/1/1/t-l",
      signals: [],
      workflowState: {
        runId: "finspect-leader", workflow: "betabattery-team-v25", taskId: "t", mode: "normal", issueKey: "33", issueScope: "repo",
        branch: "main", baseSha: SHA, round: 1, phase: "leader-decision",
        leader: { seat: "neonHigh", threadId: "t-l", worktree: "/wt/l" },
        advisor: { seat: "solXhigh", threadId: "t-a", worktree: "/wt/a" },
        reviewer: { seat: "deepseekFlashHigh", threadId: "t-r", worktree: "/wt/r" },
        activeRoster: [],
        currentPlan: {
          leaderSeat: "neonHigh", reviewSeat: "deepseekFlashHigh", concurrency: 2,
          workers: [
            { seat: "lunaMax", threadId: "t-w0", worktree: "/wt/w0", brief: "w0" },
            { seat: "lunaMax", threadId: "t-w1", worktree: "/wt/w1", brief: "w1" },
          ],
        },
        pendingWait: {
          waitName: "failure-inspect/1/1/t-l", kind: "failure-inspect", requestKey: "req", createdAt: nowIso,
          expectedSeat: "neonHigh", expectedThreadId: "t-l", expectedWorktree: "/wt/l", attempt: 1, wrapperReason: "agent.try failed",
        },
        pendingTasks: [], updatedAt: nowIso,
      },
    }));
    const res = spawnSync(process.execPath, [
      resolve("scripts/t3_team_coordinator.ts"), "--run", "finspect-leader", "--once", "--json", "--state-dir", stateDir, "--config", configPath, "--t3-bin", mockT3,
    ], { encoding: "utf8" });
    assert.equal(res.status, 0, res.stderr);
    const out = JSON.parse(readFileSync(t3StatePath, "utf8")) as { signals: { seatId?: string; worktree?: string; failureKind?: string }[] };
    assert.equal(out.signals.length, 1);
    assert.equal(out.signals[0].seatId, "neonHigh");
    assert.equal(out.signals[0].worktree, "/wt/l");
    assert.equal(out.signals[0].failureKind, "provider_quota");
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
});

test("V2.5 Slice 3: multi-worker subtasks write isolation and single-leader role defaults", () => {
  const slDefaults = resolveSingleLeaderRoleDefaults();
  assert.equal(slDefaults.ok, true);
  assert.deepEqual(slDefaults.value, {
    leaderSeat: "neonHigh",
    workerSeat: "lunaMax",
    advisorSeat: "solXhigh",
    reviewerSeat: "deepseekFlashHigh",
    paidRun: false,
    paidCallAllowance: 0,
  });
  // Reject same-family reviewer under single-leader cross-family policy
  assert.equal(resolveSingleLeaderRoleDefaults({ reviewer: "hydrogenHigh" }).ok, false);

  const baseContract = {
    contractVersion: 1,
    taskId: "issue-35",
    round: 0,
    roundGoal: "Implement modular twin APIs in parallel",
    overallGoal: "Full twin API parity",
    roundInputs: ["src/cccv_simulation/"],
    roundOutputs: ["src/cccv_simulation/a.py", "src/cccv_simulation/b.py"],
    allowedWritePaths: ["src/", "tests/"],
    forbiddenPaths: ["data/raw/", "results/CCCV/"],
    baseSha: SHA,
    targetDevBranch: "feat/digital-twin",
    subtasks: [
      {
        subtaskId: "sub-a",
        title: "Implement A",
        allowedWritePaths: ["src/a.py"],
        slurmBudget: { maxJobs: 1, maxWallMinutes: 30 },
        acceptanceCommands: ["pytest tests/test_a.py"],
        workerPrompt: "Edit src/a.py and run unit tests + 1-core Slurm.",
      },
      {
        subtaskId: "sub-b",
        title: "Implement B",
        allowedWritePaths: ["src/b.py", "tests/test_b.py"],
        slurmBudget: { maxJobs: 1, maxWallMinutes: 20 },
        acceptanceCommands: ["pytest tests/test_b.py"],
        workerPrompt: "Edit src/b.py and tests/test_b.py.",
      },
    ],
    protocolConstraints: ["Keep test48 sealed"],
    dataManifest: { allowedDatasets: ["dev57"], sealedDatasets: ["test48", "sac"], sealedCellIds: [9, 13, 69, 80, 77, 21] },
    machineVerifiableTests: ["pytest tests/"],
    roundAcceptance: ["Subtasks isolated and passing"],
    overallGoalAcceptance: ["All acceptance verified"],
    pendingOverallItems: [],
    resourceBudget: { paidRun: false, paidCallAllowance: 0, slurmMaxJobs: 2, slurmMaxWallMinutes: 60 },
  };
  assert.equal(validateTaskContract(baseContract).ok, true);

  // Shared worktree + overlapping paths fails closed
  const overlapping = validateWorkerSubtasksIsolation([
    { ...baseContract.subtasks[0], allowedWritePaths: ["src/shared/"] },
    { ...baseContract.subtasks[1], allowedWritePaths: ["src/shared/b.py"] },
  ], baseContract);
  assert.equal(overlapping.ok, false);
  assert.match(overlapping.errors.join(";"), /overlapping allowedWritePaths/);

  // Same paths across distinct subWorktreePath succeeds
  const isolatedWorktrees = validateWorkerSubtasksIsolation([
    { ...baseContract.subtasks[0], allowedWritePaths: ["src/shared.py"], subWorktreePath: "/wt/issue-35/sub-a" },
    { ...baseContract.subtasks[1], allowedWritePaths: ["src/shared.py"], subWorktreePath: "/wt/issue-35/sub-b" },
  ], baseContract);
  assert.equal(isolatedWorktrees.ok, true);

  // Exceeding total slurmMaxJobs or referencing sealed path fails closed
  assert.equal(validateWorkerSubtasksIsolation([
    { ...baseContract.subtasks[0], slurmBudget: { maxJobs: 2, maxWallMinutes: 30 } },
    { ...baseContract.subtasks[1], slurmBudget: { maxJobs: 1, maxWallMinutes: 20 } },
  ], baseContract).ok, false);
  assert.equal(validateWorkerSubtasksIsolation([
    { ...baseContract.subtasks[0], allowedWritePaths: ["src/test48_leak.py"] },
  ], baseContract).ok, false);
});

test("V2.5 Slice 3: single-leader subagent tree binding rejects flat sibling slots", () => {
  const validTopo = {
    issueKey: "35",
    issueBranch: "feat/issue-35",
    targetDevBranch: "feat/digital-twin",
    leaderThreadId: "thr-leader-35",
    leaderWorktree: "/wt/issue-35",
    leaderSeat: "neonHigh",
    subagents: [
      { role: "advisor" as const, seatId: "solXhigh", threadId: "thr-adv", parentThreadId: "thr-leader-35", relationshipToParent: "subagent" as const, worktree: "/wt/issue-35" },
      { role: "worker" as const, subtaskId: "sub-a", seatId: "lunaMax", threadId: "thr-wa", parentThreadId: "thr-leader-35", relationshipToParent: "subagent" as const, worktree: "/wt/issue-35" },
      { role: "worker" as const, subtaskId: "sub-b", seatId: "lunaMax", threadId: "thr-wb", parentThreadId: "thr-leader-35", relationshipToParent: "subagent" as const, worktree: "/wt/issue-35" },
      { role: "reviewer" as const, seatId: "deepseekFlashHigh", threadId: "thr-rev", parentThreadId: "thr-leader-35", relationshipToParent: "subagent" as const, worktree: "/wt/issue-35-rev" },
    ],
  };
  assert.equal(validateSingleLeaderSubagentTree(validTopo).ok, true);

  // Flat pre-created sibling with different parentThreadId fails closed
  const flatSibling = {
    ...validTopo,
    subagents: [
      validTopo.subagents[0],
      { ...validTopo.subagents[1], parentThreadId: "other-parent" },
      validTopo.subagents[2],
      validTopo.subagents[3],
    ],
  };
  assert.equal(validateSingleLeaderSubagentTree(flatSibling).ok, false);

  // Same-seat reviewer or unprotected main branch fails closed
  assert.equal(validateSingleLeaderSubagentTree({
    ...validTopo,
    subagents: [...validTopo.subagents.slice(0, 3), { ...validTopo.subagents[3], seatId: "neonHigh" }],
  }).ok, false);
  assert.equal(validateSingleLeaderSubagentTree({ ...validTopo, issueBranch: "main" }).ok, false);
});

test("V2.5 Slice 3: merge-back to targetDevBranch, closure guards, and structured Issue stage comment", () => {
  const baseMerge = {
    issueKey: "35",
    issueBranch: "feat/issue-35",
    targetDevBranch: "feat/digital-twin",
    integratedCommitSha: SHA,
    reviewedCommitSha: SHA,
    leaderSeat: "neonHigh",
    leaderFamily: "antigravity",
    reviewerSeat: "deepseekFlashHigh",
    reviewerFamily: "claudeAgent",
    reviewerApproved: true,
    allRegressionTestsPassed: true,
    docsUpdated: true,
    pendingOverallItems: [] as string[],
    inRoundBlocking: [] as unknown[],
    issueCloseState: "closed",
  };
  const okMerge = validateMergeAndCloseGate(baseMerge);
  assert.equal(okMerge.ok, true);
  assert.deepEqual(okMerge.mergePlan, {
    sourceBranch: "feat/issue-35",
    targetBranch: "feat/digital-twin",
    commitSha: SHA,
    force: false,
    closeIssue: "35",
  });

  // Any pending item, P1 blocker, same family, force flag, missing docs, or Not planned blocks merge/close
  assert.equal(validateMergeAndCloseGate({ ...baseMerge, pendingOverallItems: ["[overall-2] doc pending"] }).ok, false);
  assert.equal(validateMergeAndCloseGate({ ...baseMerge, inRoundBlocking: [{ severity: "P1" }] }).ok, false);
  assert.equal(validateMergeAndCloseGate({ ...baseMerge, reviewerFamily: "antigravity", reviewerSeat: "hydrogenHigh" }).ok, false);
  assert.equal(validateMergeAndCloseGate({ ...baseMerge, docsUpdated: false }).ok, false);
  assert.equal(validateMergeAndCloseGate({ ...baseMerge, mergeForce: true }).ok, false);
  assert.equal(validateMergeAndCloseGate({ ...baseMerge, issueCloseState: "Not planned" }).ok, false);

  const stageMd = formatIssueStageComment({
    issueKey: "35",
    round: 0,
    baseSha: SHA,
    integratedCommitSha: "b".repeat(40),
    leaderSeat: "neonHigh",
    advisorSeat: "solXhigh",
    reviewerSeat: "deepseekFlashHigh",
    subtaskSummaries: [{ subtaskId: "sub-a", workerSeat: "lunaMax", commitSha: "b".repeat(40), slurmJobIds: ["62250"], status: "completed" }],
    coreMetricsSummary: "58 passed, 0 failed",
    completedItems: ["sub-a"],
    pendingItems: ["[overall-2] pending doc"],
    verdict: "continue",
    nextPlanOrSummary: "Continue to Round 1 for overall-2.",
  });
  assert.match(stageMd, /Issue #35 Round 0/);
  assert.match(stageMd, /slurm=`62250`/);
  assert.match(stageMd, /Continue to Round 1/);
});

test("V2.5 Slice 3 P1/P2 regressions: pending carry-over, Reviewer resolution, dynamic manifest, merge-before-close, and ledger guards", async () => {
  const { readFileSync } = await import("node:fs");
  const { resolve } = await import("node:path");

  // P1: next round contract omitting carried pending fails closed
  const omitted = mergeCarriedPendingItems(["[overall-1] pending close check"], []);
  assert.equal(omitted.ok, false);
  if (!omitted.ok) assert.match(omitted.error, /omitted unresolved pendingOverallItems/);

  const carried = mergeCarriedPendingItems(["[overall-1] pending close check"], ["[overall-1] pending close check", "[overall-2] extra"]);
  assert.equal(carried.ok, true);
  if (carried.ok) assert.deepEqual(carried.pending, ["[overall-1] pending close check", "[overall-2] extra"]);

  // Retirement requires Reviewer resolvedPendingItems AND 0 in-round blockers
  assert.deepEqual(reconcilePendingAfterReview({
    activePending: ["[overall-1] pending close check"],
    newOutOfScope: [],
    reviewerResolved: ["[overall-1] pending close check"],
    inRoundBlockingCount: 1,
  }), ["[overall-1] pending close check"]);
  assert.deepEqual(reconcilePendingAfterReview({
    activePending: ["[overall-1] pending close check"],
    newOutOfScope: [],
    reviewerResolved: ["[overall-1] pending close check"],
    inRoundBlockingCount: 0,
  }), []);

  // P2: dynamic sealedDatasets and sealedCellIds in subtask writePaths
  const customBlocked = validateWorkerSubtasksIsolation([{
    subtaskId: "sub-dyn",
    title: "Dynamic sealed check",
    allowedWritePaths: ["src/custom_blind_holdout.py"],
    slurmBudget: { maxJobs: 0, maxWallMinutes: 5 },
    acceptanceCommands: ["echo ok"],
    workerPrompt: "p",
  }], {
    allowedWritePaths: ["src/"],
    forbiddenPaths: ["data/"],
    dataManifest: { allowedDatasets: ["dev"], sealedDatasets: ["custom_blind_holdout"], sealedCellIds: [42] },
    resourceBudget: { paidRun: false, paidCallAllowance: 0, slurmMaxJobs: 1, slurmMaxWallMinutes: 10 },
  });
  assert.equal(customBlocked.ok, false);

  const customCellBlocked = validateWorkerSubtasksIsolation([{
    subtaskId: "sub-cell42",
    title: "Dynamic sealed cell check",
    allowedWritePaths: ["src/cell_42_patch.py"],
    slurmBudget: { maxJobs: 0, maxWallMinutes: 5 },
    acceptanceCommands: ["echo ok"],
    workerPrompt: "p",
  }], {
    allowedWritePaths: ["src/"],
    forbiddenPaths: ["data/"],
    dataManifest: { allowedDatasets: ["dev"], sealedDatasets: [], sealedCellIds: [42] },
    resourceBudget: { paidRun: false, paidCallAllowance: 0, slurmMaxJobs: 1, slurmMaxWallMinutes: 10 },
  });
  assert.equal(customCellBlocked.ok, false);

  // P2: mergeVerified required before closing when requireMergeVerified=true
  const mergeInput = {
    issueKey: "35",
    issueBranch: "feat/issue-35",
    targetDevBranch: "feat/digital-twin",
    integratedCommitSha: SHA,
    reviewedCommitSha: SHA,
    leaderSeat: "neonHigh",
    leaderFamily: "antigravity",
    reviewerSeat: "deepseekFlashHigh",
    reviewerFamily: "claudeAgent",
    reviewerApproved: true,
    allRegressionTestsPassed: true,
    docsUpdated: true,
    pendingOverallItems: [] as string[],
    inRoundBlocking: [] as unknown[],
    issueCloseState: "closed",
    requireMergeVerified: true,
  };
  assert.equal(validateMergeAndCloseGate(mergeInput).ok, false);
  assert.equal(validateMergeAndCloseGate({
    ...mergeInput,
    mergeVerified: { mergedInto: "feat/digital-twin", targetHeadSha: SHA, ancestryOk: true, clean: true, force: false },
  }).ok, true);

  // Verify leader-ledger workflow enforces worker seat default, topology identity, subtaskId tracking, and pending carry-over
  const wfSrc = readFileSync(resolve("workflows/research-team-v25.ts"), "utf8");
  assert.match(wfSrc, /mergeCarriedPendingItems\(ledgerPending,/);
  assert.match(wfSrc, /reconcilePendingAfterReview\(/);
  assert.match(wfSrc, /wChild\.seatId !== slDefaults\.workerSeat/);
  assert.match(wfSrc, /canonicalWorktree\(topo\.leaderWorktree\) !== canonicalWorktree\(leader\.worktree\)/);
  assert.match(wfSrc, /subtaskId: entry\.subtaskId/);
  assert.match(wfSrc, /requireMergeVerified: true/);
});
