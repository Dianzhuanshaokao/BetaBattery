// Pure closed-loop validation shared by the durable workflow and its tests.
// No imports, no I/O; inlined by deploy.mjs.

export interface WorkerEvidence {
  seat: string;
  threadId: string;
  worktree: string;
  commitSha: string;
  tests: { command: string; exitCode: number }[];
  changedFiles: string[];
  note?: string;
}

export interface ReviewEvidence {
  reviewerSeat: string;
  reviewerThreadId: string;
  pinnedCommitSha: string;
  readOnly: boolean;
  verdict: "approve" | "changes" | "block";
  findings: { severity: "P0" | "P1" | "P2" | "P3"; summary: string; evidence: string }[];
}

export interface IssueStateEvent {
  source: string;
  key: string;
  state: string;
  observedAt: string;
  url?: string;
}

export interface RepoStateEvent {
  branch: string;
  headSha: string;
  clean: boolean;
  ancestryOk: boolean;
  uncommitted: number;
}

function isFullSha(value: unknown): value is string {
  return typeof value === "string" && /^[0-9a-f]{40}$/.test(value);
}

export function validateWorkerEvidence(
  event: unknown,
  expected: readonly { seat: string; threadId: string; worktree: string }[],
): { ok: boolean; error?: string } {
  if (!event || typeof event !== "object") return { ok: false, error: "worker evidence is missing" };
  const entries = (event as { workers?: WorkerEvidence[] }).workers;
  if (!Array.isArray(entries) || entries.length !== expected.length) {
    return { ok: false, error: "worker evidence count does not match the round plan" };
  }
  const seen = new Set<string>();
  for (const entry of entries) {
    if (!entry || typeof entry.threadId !== "string" || seen.has(entry.threadId)) {
      return { ok: false, error: "worker evidence has a missing or duplicate thread" };
    }
    seen.add(entry.threadId);
    const match = expected.find((worker) => worker.threadId === entry.threadId);
    if (match === undefined) return { ok: false, error: `unexpected worker thread ${entry.threadId}` };
    if (entry.seat !== match.seat) return { ok: false, error: `worker seat changed for ${entry.threadId}` };
    if (entry.worktree !== match.worktree) return { ok: false, error: `worker worktree changed for ${entry.threadId}` };
    if (!isFullSha(entry.commitSha)) return { ok: false, error: `worker commit is not a full SHA for ${entry.threadId}` };
    if (!Array.isArray(entry.tests) || entry.tests.length === 0) {
      return { ok: false, error: `worker tests are missing for ${entry.threadId}` };
    }
    for (const test of entry.tests) {
      if (!test || typeof test.command !== "string" || !Number.isInteger(test.exitCode)) {
        return { ok: false, error: `worker test evidence is malformed for ${entry.threadId}` };
      }
    }
    if (!Array.isArray(entry.changedFiles)) return { ok: false, error: `changedFiles is missing for ${entry.threadId}` };
  }
  return { ok: true };
}

export function validateReviewEvidence(
  event: unknown,
  expected: { pinnedCommitSha: string; reviewerSeat: string; leaderSeat: string; leaderThreadId: string; workerThreadIds: readonly string[] },
): { ok: boolean; error?: string } {
  if (!event || typeof event !== "object") return { ok: false, error: "review evidence is missing" };
  const review = event as ReviewEvidence;
  if (review.readOnly !== true) return { ok: false, error: "reviewer was not read-only" };
  if (!isFullSha(review.pinnedCommitSha) || review.pinnedCommitSha !== expected.pinnedCommitSha) {
    return { ok: false, error: "review is not pinned to the integrated commit" };
  }
  if (review.reviewerSeat !== expected.reviewerSeat) return { ok: false, error: "reviewer seat changed" };
  if (typeof review.reviewerThreadId !== "string" || review.reviewerThreadId.trim() === "") {
    return { ok: false, error: "reviewer thread is missing" };
  }
  if (review.reviewerThreadId === expected.leaderThreadId || expected.workerThreadIds.includes(review.reviewerThreadId)) {
    return { ok: false, error: "reviewer must use a separate thread" };
  }
  if (!["approve", "changes", "block"].includes(review.verdict)) return { ok: false, error: "review verdict is invalid" };
  if (!Array.isArray(review.findings)) return { ok: false, error: "review findings are missing" };
  for (const finding of review.findings) {
    if (!finding || !["P0", "P1", "P2", "P3"].includes(finding.severity)) {
      return { ok: false, error: "review finding severity is invalid" };
    }
    if (typeof finding.summary !== "string" || typeof finding.evidence !== "string") {
      return { ok: false, error: "review finding lacks summary or evidence" };
    }
  }
  return { ok: true };
}

export function validateIssueState(event: unknown, expectedKey: string): { ok: boolean; closed?: boolean; error?: string } {
  if (!event || typeof event !== "object") return { ok: false, error: "issue state event is missing" };
  const value = event as IssueStateEvent;
  if (value.source !== "connector:read_issue") return { ok: false, error: "issue state must come from a real connector read" };
  if (value.key !== expectedKey) return { ok: false, error: "issue key mismatch" };
  if (!["open", "closed"].includes(value.state)) return { ok: false, error: "issue state is neither open nor closed" };
  if (typeof value.observedAt !== "string" || Number.isNaN(Date.parse(value.observedAt))) {
    return { ok: false, error: "issue observation timestamp is invalid" };
  }
  return { ok: true, closed: value.state === "closed" };
}

export function validateRepoState(
  event: unknown,
  expected: { branch: string; commitSha: string },
): { ok: boolean; error?: string } {
  if (!event || typeof event !== "object") return { ok: false, error: "repo state event is missing" };
  const value = event as RepoStateEvent;
  if (value.branch !== expected.branch) return { ok: false, error: "branch mismatch" };
  if (!isFullSha(value.headSha) || value.headSha !== expected.commitSha) return { ok: false, error: "head SHA mismatch" };
  if (value.clean !== true) return { ok: false, error: "working tree is not clean" };
  if (value.ancestryOk !== true) return { ok: false, error: "commit ancestry was not verified" };
  if (value.uncommitted !== 0) return { ok: false, error: "uncommitted changes remain" };
  return { ok: true };
}

export function nextRound(input: {
  round: number;
  maxRounds: number;
  issueClosed: boolean;
  leaderDecision: "continue" | "close";
  reviewsComplete: boolean;
}): { action: "close" | "continue" | "exhausted"; error?: string } {
  if (input.leaderDecision === "close") {
    if (!input.issueClosed) return { action: "continue", error: "leader asked to close but the issue is still open" };
    if (!input.reviewsComplete) return { action: "continue", error: "leader asked to close before reviews completed" };
    return { action: "close" };
  }
  if (input.round + 1 >= input.maxRounds) return { action: "exhausted", error: "round budget exhausted without closure" };
  return { action: "continue" };
}

export function evidenceDedupeKey(taskId: string, round: number, kind: string): string {
  return `${taskId}/${round}/${kind}`;
}

export function finalPushRequest(input: { branch: string; commitSha: string; taskId: string }): {
  action: "push";
  branch: string;
  commitSha: string;
  force: false;
  key: string;
} {
  return {
    action: "push",
    branch: input.branch,
    commitSha: input.commitSha,
    force: false,
    key: `${input.taskId}/final-push/${input.commitSha}`,
  };
}

const UNTRUSTED_SOURCES = new Set(["model", "model-claim", "self-report", "llm", "hardcoded", "fake"]);

export function isTrustedSource(source: unknown): source is string {
  if (typeof source !== "string") return false;
  const trimmed = source.trim();
  if (trimmed === "") return false;
  return !UNTRUSTED_SOURCES.has(trimmed.toLowerCase());
}

export interface BoundVerifyEvent {
  runId: string;
  round: number;
  gate: string;
  threadId: string;
  worktree: string;
  modelSelection: { instanceId: string; model: string; options?: { id: string; value: string }[] };
  checkedAt: string;
  source: string;
}

export function validateBoundVerifyMetadata(
  event: unknown,
  expected: { runId: string; round: number; gate: string },
): { ok: boolean; error?: string } {
  if (!event || typeof event !== "object") return { ok: false, error: "verification event is missing" };
  const value = event as Partial<BoundVerifyEvent>;
  if (value.runId !== expected.runId) return { ok: false, error: `verification runId mismatch: ${String(value.runId)} != ${expected.runId}` };
  if (value.round !== expected.round) return { ok: false, error: `verification round mismatch: ${String(value.round)} != ${expected.round}` };
  if (value.gate !== expected.gate) return { ok: false, error: `verification gate mismatch: ${String(value.gate)} != ${expected.gate}` };
  if (!isTrustedSource(value.source)) return { ok: false, error: "verification source is untrusted" };
  return { ok: true };
}

export function validateBoundVerifyMetadataV25(
  event: unknown,
  expected: { runId: string; round: number; gate: string; seatId: string },
): { ok: boolean; error?: string } {
  if (!event || typeof event !== "object" || Array.isArray(event)) return { ok: false, error: "verification event is missing" };
  const value = event as Partial<BoundVerifyEvent> & { seatId?: unknown };
  if (typeof value.runId !== "string" || value.runId.trim() === "") return { ok: false, error: "verification runId is missing" };
  if (!Number.isInteger(value.round) || (value.round as number) < 0) return { ok: false, error: "verification round must be a non-negative integer" };
  if (typeof value.gate !== "string" || value.gate.trim() === "") return { ok: false, error: "verification gate is missing" };
  if (typeof value.seatId !== "string" || value.seatId.trim() === "") return { ok: false, error: "verification seatId is missing" };
  if (typeof expected.runId !== "string" || expected.runId.trim() === "" || !Number.isInteger(expected.round) || expected.round < 0 || typeof expected.gate !== "string" || expected.gate.trim() === "" || typeof expected.seatId !== "string" || expected.seatId.trim() === "") {
    return { ok: false, error: "expected V2.5 verification binding is incomplete" };
  }
  const base = validateBoundVerifyMetadata(value, expected);
  if (!base.ok) return base;
  if (value.seatId !== expected.seatId) return { ok: false, error: `verification seatId mismatch: ${String(value.seatId)} != ${expected.seatId}` };
  return { ok: true };
}

export interface VerifiedWorkerTest {
  command: string;
  exitCode: number;
  observedAt: string;
}

export interface VerifiedWorkerEntry {
  seat: string;
  threadId: string;
  worktree: string;
  baseSha: string;
  commitSha: string;
  clean: boolean;
  ancestryOk: boolean;
  uncommitted: number;
  tests: VerifiedWorkerTest[];
  changedFiles: string[];
  source: string;
  observedAt: string;
  note?: string;
}

export interface VerifiedWorkerEvidenceEvent {
  runId: string;
  round: number;
  status: "ok" | "hold";
  holdReason?: string;
  workers: VerifiedWorkerEntry[];
  observedAt: string;
  source: string;
}

export function validateVerifiedWorkerEvidence(
  event: unknown,
  expected: {
    runId: string;
    round: number;
    baseSha: string;
    workers: readonly { seat: string; threadId: string; worktree: string }[];
  },
): { ok: boolean; hold?: boolean; holdReason?: string; error?: string } {
  if (!event || typeof event !== "object") return { ok: false, error: "worker evidence is missing" };
  const value = event as Partial<VerifiedWorkerEvidenceEvent>;
  if (value.runId !== expected.runId) return { ok: false, error: `worker evidence runId mismatch: ${String(value.runId)} != ${expected.runId}` };
  if (value.round !== expected.round) return { ok: false, error: `worker evidence round mismatch: ${String(value.round)} != ${expected.round}` };
  if (!isTrustedSource(value.source)) return { ok: false, error: "worker evidence source is untrusted" };
  if (typeof value.observedAt !== "string" || Number.isNaN(Date.parse(value.observedAt))) {
    return { ok: false, error: "worker evidence observedAt is invalid" };
  }
  if (value.status === "hold") {
    const reason = typeof value.holdReason === "string" && value.holdReason.trim() !== ""
      ? value.holdReason
      : "worker evidence failed verification";
    return { ok: false, hold: true, holdReason: reason, error: reason };
  }
  if (value.status !== "ok") return { ok: false, error: "worker evidence status must be ok or hold" };
  const entries = value.workers;
  if (!Array.isArray(entries) || entries.length !== expected.workers.length) {
    return { ok: false, error: "worker evidence count does not match the round plan" };
  }
  const seen = new Set<string>();
  for (const entry of entries) {
    if (!entry || typeof entry.threadId !== "string" || seen.has(entry.threadId)) {
      return { ok: false, error: "worker evidence has a missing or duplicate thread" };
    }
    seen.add(entry.threadId);
    const match = expected.workers.find((worker) => worker.threadId === entry.threadId);
    if (match === undefined) return { ok: false, error: `unexpected worker thread ${entry.threadId}` };
    if (entry.seat !== match.seat) return { ok: false, error: `worker seat changed for ${entry.threadId}` };
    if (entry.worktree !== match.worktree) return { ok: false, error: `worker worktree changed for ${entry.threadId}` };
    if (!isTrustedSource(entry.source)) return { ok: false, error: `worker evidence source untrusted for ${entry.threadId}` };
    if (typeof entry.observedAt !== "string" || Number.isNaN(Date.parse(entry.observedAt))) {
      return { ok: false, error: `worker evidence observedAt invalid for ${entry.threadId}` };
    }
    if (!isFullSha(entry.baseSha) || entry.baseSha !== expected.baseSha) {
      return { ok: false, error: `worker baseSha mismatch for ${entry.threadId}` };
    }
    if (!isFullSha(entry.commitSha)) return { ok: false, error: `worker commit is not a full SHA for ${entry.threadId}` };
    if (entry.clean !== true || entry.uncommitted !== 0) {
      return { ok: false, hold: true, holdReason: `worker worktree is not clean for ${entry.threadId}`, error: `worker worktree is not clean for ${entry.threadId}` };
    }
    if (entry.ancestryOk !== true) {
      return { ok: false, hold: true, holdReason: `worker commit is not descended from baseSha for ${entry.threadId}`, error: `worker commit is not descended from baseSha for ${entry.threadId}` };
    }
    if (!Array.isArray(entry.tests) || entry.tests.length === 0) {
      return { ok: false, hold: true, holdReason: `worker tests are missing for ${entry.threadId}`, error: `worker tests are missing for ${entry.threadId}` };
    }
    for (const test of entry.tests) {
      if (!test || typeof test.command !== "string" || test.command.trim() === "" || !Number.isInteger(test.exitCode)) {
        return { ok: false, error: `worker test evidence is malformed for ${entry.threadId}` };
      }
      if (typeof test.observedAt !== "string" || Number.isNaN(Date.parse(test.observedAt))) {
        return { ok: false, error: `worker test observedAt is invalid for ${entry.threadId}` };
      }
      if (test.exitCode !== 0) {
        return { ok: false, hold: true, holdReason: `worker test failed (${test.command} exit=${test.exitCode}) for ${entry.threadId}`, error: `worker test failed for ${entry.threadId}` };
      }
    }
    if (!Array.isArray(entry.changedFiles)) return { ok: false, error: `changedFiles is missing for ${entry.threadId}` };
  }
  return { ok: true };
}

export interface VerifiedIntegrationEvent {
  runId: string;
  round: number;
  status: "ok" | "hold";
  holdReason?: string;
  branch: string;
  baseSha: string;
  commitSha: string;
  worktree: string;
  workerCommits: { threadId: string; commitSha: string }[];
  tests: VerifiedWorkerTest[];
  clean: boolean;
  ancestryOk: boolean;
  uncommitted: number;
  observedAt: string;
  source: string;
}

export function validateIntegrationEvidence(
  event: unknown,
  expected: {
    runId: string;
    round: number;
    branch: string;
    baseSha: string;
    workerCommits: readonly { threadId: string; commitSha: string }[];
  },
): { ok: boolean; hold?: boolean; holdReason?: string; error?: string } {
  if (!event || typeof event !== "object") return { ok: false, error: "integration evidence is missing" };
  const value = event as Partial<VerifiedIntegrationEvent>;
  if (value.runId !== expected.runId) return { ok: false, error: `integration runId mismatch: ${String(value.runId)} != ${expected.runId}` };
  if (value.round !== expected.round) return { ok: false, error: `integration round mismatch: ${String(value.round)} != ${expected.round}` };
  if (!isTrustedSource(value.source)) return { ok: false, error: "integration source is untrusted" };
  if (typeof value.observedAt !== "string" || Number.isNaN(Date.parse(value.observedAt))) {
    return { ok: false, error: "integration observedAt is invalid" };
  }
  if (value.status === "hold") {
    const reason = typeof value.holdReason === "string" && value.holdReason.trim() !== ""
      ? value.holdReason
      : "integration failed";
    return { ok: false, hold: true, holdReason: reason, error: reason };
  }
  if (value.status !== "ok") return { ok: false, error: "integration status must be ok or hold" };
  if (value.branch !== expected.branch) return { ok: false, error: `integration branch mismatch: ${String(value.branch)} != ${expected.branch}` };
  if (!isFullSha(value.baseSha) || value.baseSha !== expected.baseSha) return { ok: false, error: "integration baseSha mismatch" };
  if (!isFullSha(value.commitSha)) return { ok: false, error: "integration commitSha must be a full SHA" };
  if (typeof value.worktree !== "string" || !value.worktree.startsWith("/")) return { ok: false, error: "integration worktree must be absolute" };
  if (value.clean !== true || value.uncommitted !== 0) {
    return { ok: false, hold: true, holdReason: "integration worktree is not clean", error: "integration worktree is not clean" };
  }
  if (value.ancestryOk !== true) {
    return { ok: false, hold: true, holdReason: "integration ancestry check failed", error: "integration ancestry check failed" };
  }
  if (!Array.isArray(value.workerCommits) || value.workerCommits.length !== expected.workerCommits.length) {
    return { ok: false, error: "integration workerCommits count mismatch" };
  }
  for (const exp of expected.workerCommits) {
    const found = value.workerCommits.find((item) => item && item.threadId === exp.threadId);
    if (found === undefined || found.commitSha !== exp.commitSha) {
      return { ok: false, error: `integration missing or mismatched commit for worker ${exp.threadId}` };
    }
  }
  if (!Array.isArray(value.tests) || value.tests.length === 0) {
    return { ok: false, hold: true, holdReason: "integration tests are missing", error: "integration tests are missing" };
  }
  for (const test of value.tests) {
    if (!test || typeof test.command !== "string" || test.command.trim() === "" || !Number.isInteger(test.exitCode)) {
      return { ok: false, error: "integration test evidence is malformed" };
    }
    if (typeof test.observedAt !== "string" || Number.isNaN(Date.parse(test.observedAt))) {
      return { ok: false, error: "integration test observedAt is invalid" };
    }
    if (test.exitCode !== 0) {
      return { ok: false, hold: true, holdReason: `integration test failed (${test.command} exit=${test.exitCode})`, error: "integration test failed" };
    }
  }
  return { ok: true };
}
