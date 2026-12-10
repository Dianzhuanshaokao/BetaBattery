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
