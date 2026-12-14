// Pure runtime helpers for V2.3 replay safety, atomic paid reservations and
// #34 resume provenance. No imports, no I/O.

export interface PaidState {
  used: number;
  calls: Record<string, true>;
}

export interface ResumeProvenance {
  priorWorkflow: string;
  integratedCommitSha: string;
  worker: { seat: string; threadId: string; worktree: string; commitSha: string };
  leaderThreadId: string;
  advisorThreadId: string;
  consumedPaidCalls: number;
  priorEvidence?: { advisorInitial: string; leaderPlan: string; workerResult: string };
  provenanceSource: string;
  provenanceCheckedAt: string;
}

export interface ResumeValidation {
  ok: boolean;
  error?: string;
  value?: ResumeProvenance;
}

const SHA = /^[0-9a-f]{40}$/;
const WORKER_SEATS = new Set(["lunaMax", "lunaApiMax", "hydrogenHigh", "deepseekFlashHigh"]);

const WORKFLOW_NAMESPACES: Record<string, string> = {
  "betabattery-team-v241": "betabattery/team-v241",
  "betabattery-team-v242": "betabattery/team-v242",
  "betabattery-team-v25": "betabattery/team-v25",
};

export function workflowNamespace(workflowName: string): string {
  if (typeof workflowName !== "string" || !Object.prototype.hasOwnProperty.call(WORKFLOW_NAMESPACES, workflowName)) {
    throw new Error(`unknown workflow name; refusing namespace fallback: ${String(workflowName)}`);
  }
  return WORKFLOW_NAMESPACES[workflowName];
}

export function parsePaidState(raw: unknown, initialUsed: number): PaidState {
  if (typeof raw !== "string" || raw.trim() === "") return { used: initialUsed, calls: {} };
  try {
    const parsed = JSON.parse(raw) as PaidState;
    if (!Number.isInteger(parsed.used) || parsed.used < 0 || !parsed.calls || typeof parsed.calls !== "object") {
      return { used: initialUsed, calls: {} };
    }
    return { used: parsed.used, calls: parsed.calls };
  } catch {
    return { used: initialUsed, calls: {} };
  }
}

export function paidStateMalformed(raw: unknown): boolean {
  if (raw === undefined) return false;
  if (typeof raw !== "string") return true;
  if (raw.trim() === "") return false;
  try {
    const parsed = JSON.parse(raw) as PaidState;
    return !(Number.isInteger(parsed.used) && parsed.used >= 0 && parsed.calls && typeof parsed.calls === "object");
  } catch {
    return true;
  }
}

export function reservePaidState(
  raw: unknown,
  label: string,
  allowance: number,
  initialUsed: number,
): { stateJson: string; reserved: boolean; used: number; reason?: string } {
  if (paidStateMalformed(raw)) {
    return { stateJson: typeof raw === "string" ? raw : JSON.stringify({ used: initialUsed, calls: {} }), reserved: false, used: initialUsed, reason: "malformed paid state; fail closed" };
  }
  const state = parsePaidState(raw, initialUsed);
  if (typeof label !== "string" || label.trim() === "") {
    return { stateJson: JSON.stringify(state), reserved: false, used: state.used, reason: "reservation label is missing" };
  }
  if (state.calls[label] === true) {
    return { stateJson: JSON.stringify(state), reserved: true, used: state.used };
  }
  if (!Number.isInteger(allowance) || allowance < 1) {
    return { stateJson: JSON.stringify(state), reserved: false, used: state.used, reason: "no bounded paid allowance" };
  }
  if (state.used >= allowance) {
    return { stateJson: JSON.stringify(state), reserved: false, used: state.used, reason: "paid call allowance exhausted" };
  }
  state.used += 1;
  state.calls[label] = true;
  return { stateJson: JSON.stringify(state), reserved: true, used: state.used };
}

export function freshnessDecision(
  observedAt: string,
  nowIso: string,
  maxMinutes: number,
): { fresh: boolean; ageMinutes?: number; reason?: string } {
  const observed = Date.parse(observedAt);
  const now = Date.parse(nowIso);
  if (Number.isNaN(observed) || Number.isNaN(now)) return { fresh: false, reason: "invalid timestamp" };
  const ageMinutes = (now - observed) / 60_000;
  if (ageMinutes < 0) return { fresh: false, ageMinutes, reason: "evidence timestamp is in the future" };
  if (ageMinutes > maxMinutes) return { fresh: false, ageMinutes, reason: `evidence is ${Math.round(ageMinutes)} minutes old` };
  return { fresh: true, ageMinutes };
}

export function validateResumeProvenance(
  input: unknown,
  rosters: { leaderThreadId: string; advisorThreadId: string; workerThreadIds: readonly string[]; issueKey: string },
  allowance: number,
): ResumeValidation {
  if (!input || typeof input !== "object") return { ok: false, error: "resume provenance is missing" };
  const value = input as ResumeProvenance;
  if (typeof value.priorWorkflow !== "string" || value.priorWorkflow.trim() === "") {
    return { ok: false, error: "prior workflow is required" };
  }
  if (!SHA.test(value.integratedCommitSha)) return { ok: false, error: "integrated commit must be a full SHA" };
  if (!value.worker || !WORKER_SEATS.has(value.worker.seat)) return { ok: false, error: "resume worker seat is not allowed" };
  if (!SHA.test(value.worker.commitSha) || value.worker.commitSha !== value.integratedCommitSha) {
    return { ok: false, error: "worker commit and integrated commit must be the exact same SHA" };
  }
  if (!rosters.workerThreadIds.includes(value.worker.threadId)) return { ok: false, error: "resume worker thread is not in the roster" };
  if (value.leaderThreadId !== rosters.leaderThreadId) return { ok: false, error: "resume leader thread changed" };
  if (value.advisorThreadId !== rosters.advisorThreadId) return { ok: false, error: "resume advisor thread changed" };
  if (!Number.isInteger(value.consumedPaidCalls) || value.consumedPaidCalls < 0) {
    return { ok: false, error: "consumed paid calls must be a non-negative integer" };
  }
  if (value.consumedPaidCalls > allowance) return { ok: false, error: "consumed paid calls exceed the run allowance" };
  if (typeof value.provenanceSource !== "string" || value.provenanceSource.trim() === "") {
    return { ok: false, error: "provenance source is required" };
  }
  if (typeof value.provenanceCheckedAt !== "string" || Number.isNaN(Date.parse(value.provenanceCheckedAt))) {
    return { ok: false, error: "provenance checkedAt must be an ISO timestamp" };
  }
  return { ok: true, value };
}

export function closureAllowed(input: {
  decision: string;
  approved: boolean;
  blocking: boolean;
  authorized: boolean;
  issueState: string;
  reviewedCommit: string;
  authCommit: string;
  branchOk: boolean;
}): { ok: boolean; error?: string } {
  if (input.decision !== "close") return { ok: false, error: "leader decision is not close" };
  if (!input.approved) return { ok: false, error: "review is not approved" };
  if (input.blocking) return { ok: false, error: "P0/P1 findings remain" };
  if (!input.authorized) return { ok: false, error: "closure is not explicitly authorized" };
  if (input.issueState !== "closed") return { ok: false, error: "issue is not actually closed" };
  if (input.reviewedCommit !== input.authCommit) return { ok: false, error: "closure commit differs from the reviewed commit" };
  if (!input.branchOk) return { ok: false, error: "branch mismatch" };
  return { ok: true };
}

export interface ExternalClosureReceipt {
  closed: boolean;
  issueKey: string;
  commitSha: string;
  closedBy: string;
  closedAt: string;
  url?: string;
  source: string;
}

export function validateExternalClosureReceiptFor(
  input: unknown,
  expected: { issueKey: string; commitSha: string },
): { ok: boolean; error?: string } {
  if (!input || typeof input !== "object") return { ok: false, error: "external closure receipt is missing" };
  const v = input as ExternalClosureReceipt;
  if (v.closed !== true) return { ok: false, error: "external receipt does not confirm closed" };
  if (v.issueKey !== expected.issueKey) return { ok: false, error: "external receipt issue key mismatch" };
  if (v.commitSha !== expected.commitSha) return { ok: false, error: "external receipt commit mismatch" };
  if (typeof v.closedBy !== "string" || v.closedBy.trim() === "") return { ok: false, error: "external receipt closedBy is missing" };
  if (typeof v.closedAt !== "string" || Number.isNaN(Date.parse(v.closedAt))) return { ok: false, error: "external receipt closedAt is invalid" };
  if (v.source !== "github-connector") return { ok: false, error: "external receipt must come from the authorized GitHub connector" };
  return { ok: true };
}
