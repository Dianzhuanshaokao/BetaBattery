// Persistent quota evidence shared by the V2.1 workflow and its tests.
// Pure functions: no imports, no I/O, no secret or token handling.

export type QuotaStatus = "blocked" | "available";

export type QuotaReset =
  | { kind: "verified"; at: string; raw: string }
  | { kind: "unknown"; raw: string; timezoneAbsent?: boolean };

export interface QuotaEvidence {
  seatId: string;
  family: string;
  instanceId?: string;
  threadId: string;
  worktree?: string;
  observedAt: string;
  rawError: string;
  reset: QuotaReset;
  status: QuotaStatus;
  source: string;
  modelSelection?: { instanceId: string; model: string; options?: { id: string; value: string }[] };
}

export interface QuotaValidation {
  ok: boolean;
  error?: string;
  seatId?: string;
  blocked?: boolean;
  resetKnown?: boolean;
  resetAt?: string;
}

export interface RawAgentFailureEvidence {
  attempt: number;
  runId: string;
  round: number;
  gate: string;
  seatId: string;
  instanceId: string;
  billingPool: string;
  threadId: string;
  worktree: string;
  wrapperReason: string;
  rawThreadError: string;
  observedAt: string;
  source: string;
}

export interface RawAgentFailureExpectedBinding {
  attempt: number;
  threadId: string;
  worktree: string;
  instanceId: string;
  billingPool: string;
  runId?: string;
  round?: number;
  gate?: string;
  seatId?: string;
}

export function validateRawAgentFailureEvidence(
  evidence: unknown,
  expected: RawAgentFailureExpectedBinding,
): { ok: boolean; error?: string } {
  if (!evidence || typeof evidence !== "object" || Array.isArray(evidence)) return { ok: false, error: "raw agent failure evidence is missing" };
  const value = evidence as Partial<RawAgentFailureEvidence>;
  if (!Number.isInteger(value.attempt) || (value.attempt as number) < 0) return { ok: false, error: "failure attempt must be a non-negative integer" };
  if (value.attempt !== expected.attempt) return { ok: false, error: "failure attempt does not match the active attempt" };
  for (const field of ["runId", "gate", "seatId", "instanceId", "billingPool", "threadId", "worktree", "wrapperReason", "rawThreadError", "source"] as const) {
    if (typeof value[field] !== "string" || value[field]!.trim() === "") return { ok: false, error: `${field} is required in raw agent failure evidence` };
  }
  if (!Number.isInteger(value.round) || (value.round as number) < 0) return { ok: false, error: "failure round must be a non-negative integer" };
  if (typeof value.observedAt !== "string" || Number.isNaN(Date.parse(value.observedAt))) return { ok: false, error: "failure observedAt is invalid" };
  if (typeof expected.threadId !== "string" || value.threadId !== expected.threadId) return { ok: false, error: "failure threadId does not match the active attempt" };
  if (typeof expected.worktree !== "string" || value.worktree !== expected.worktree) return { ok: false, error: "failure worktree does not match the active attempt" };
  if (typeof expected.instanceId !== "string" || value.instanceId !== expected.instanceId) return { ok: false, error: "failure instanceId does not match the active attempt" };
  if (typeof expected.billingPool !== "string" || value.billingPool !== expected.billingPool) return { ok: false, error: "failure billingPool does not match the active attempt" };
  for (const field of ["runId", "round", "gate", "seatId"] as const) {
    if (expected[field] !== undefined && value[field] !== expected[field]) return { ok: false, error: `failure ${field} does not match the active attempt` };
  }
  return { ok: true };
}

export interface ClassifiedFailure {
  kind: "provider_quota" | "disk_or_resource_quota" | "non_quota_failure";
  matchedPattern?: string;
  reason: string;
}

export function classifyFailureError(rawError: unknown, context?: unknown): ClassifiedFailure {
  const contextText = context && typeof context === "object"
    ? Object.values(context as Record<string, unknown>).filter((value) => typeof value === "string" || typeof value === "number").join(" ")
    : "";
  const text = `${String(rawError ?? "")} ${contextText}`;
  const localFailurePatterns: [RegExp, string, ClassifiedFailure["kind"], string][] = [
    [/disk\s+quota\s+exceeded/i, "Disk quota exceeded", "disk_or_resource_quota", "filesystem quota exhausted"],
    [/\bEDQUOT\b/i, "EDQUOT", "disk_or_resource_quota", "filesystem quota exhausted"],
    [/no\s+space\s+left\s+on\s+device/i, "No space left on device", "disk_or_resource_quota", "filesystem is out of space"],
    [/\bENOSPC\b/i, "ENOSPC", "disk_or_resource_quota", "filesystem is out of space"],
    [/\b(?:OOM|out[ -]of[ -]memory|oom[- ]kill)\b/i, "OOM", "disk_or_resource_quota", "process or job ran out of memory"],
    [/\bkilled\b/i, "killed", "disk_or_resource_quota", "process was killed"],
    [/\bpytest\b/i, "pytest", "non_quota_failure", "test runner failure is not provider quota evidence"],
    [/\bexit\s*code\b|\bexitCode\b/i, "exitCode", "non_quota_failure", "process exit status is not provider quota evidence"],
  ];
  for (const [pattern, matchedPattern, kind, reason] of localFailurePatterns) {
    if (pattern.test(text)) return { kind, matchedPattern, reason };
  }
  const providerPatterns: [RegExp, string][] = [
    [/usage\s+limit\s+reached/i, "usage limit reached"],
    [/individual\s+quota/i, "individual quota"],
    [/rate[ -]?limit/i, "rate limit"],
    [/(?:^|\D)429(?:\D|$)/i, "429"],
    [/resource\.exhausted/i, "resource.exhausted"],
    [/usage[_ -]?cap/i, "usage_cap"],
    [/insufficient[_ -]?quota/i, "insufficient_quota"],
    [/额度/, "额度"],
  ];
  for (const [pattern, matchedPattern] of providerPatterns) {
    if (pattern.test(text)) return { kind: "provider_quota", matchedPattern, reason: "raw error matches a recognized LLM provider/API quota signal" };
  }
  return { kind: "non_quota_failure", reason: "no recognized provider quota signal in the raw failure" };
}

const FAMILIES: Record<string, string> = {
  solXhigh: "codex",
  solApiXhigh: "codex",
  neonHigh: "antigravity",
  lunaMax: "codex",
  lunaApiMax: "codex",
  hydrogenHigh: "antigravity",
  deepseekFlashHigh: "claudeAgent",
};

const INSTANCES: Record<string, string> = {
  solXhigh: "codex",
  solApiXhigh: "codex_2",
  neonHigh: "antigravity",
  lunaMax: "codex",
  lunaApiMax: "codex_2",
  hydrogenHigh: "antigravity",
  deepseekFlashHigh: "claudeAgent",
};

const LEADERS = new Set(["neonHigh", "solXhigh", "solApiXhigh"]);
const SUBSCRIPTION_LEADERS = ["neonHigh", "solXhigh"];
const WORKERS = new Set(["lunaMax", "lunaApiMax", "hydrogenHigh", "deepseekFlashHigh"]);
const API_EVIDENCE_SEATS = new Set(["solApiXhigh", "lunaApiMax"]);
const LEADER_EVIDENCE_PRIORITY = ["neonHigh", "solXhigh", "solApiXhigh"];
const WORKER_EVIDENCE_PRIORITY = ["lunaMax", "lunaApiMax", "hydrogenHigh", "deepseekFlashHigh"];

export function isLeaderSeat(seatId: string): boolean {
  return LEADERS.has(seatId);
}

export function isWorkerSeat(seatId: string): boolean {
  return WORKERS.has(seatId);
}

export function validateQuotaEvidence(event: unknown, expectedSeat?: string): QuotaValidation {
  if (!event || typeof event !== "object") return { ok: false, error: "quota evidence is missing" };
  const value = event as QuotaEvidence;
  if (typeof value.seatId !== "string" || FAMILIES[value.seatId] === undefined) {
    return { ok: false, error: "seatId is not one of the five allowed seats" };
  }
  if (expectedSeat !== undefined && value.seatId !== expectedSeat) {
    return { ok: false, error: `quota seat changed: ${value.seatId} != ${expectedSeat}` };
  }
  if (value.family !== FAMILIES[value.seatId]) return { ok: false, error: "family does not match the seat" };
  if (value.instanceId !== undefined && value.instanceId !== INSTANCES[value.seatId]) {
    return { ok: false, error: "instanceId does not match the seat's billing pool" };
  }
  if (typeof value.threadId !== "string" || value.threadId.trim() === "") return { ok: false, error: "threadId is missing" };
  if (value.worktree !== undefined && (typeof value.worktree !== "string" || (!value.worktree.startsWith("/") && value.worktree !== ""))) {
    return { ok: false, error: "worktree must be absolute or empty when unknown" };
  }
  if (typeof value.observedAt !== "string" || Number.isNaN(Date.parse(value.observedAt))) {
    return { ok: false, error: "observedAt must be an ISO timestamp" };
  }
  if (typeof value.rawError !== "string" || value.rawError.trim() === "") return { ok: false, error: "raw provider error is required" };
  if (typeof value.source !== "string" || value.source.trim() === "") return { ok: false, error: "evidence source is required" };
  if (value.status !== "blocked" && value.status !== "available") return { ok: false, error: "status must be blocked or available" };
  if (!value.reset || typeof value.reset !== "object") return { ok: false, error: "reset evidence is required" };
  if (value.reset.kind === "verified") {
    if (typeof value.reset.at !== "string" || Number.isNaN(Date.parse(value.reset.at))) {
      return { ok: false, error: "verified reset at must be an ISO timestamp" };
    }
    if (typeof value.reset.raw !== "string" || value.reset.raw.trim() === "") return { ok: false, error: "verified reset raw text is required" };
    return { ok: true, seatId: value.seatId, blocked: value.status === "blocked", resetKnown: true, resetAt: value.reset.at };
  }
  if (value.reset.kind === "unknown") {
    if (typeof value.reset.raw !== "string" || value.reset.raw.trim() === "") return { ok: false, error: "unknown reset must preserve raw text" };
    if ("at" in value.reset) return { ok: false, error: "unknown reset must not contain a guessed timestamp" };
    return { ok: true, seatId: value.seatId, blocked: value.status === "blocked", resetKnown: false };
  }
  return { ok: false, error: "reset kind must be verified or unknown" };
}

export function bothLeaderCandidatesBlocked(events: readonly unknown[]): { ok: boolean; error?: string; evidence?: QuotaEvidence[] } {
  const seen = new Map<string, QuotaEvidence>();
  for (const event of events) {
    const checked = validateQuotaEvidence(event);
    if (!checked.ok) return { ok: false, error: checked.error };
    const value = event as QuotaEvidence;
    if (seen.has(value.seatId)) return { ok: false, error: `duplicate quota evidence for ${value.seatId}` };
    seen.set(value.seatId, value);
  }
  for (const seat of SUBSCRIPTION_LEADERS) {
    const value = seen.get(seat);
    if (value === undefined) return { ok: false, error: `missing quota evidence for leader candidate ${seat}` };
    if (value.status !== "blocked") return { ok: false, error: `${seat} is not blocked; do not park the loop` };
  }
  return { ok: true, evidence: [...seen.values()] };
}

export function isApiEvidenceSeat(seatId: string): boolean {
  return API_EVIDENCE_SEATS.has(seatId);
}

export function latestEvidenceFor(seatId: string, events: readonly unknown[]): { ok: boolean; evidence?: QuotaEvidence; error?: string } {
  let latest: QuotaEvidence | undefined;
  for (const event of events) {
    const checked = validateQuotaEvidence(event);
    if (!checked.ok) continue;
    const value = event as QuotaEvidence;
    if (value.seatId !== seatId) continue;
    if (latest === undefined || Date.parse(value.observedAt) > Date.parse(latest.observedAt)) {
      latest = value;
    } else if (Date.parse(value.observedAt) === Date.parse(latest.observedAt) && value.status !== latest.status) {
      return { ok: false, error: `conflicting evidence at the same timestamp for ${seatId}` };
    }
  }
  if (latest === undefined) return { ok: false, error: `no evidence for ${seatId}` };
  return { ok: true, evidence: latest };
}

export function availableLeader(events: readonly unknown[], options: { paidRunEnabled?: boolean } = {}): string | undefined {
  const allowed = LEADER_EVIDENCE_PRIORITY.filter((seat) => seat !== "solApiXhigh" || options.paidRunEnabled === true);
  for (const seat of allowed) {
    const latest = latestEvidenceFor(seat, events);
    if (latest.ok && latest.evidence?.status === "available") return seat;
  }
  return undefined;
}

export function validateUnsnoozeReceipt(input: unknown, expectedThreadId: string): { ok: boolean; error?: string } {
  if (!input || typeof input !== "object") return { ok: false, error: "unsnooze receipt is missing" };
  const value = input as { threadId?: unknown; action?: unknown; authorized?: unknown; verified?: unknown; observedAt?: unknown; source?: unknown };
  if (value.threadId !== expectedThreadId) return { ok: false, error: "unsnooze thread mismatch" };
  if (value.action !== "unsnooze") return { ok: false, error: "action must be unsnooze" };
  if (value.authorized !== true) return { ok: false, error: "unsnooze is not authorized" };
  if (value.verified !== true) return { ok: false, error: "unsnooze is not verified" };
  if (typeof value.observedAt !== "string" || Number.isNaN(Date.parse(value.observedAt))) return { ok: false, error: "unsnooze observedAt invalid" };
  if (value.source !== "t3_thread_organize") return { ok: false, error: "unsnooze source must be t3_thread_organize" };
  return { ok: true };
}

export function earliestVerifiedReset(events: readonly unknown[]): string | undefined {
  let earliest: string | undefined;
  for (const event of events) {
    const value = event as QuotaEvidence;
    if (!value || !value.reset || value.reset.kind !== "verified") continue;
    if (earliest === undefined || Date.parse(value.reset.at) < Date.parse(earliest)) earliest = value.reset.at;
  }
  return earliest;
}

export function secondsUntil(iso: string, now: Date): number | undefined {
  const at = Date.parse(iso);
  if (Number.isNaN(at)) return undefined;
  return Math.max(0, Math.ceil((at - now.getTime()) / 1000));
}

export function isFresh(observedAt: string, now: Date, maxMinutes: number): boolean {
  const at = Date.parse(observedAt);
  if (Number.isNaN(at)) return false;
  return now.getTime() - at >= 0 && now.getTime() - at <= maxMinutes * 60_000;
}

export function looksLikeQuota(reason: string): boolean {
  return /usage limit|quota|rate.?limit|429|usage.?cap|resource\.exhausted|额度|individual quota/i.test(String(reason));
}

export function preflightDecision(
  events: readonly unknown[],
  options: { paidRunEnabled?: boolean } = {},
): { action: "proceed" | "park"; seat?: string; earliestReset?: string; error?: string } {
  const available = availableLeader(events, options);
  if (available !== undefined) return { action: "proceed", seat: available };
  const blocked = bothLeaderCandidatesBlocked(events);
  if (blocked.ok) return { action: "park", earliestReset: earliestVerifiedReset(events) };
  return { action: "park", error: blocked.error ?? "no leader route has real available evidence" };
}

export function migrationSeat(
  failedSeat: string,
  events: readonly unknown[],
  options: { paidRunEnabled?: boolean } = {},
): string | undefined {
  const order = WORKER_EVIDENCE_PRIORITY.filter((seat) => seat !== "lunaApiMax" || options.paidRunEnabled === true);
  for (const seat of order) {
    if (seat === failedSeat || !WORKERS.has(seat)) continue;
    const latest = latestEvidenceFor(seat, events);
    if (latest.ok && latest.evidence?.status === "available") return seat;
  }
  return undefined;
}
