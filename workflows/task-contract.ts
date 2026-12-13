// Pure, deterministic contracts shared by the V2.5 workflow and coordinator.
// Keep this file free of Node APIs and side effects so deploy.mjs can inline it.

export interface TaskContract {
  contractVersion: number;
  taskId: string;
  round: number;
  roundGoal: string;
  overallGoal: string;
  roundInputs: string[];
  roundOutputs: string[];
  allowedWritePaths: string[];
  forbiddenPaths: string[];
  baseSha: string;
  protocolConstraints: string[];
  dataManifest: {
    allowedDatasets: string[];
    sealedDatasets: string[];
    sealedCellIds: number[];
  };
  machineVerifiableTests: string[];
  roundAcceptance: string[];
  overallGoalAcceptance: string[];
  pendingOverallItems: string[];
  resourceBudget: {
    paidRun: boolean;
    paidCallAllowance: number;
    slurmMaxJobs: number;
    slurmMaxWallMinutes: number;
  };
}

export interface TaskContractValidation {
  ok: boolean;
  errors: string[];
}

const FULL_SHA = /^[0-9a-f]{40}$/i;

function nonEmpty(value: unknown): value is string {
  return typeof value === "string" && value.trim() !== "";
}

function stringArray(value: unknown): value is string[] {
  return Array.isArray(value) && value.every(nonEmpty);
}

export function validateTaskContract(contract: unknown): TaskContractValidation {
  if (!contract || typeof contract !== "object" || Array.isArray(contract)) {
    return { ok: false, errors: ["contract must be an object"] };
  }
  const value = contract as Partial<TaskContract>;
  const errors: string[] = [];
  if (!Number.isInteger(value.contractVersion) || (value.contractVersion as number) < 1) errors.push("contractVersion must be a positive integer");
  if (!nonEmpty(value.taskId)) errors.push("taskId is required");
  if (!Number.isInteger(value.round) || (value.round as number) < 0) errors.push("round must be a non-negative integer");
  if (!nonEmpty(value.roundGoal)) errors.push("roundGoal is required");
  if (!nonEmpty(value.overallGoal)) errors.push("overallGoal is required");
  for (const field of ["roundInputs", "roundOutputs", "allowedWritePaths", "forbiddenPaths", "protocolConstraints", "machineVerifiableTests", "roundAcceptance", "overallGoalAcceptance", "pendingOverallItems"] as const) {
    if (!stringArray(value[field])) errors.push(`${field} must be an array of non-empty strings`);
  }
  if (!nonEmpty(value.baseSha) || !FULL_SHA.test(value.baseSha)) errors.push("baseSha must be a full 40-hex SHA");
  if (!value.dataManifest || typeof value.dataManifest !== "object" || Array.isArray(value.dataManifest)) {
    errors.push("dataManifest is required");
  } else {
    if (!stringArray(value.dataManifest.allowedDatasets)) errors.push("dataManifest.allowedDatasets must be an array of non-empty strings");
    if (!stringArray(value.dataManifest.sealedDatasets)) errors.push("dataManifest.sealedDatasets must be an array of non-empty strings");
    if (!Array.isArray(value.dataManifest.sealedCellIds) || !value.dataManifest.sealedCellIds.every((cellId) => Number.isInteger(cellId) && cellId > 0)) {
      errors.push("dataManifest.sealedCellIds must contain positive integers");
    }
  }
  const budget = value.resourceBudget;
  if (!budget || typeof budget !== "object" || Array.isArray(budget)) {
    errors.push("resourceBudget is required");
  } else {
    if (typeof budget.paidRun !== "boolean") errors.push("resourceBudget.paidRun must be boolean");
    if (!Number.isInteger(budget.paidCallAllowance) || budget.paidCallAllowance < 0) errors.push("resourceBudget.paidCallAllowance must be a non-negative integer");
    if (!Number.isInteger(budget.slurmMaxJobs) || budget.slurmMaxJobs < 1) errors.push("resourceBudget.slurmMaxJobs must be a positive integer");
    if (!Number.isInteger(budget.slurmMaxWallMinutes) || budget.slurmMaxWallMinutes < 1) errors.push("resourceBudget.slurmMaxWallMinutes must be a positive integer");
    if (budget.paidRun === false && budget.paidCallAllowance !== 0) errors.push("paidCallAllowance must be zero when paidRun is false");
    if (budget.paidRun === true && budget.paidCallAllowance < 1) errors.push("paidRun requires a positive paidCallAllowance");
  }
  return { ok: errors.length === 0, errors };
}

function canonicalValue(value: unknown): string {
  if (value === null || typeof value !== "object") return JSON.stringify(value);
  if (Array.isArray(value)) return `[${value.map(canonicalValue).join(",")}]`;
  const record = value as Record<string, unknown>;
  const entries = Object.keys(record)
    .filter((key) => record[key] !== undefined)
    .sort()
    .map((key) => `${JSON.stringify(key)}:${canonicalValue(record[key])}`);
  return `{${entries.join(",")}}`;
}

export function canonicalContractJson(contract: TaskContract): string {
  return canonicalValue(contract);
}

// FNV-1a 64-bit over canonical UTF-16 code units. The algorithm and prefix are
// fixed so independent JS runtimes produce the same opaque contract digest.
export function contractDigest(contract: TaskContract): string {
  const text = canonicalContractJson(contract);
  let hash = 0xcbf29ce484222325n;
  for (let index = 0; index < text.length; index += 1) {
    hash ^= BigInt(text.charCodeAt(index));
    hash = BigInt.asUintN(64, hash * 0x100000001b3n);
  }
  return `fnv1a64-utf16:${hash.toString(16).padStart(16, "0")}`;
}

export interface ProtocolAlignmentRecord {
  status: "aligned" | "diverged";
  contractVersion: number;
  contractDigest: string;
  diffs: string[];
  advisorSeat: string;
  observedAt: string;
}

export interface LeaderProtocolSignoff {
  leaderSeat: string;
  contractVersion: number;
  contractDigest: string;
  signedAt: string;
}

export interface ProtocolAlignmentValidation {
  ok: boolean;
  dispatchAllowed: boolean;
  workerDispatches: 0 | 1;
  error?: string;
}

export function validateProtocolAlignment(
  contract: TaskContract,
  advisorAlign: ProtocolAlignmentRecord | null | undefined,
  leaderSignoff: LeaderProtocolSignoff | null | undefined,
): ProtocolAlignmentValidation {
  const invalidContract = validateTaskContract(contract);
  if (!invalidContract.ok) return { ok: false, dispatchAllowed: false, workerDispatches: 0, error: invalidContract.errors.join("; ") };
  if (!advisorAlign || typeof advisorAlign !== "object") return { ok: false, dispatchAllowed: false, workerDispatches: 0, error: "Advisor protocol alignment is missing" };
  if (advisorAlign.status !== "aligned") return { ok: false, dispatchAllowed: false, workerDispatches: 0, error: "Advisor protocol is not aligned" };
  if (!nonEmpty(advisorAlign.advisorSeat) || !Array.isArray(advisorAlign.diffs) || !advisorAlign.diffs.every(nonEmpty)) {
    return { ok: false, dispatchAllowed: false, workerDispatches: 0, error: "Advisor alignment record is malformed" };
  }
  if (advisorAlign.diffs.length > 0) return { ok: false, dispatchAllowed: false, workerDispatches: 0, error: "Advisor reports protocol differences despite aligned status" };
  if (!Number.isInteger(advisorAlign.contractVersion) || advisorAlign.contractVersion !== contract.contractVersion) {
    return { ok: false, dispatchAllowed: false, workerDispatches: 0, error: "Advisor contractVersion is stale or mismatched" };
  }
  const digest = contractDigest(contract);
  if (advisorAlign.contractDigest !== digest) return { ok: false, dispatchAllowed: false, workerDispatches: 0, error: "Advisor contractDigest is stale or mismatched" };
  if (typeof advisorAlign.observedAt !== "string" || Number.isNaN(Date.parse(advisorAlign.observedAt))) {
    return { ok: false, dispatchAllowed: false, workerDispatches: 0, error: "Advisor observedAt is invalid" };
  }
  if (!leaderSignoff || typeof leaderSignoff !== "object") return { ok: false, dispatchAllowed: false, workerDispatches: 0, error: "Leader protocol sign-off is missing" };
  if (!nonEmpty(leaderSignoff.leaderSeat)) return { ok: false, dispatchAllowed: false, workerDispatches: 0, error: "Leader seat is missing" };
  if (leaderSignoff.contractVersion !== contract.contractVersion) return { ok: false, dispatchAllowed: false, workerDispatches: 0, error: "Leader contractVersion is stale or mismatched" };
  if (leaderSignoff.contractDigest !== digest) return { ok: false, dispatchAllowed: false, workerDispatches: 0, error: "Leader contractDigest is stale or mismatched" };
  if (typeof leaderSignoff.signedAt !== "string" || Number.isNaN(Date.parse(leaderSignoff.signedAt))) {
    return { ok: false, dispatchAllowed: false, workerDispatches: 0, error: "Leader signedAt is invalid" };
  }
  return { ok: true, dispatchAllowed: true, workerDispatches: 1 };
}

export interface WorkerSlice {
  role?: string;
  goal?: string;
  allowedWritePaths: string[];
  reportFormat?: string;
}

function canonicalPath(value: string): string {
  const absolute = value.startsWith("/");
  const segments: string[] = [];
  for (const segment of value.replace(/\\/g, "/").split("/")) {
    if (segment === "" || segment === ".") continue;
    if (segment === "..") {
      if (segments.length > 0) segments.pop();
      else segments.push("..");
    } else {
      segments.push(segment);
    }
  }
  return `${absolute ? "/" : ""}${segments.join("/")}` || (absolute ? "/" : ".");
}

function pathWithin(parent: string, child: string): boolean {
  const root = canonicalPath(parent).replace(/\/$/, "");
  const path = canonicalPath(child).replace(/\/$/, "");
  return path === root || path.startsWith(`${root}/`);
}

function lines(label: string, values: readonly string[]): string {
  const body = values.length === 0 ? "- (none)" : values.map((value) => `- ${value.replace(/\r?\n/g, "\\n")}`).join("\n");
  return `${label}\n${body}`;
}

function inlineText(value: string): string {
  return value.replace(/\r?\n/g, "\\n");
}

export function renderFrozenWorkerBrief(contract: TaskContract, workerSlice: WorkerSlice): string {
  const contractCheck = validateTaskContract(contract);
  if (!contractCheck.ok) throw new Error(`cannot render invalid task contract: ${contractCheck.errors.join("; ")}`);
  if (!workerSlice || !Array.isArray(workerSlice.allowedWritePaths) || workerSlice.allowedWritePaths.length === 0 || !workerSlice.allowedWritePaths.every(nonEmpty)) {
    throw new Error("worker slice must declare non-empty allowedWritePaths");
  }
  const outOfScope = workerSlice.allowedWritePaths.filter((path) => !contract.allowedWritePaths.some((allowed) => pathWithin(allowed, path)));
  if (outOfScope.length > 0) throw new Error(`worker slice expands frozen write scope: ${outOfScope.join(", ")}`);
  return [
    `1. Role: ${inlineText(workerSlice.role?.trim() || "Worker")}`,
    `2. Goal: ${inlineText(workerSlice.goal?.trim() || contract.roundGoal)}`,
    `3. Background: ${inlineText(contract.taskId)}, round ${contract.round}; overall goal: ${inlineText(contract.overallGoal)}`,
    lines("4. Inputs and outputs:", [...contract.roundInputs.map((item) => `input: ${item}`), ...contract.roundOutputs.map((item) => `output: ${item}`)]),
    lines("5. Scope and constraints:", [
      ...workerSlice.allowedWritePaths.map((path) => `write: ${canonicalPath(path)}`),
      ...contract.forbiddenPaths.map((path) => `forbidden: ${path}`),
      ...contract.protocolConstraints.map((item) => `protocol: ${item}`),
    ]),
    lines("6. Acceptance:", [...contract.roundAcceptance, ...contract.machineVerifiableTests.map((item) => `test: ${item}`), ...contract.overallGoalAcceptance.map((item) => `overall: ${item}`)]),
    `7. Report: ${inlineText(workerSlice.reportFormat?.trim() || "report changed files, checks actually run, results, and remaining pending overall items")}. Pending overall items: ${inlineText(contract.pendingOverallItems.join("; ") || "none")}`,
  ].join("\n");
}

export type FindingSeverity = "P0" | "P1" | "P2" | "P3";
export type FindingScope = "in_round" | "out_of_scope_pending";

export interface ScopeClassifiedFinding {
  severity: FindingSeverity;
  scope: FindingScope;
  clauseRef: string;
  summary: string;
  evidence: string;
}

export interface ScopeClassifiedReview {
  reviewedCommitSha: string;
  reviewerWorktreeClean: boolean;
  readOnly: boolean;
  findings: ScopeClassifiedFinding[];
}

export interface ScopeClassifiedReviewValidation {
  ok: boolean;
  error?: string;
  inRoundBlocking: ScopeClassifiedFinding[];
  pendingOverallItems: string[];
}

const DOWNGRADE_MARKERS = /(?:protocol|frozen|control[ _-]?def|data[ _-]?split|acceptance[ _-]?cmd|resource[ _-]?budget|test\s*48|held[ _-]?out|cell[_ -]?(?:9|13|69|80|77|21)|\bsac\b|\bsealed(?:[_ -]?data)?\b|\bpush\b|\bclosure\b|\bpaid\b|authori[sz]ation|authori[sz]ed)/i;

function badReview(error: string): ScopeClassifiedReviewValidation {
  return { ok: false, error, inRoundBlocking: [], pendingOverallItems: [] };
}

export function validateScopeClassifiedReview(
  review: unknown,
  expected: { pinnedCommitSha: string },
): ScopeClassifiedReviewValidation {
  if (!review || typeof review !== "object" || Array.isArray(review)) return badReview("scope-classified review is missing");
  const value = review as Partial<ScopeClassifiedReview>;
  if (!FULL_SHA.test(expected.pinnedCommitSha) || value.reviewedCommitSha !== expected.pinnedCommitSha || !FULL_SHA.test(String(value.reviewedCommitSha))) {
    return badReview("reviewedCommitSha does not match the pinned commit");
  }
  if (value.reviewerWorktreeClean !== true) return badReview("reviewer worktree is not observed clean");
  if (value.readOnly !== true) return badReview("reviewer was not read-only");
  if (!Array.isArray(value.findings)) return badReview("review findings are missing");
  const inRoundBlocking: ScopeClassifiedFinding[] = [];
  const pendingOverallItems: string[] = [];
  for (const finding of value.findings) {
    if (!finding || !["P0", "P1", "P2", "P3"].includes(finding.severity) || !["in_round", "out_of_scope_pending"].includes(finding.scope)) {
      return badReview("finding severity or scope is invalid");
    }
    if (!nonEmpty(finding.clauseRef) || !nonEmpty(finding.summary) || !nonEmpty(finding.evidence)) return badReview("finding requires clauseRef, summary, and evidence");
    if (finding.scope === "out_of_scope_pending" && DOWNGRADE_MARKERS.test(`${finding.clauseRef} ${finding.summary} ${finding.evidence}`)) {
      return badReview(`frozen protocol, sealed data, or authorization finding cannot be downgraded: ${finding.clauseRef}`);
    }
    if (finding.scope === "in_round" && (finding.severity === "P0" || finding.severity === "P1")) inRoundBlocking.push(finding);
    if (finding.scope === "out_of_scope_pending") pendingOverallItems.push(`[${finding.clauseRef}] ${finding.summary}`);
  }
  return { ok: true, inRoundBlocking, pendingOverallItems };
}

const COMPLETED_CLOSE_STATES = new Set(["closed", "done", "completed", "complete", "resolved"]);

export function closureAllowedWithContract(input: {
  pendingOverallItems: readonly unknown[];
  inRoundBlocking: readonly unknown[];
  issueCloseState: string;
}): { ok: boolean; error?: string } {
  if (!Array.isArray(input.pendingOverallItems) || input.pendingOverallItems.length > 0) return { ok: false, error: "pending overall items remain" };
  if (!Array.isArray(input.inRoundBlocking) || input.inRoundBlocking.length > 0) return { ok: false, error: "in-round blocking findings remain" };
  const state = typeof input.issueCloseState === "string" ? input.issueCloseState.trim().toLowerCase() : "";
  if (state === "not planned" || state === "duplicate" || !COMPLETED_CLOSE_STATES.has(state)) {
    return { ok: false, error: `issue close state is not a completed close state: ${input.issueCloseState}` };
  }
  return { ok: true };
}
