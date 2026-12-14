// Pure, deterministic contracts shared by the V2.5 workflow and coordinator.
// Keep this file free of Node APIs and side effects so deploy.mjs can inline it.

export interface WorkerSubtask {
  subtaskId: string;
  title: string;
  allowedWritePaths: string[];
  subWorktreePath?: string;
  slurmBudget: {
    maxJobs: number;
    maxWallMinutes: number;
  };
  acceptanceCommands: string[];
  workerPrompt: string;
}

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
  targetDevBranch?: string;
  subtasks?: WorkerSubtask[];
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
  if (value.targetDevBranch !== undefined && !nonEmpty(value.targetDevBranch)) {
    errors.push("targetDevBranch must be a non-empty branch name when provided");
  }
  if (value.subtasks !== undefined && errors.length === 0) {
    const subCheck = validateWorkerSubtasksIsolation(value.subtasks, value as TaskContract);
    if (!subCheck.ok) errors.push(...subCheck.errors);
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
  resolvedPendingItems?: string[];
}

export interface ScopeClassifiedReviewValidation {
  ok: boolean;
  error?: string;
  inRoundBlocking: ScopeClassifiedFinding[];
  pendingOverallItems: string[];
  resolvedPendingItems: string[];
}

const DOWNGRADE_MARKERS = /(?:protocol|frozen|control[ _-]?def|data[ _-]?split|acceptance[ _-]?cmd|resource[ _-]?budget|test\s*48|held[ _-]?out|cell[_ -]?(?:9|13|69|80|77|21)|\bsac\b|\bsealed(?:[_ -]?data)?\b|\bpush\b|\bclosure\b|\bpaid\b|authori[sz]ation|authori[sz]ed)/i;

function badReview(error: string): ScopeClassifiedReviewValidation {
  return { ok: false, error, inRoundBlocking: [], pendingOverallItems: [], resolvedPendingItems: [] };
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
  if (value.resolvedPendingItems !== undefined && !stringArray(value.resolvedPendingItems)) {
    return badReview("resolvedPendingItems must be an array of non-empty strings");
  }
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
  const resolvedPendingItems = [...new Set(value.resolvedPendingItems ?? [])];
  return { ok: true, inRoundBlocking, pendingOverallItems, resolvedPendingItems };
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

const SEALED_SUBTASK_MARKER = /(?:^|[\/._ -])(?:test48|heldout|heldout[_ -]?6|cell[_ -]?(?:9|13|69|80|77|21)|sac|sealed)(?=$|[\/._ -])/i;

function subtaskTouchesSealedData(
  writePath: string,
  manifest: Pick<TaskContract["dataManifest"], "sealedDatasets" | "sealedCellIds">,
): boolean {
  const normalized = canonicalPath(writePath).toLowerCase();
  if (SEALED_SUBTASK_MARKER.test(normalized)) return true;
  const pathTokens = normalized.split(/[\\/._ -]+/).filter(Boolean);
  for (const dataset of manifest.sealedDatasets ?? []) {
    const targetTokens = canonicalPath(dataset).toLowerCase().split(/[\\/._ -]+/).filter(Boolean);
    for (let start = 0; targetTokens.length > 0 && start <= pathTokens.length - targetTokens.length; start += 1) {
      if (targetTokens.every((token, offset) => pathTokens[start + offset] === token)) return true;
    }
  }
  for (const cellId of manifest.sealedCellIds ?? []) {
    if (new RegExp(`(?:^|[\\/._ -])cell[_ -]?${cellId}(?=$|[\\/._ -])`, "i").test(normalized)) return true;
  }
  return false;
}

/** Require next round's contract to preserve every unresolved pending item carried from prior rounds. */
export function mergeCarriedPendingItems(
  carriedPending: readonly string[],
  nextContractPending: readonly string[],
): { ok: true; pending: string[] } | { ok: false; missing: string[]; error: string } {
  const nextSet = new Set(nextContractPending);
  const missing = carriedPending.filter((item) => !nextSet.has(item));
  if (missing.length > 0) {
    return {
      ok: false,
      missing,
      error: `next-round contract omitted unresolved pendingOverallItems without Reviewer verification: ${missing.join("; ")}`,
    };
  }
  return { ok: true, pending: [...new Set([...carriedPending, ...nextContractPending])] };
}

/** Retire prior pending items ONLY when cross-family Reviewer explicitly confirms resolution with zero in-round blockers. */
export function reconcilePendingAfterReview(input: {
  activePending: readonly string[];
  newOutOfScope: readonly string[];
  reviewerResolved: readonly string[];
  inRoundBlockingCount: number;
}): string[] {
  const newSet = new Set(input.newOutOfScope);
  const resolvedSet = input.inRoundBlockingCount === 0 ? new Set(input.reviewerResolved) : new Set<string>();
  const retained = input.activePending.filter((item) => newSet.has(item) || !resolvedSet.has(item));
  return [...new Set([...retained, ...input.newOutOfScope])];
}

/** Validate WorkerSubtask[] write isolation, Slurm budgets, prompts, and non-sealed write scope. */
export function validateWorkerSubtasksIsolation(
  subtasks: unknown,
  contract: Pick<TaskContract, "allowedWritePaths" | "forbiddenPaths" | "resourceBudget" | "dataManifest">,
): TaskContractValidation {
  if (!Array.isArray(subtasks) || subtasks.length < 1) {
    return { ok: false, errors: ["subtasks must be a non-empty array"] };
  }
  const errors: string[] = [];
  const seenIds = new Set<string>();
  const normalizedSubtasks: { subtaskId: string; paths: string[]; subWorktree?: string; maxJobs: number }[] = [];
  let totalSlurmJobs = 0;
  for (let i = 0; i < subtasks.length; i += 1) {
    const item = subtasks[i] as Partial<WorkerSubtask> | undefined;
    if (!item || typeof item !== "object" || Array.isArray(item)) {
      errors.push(`subtasks[${i}] must be an object`);
      continue;
    }
    if (!nonEmpty(item.subtaskId) || !/^[A-Za-z0-9._:-]+$/.test(item.subtaskId)) {
      errors.push(`subtasks[${i}].subtaskId must be a safe non-empty id`);
    } else if (seenIds.has(item.subtaskId)) {
      errors.push(`duplicate subtaskId: ${item.subtaskId}`);
    } else {
      seenIds.add(item.subtaskId);
    }
    if (!nonEmpty(item.title)) errors.push(`subtasks[${i}].title is required`);
    if (!stringArray(item.allowedWritePaths)) {
      errors.push(`subtasks[${i}].allowedWritePaths must be non-empty`);
    } else {
      for (const writePath of item.allowedWritePaths) {
        if (!contract.allowedWritePaths.some((allowed) => pathWithin(allowed, writePath))) {
          errors.push(`subtasks[${i}] write path outside contract scope: ${writePath}`);
        }
        if (contract.forbiddenPaths.some((forbidden) => pathWithin(forbidden, writePath) || pathWithin(writePath, forbidden))) {
          errors.push(`subtasks[${i}] write path overlaps forbiddenPaths: ${writePath}`);
        }
        if (subtaskTouchesSealedData(writePath, contract.dataManifest)) {
          errors.push(`subtasks[${i}] write path touches sealed reference: ${writePath}`);
        }
      }
    }
    if (item.subWorktreePath !== undefined) {
      if (!nonEmpty(item.subWorktreePath) || !item.subWorktreePath.startsWith("/")) {
        errors.push(`subtasks[${i}].subWorktreePath must be an absolute path when specified`);
      }
    }
    if (!item.slurmBudget || typeof item.slurmBudget !== "object") {
      errors.push(`subtasks[${i}].slurmBudget is required`);
    } else {
      const { maxJobs, maxWallMinutes } = item.slurmBudget;
      if (!Number.isInteger(maxJobs) || maxJobs < 0 || maxJobs > contract.resourceBudget.slurmMaxJobs) {
        errors.push(`subtasks[${i}].slurmBudget.maxJobs exceeds contract budget or is invalid`);
      } else {
        totalSlurmJobs += maxJobs;
      }
      if (!Number.isInteger(maxWallMinutes) || maxWallMinutes < 1 || maxWallMinutes > contract.resourceBudget.slurmMaxWallMinutes) {
        errors.push(`subtasks[${i}].slurmBudget.maxWallMinutes exceeds contract budget or is invalid`);
      }
    }
    if (!stringArray(item.acceptanceCommands)) errors.push(`subtasks[${i}].acceptanceCommands must be non-empty`);
    if (!nonEmpty(item.workerPrompt)) errors.push(`subtasks[${i}].workerPrompt is required`);

    if (nonEmpty(item.subtaskId) && stringArray(item.allowedWritePaths)) {
      normalizedSubtasks.push({
        subtaskId: item.subtaskId,
        paths: item.allowedWritePaths.map(canonicalPath),
        subWorktree: item.subWorktreePath ? canonicalPath(item.subWorktreePath) : undefined,
        maxJobs: Number.isInteger(item.slurmBudget?.maxJobs) ? item.slurmBudget!.maxJobs : 0,
      });
    }
  }
  if (totalSlurmJobs > contract.resourceBudget.slurmMaxJobs) {
    errors.push(`sum of subtask slurmBudget.maxJobs (${totalSlurmJobs}) exceeds contract slurmMaxJobs (${contract.resourceBudget.slurmMaxJobs})`);
  }
  for (let a = 0; a < normalizedSubtasks.length; a += 1) {
    for (let b = a + 1; b < normalizedSubtasks.length; b += 1) {
      const left = normalizedSubtasks[a];
      const right = normalizedSubtasks[b];
      const sameWorktree = left.subWorktree === right.subWorktree;
      if (sameWorktree) {
        const overlaps = left.paths.some((lp) => right.paths.some((rp) => pathWithin(lp, rp) || pathWithin(rp, lp)));
        if (overlaps) {
          errors.push(`subtasks ${left.subtaskId} and ${right.subtaskId} share a worktree and have overlapping allowedWritePaths`);
        }
      }
    }
  }
  return { ok: errors.length === 0, errors };
}

export interface SubagentBindingRecord {
  role: "advisor" | "worker" | "reviewer";
  subtaskId?: string;
  seatId: string;
  threadId: string;
  parentThreadId: string;
  relationshipToParent: "subagent";
  worktree: string;
}

export interface SingleLeaderTopology {
  issueKey: string;
  issueBranch: string;
  targetDevBranch: string;
  leaderThreadId: string;
  leaderWorktree: string;
  leaderSeat: string;
  subagents: SubagentBindingRecord[];
}

const PROTECTED_TARGET_BRANCHES = new Set(["main", "master"]);

/** Enforce 1 Issue = 1 Worktree = 1 Top-Level Leader session and native subagent tree ownership. */
export function validateSingleLeaderSubagentTree(
  topology: unknown,
  options: { allowCleanSharedReadOnlyReviewer?: boolean } = {},
): { ok: boolean; error?: string } {
  if (!topology || typeof topology !== "object" || Array.isArray(topology)) {
    return { ok: false, error: "single-leader topology is missing" };
  }
  const value = topology as Partial<SingleLeaderTopology>;
  if (!nonEmpty(value.issueKey)) return { ok: false, error: "issueKey is required" };
  if (!nonEmpty(value.issueBranch) || PROTECTED_TARGET_BRANCHES.has(value.issueBranch)) {
    return { ok: false, error: "issueBranch must be an isolated feature branch" };
  }
  if (!nonEmpty(value.targetDevBranch) || value.targetDevBranch === value.issueBranch) {
    return { ok: false, error: "targetDevBranch must be a distinct merge target branch" };
  }
  if (!nonEmpty(value.leaderThreadId)) return { ok: false, error: "leaderThreadId is required" };
  if (!nonEmpty(value.leaderWorktree) || !value.leaderWorktree.startsWith("/")) {
    return { ok: false, error: "leaderWorktree must be an absolute path" };
  }
  if (!nonEmpty(value.leaderSeat)) return { ok: false, error: "leaderSeat is required" };
  if (!Array.isArray(value.subagents) || value.subagents.length < 2) {
    return { ok: false, error: "subagents must bind at least Advisor, Workers, and Reviewer inside the Leader thread" };
  }
  const leaderCanonWt = canonicalPath(value.leaderWorktree);
  const seenThreads = new Set<string>([value.leaderThreadId]);
  const workerWorktrees = new Set<string>();
  let hasAdvisor = false;
  let hasReviewer = false;
  let workerCount = 0;

  for (const child of value.subagents) {
    if (!child || typeof child !== "object") return { ok: false, error: "subagent entry is invalid" };
    if (!["advisor", "worker", "reviewer"].includes(String(child.role))) {
      return { ok: false, error: `unsupported subagent role: ${String(child.role)}` };
    }
    if (child.relationshipToParent !== "subagent" || child.parentThreadId !== value.leaderThreadId) {
      return { ok: false, error: `role ${child.role} (${child.threadId}) must be a direct subagent of Leader thread ${value.leaderThreadId}; flat sibling slots are retired` };
    }
    if (!nonEmpty(child.threadId) || seenThreads.has(child.threadId)) {
      return { ok: false, error: `subagent threadId missing or collides: ${String(child.threadId)}` };
    }
    seenThreads.add(child.threadId);
    if (!nonEmpty(child.worktree) || !child.worktree.startsWith("/")) {
      return { ok: false, error: `subagent ${child.role} worktree must be absolute` };
    }
    if (!nonEmpty(child.seatId)) return { ok: false, error: `subagent ${child.role} seatId is required` };

    const childCanonWt = canonicalPath(child.worktree);
    if (child.role === "advisor") {
      hasAdvisor = true;
    } else if (child.role === "worker") {
      workerCount += 1;
      if (!nonEmpty(child.subtaskId)) return { ok: false, error: "worker subagent requires subtaskId" };
      if (childCanonWt !== leaderCanonWt && workerWorktrees.has(childCanonWt)) {
        return { ok: false, error: `duplicate isolated worker sub-worktree: ${child.worktree}` };
      }
      workerWorktrees.add(childCanonWt);
    } else if (child.role === "reviewer") {
      hasReviewer = true;
      if (child.seatId === value.leaderSeat) {
        return { ok: false, error: "reviewer subagent seat must differ from leaderSeat" };
      }
      if (!options.allowCleanSharedReadOnlyReviewer && childCanonWt === leaderCanonWt) {
        return { ok: false, error: "reviewer subagent worktree must be isolated unless clean shared read-only is verified" };
      }
    }
  }

  if (!hasAdvisor || workerCount < 1 || !hasReviewer) {
    return { ok: false, error: "single-leader tree requires Advisor, at least one Worker, and Reviewer subagents" };
  }
  return { ok: true };
}

export interface MergeAndCloseInput {
  issueKey: string;
  issueBranch: string;
  targetDevBranch: string;
  integratedCommitSha: string;
  reviewedCommitSha: string;
  leaderSeat: string;
  leaderFamily: string;
  reviewerSeat: string;
  reviewerFamily: string;
  reviewerApproved: boolean;
  allRegressionTestsPassed: boolean;
  docsUpdated: boolean;
  pendingOverallItems: readonly unknown[];
  inRoundBlocking: readonly unknown[];
  issueCloseState: string;
  mergeForce?: boolean;
  mergeVerified?: {
    mergedInto: string;
    targetHeadSha: string;
    ancestryOk: boolean;
    clean: boolean;
    force: false;
  };
  requireMergeVerified?: boolean;
}

/** Strict closure + non-force merge-back gate back to targetDevBranch (e.g. feat/digital-twin). */
export function validateMergeAndCloseGate(input: MergeAndCloseInput): {
  ok: boolean;
  error?: string;
  mergePlan?: { sourceBranch: string; targetBranch: string; commitSha: string; force: false; closeIssue: string };
} {
  const closed = closureAllowedWithContract({
    pendingOverallItems: input.pendingOverallItems,
    inRoundBlocking: input.inRoundBlocking,
    issueCloseState: input.issueCloseState,
  });
  if (!closed.ok) return closed;
  if (!FULL_SHA.test(input.integratedCommitSha) || input.reviewedCommitSha !== input.integratedCommitSha) {
    return { ok: false, error: "reviewedCommitSha must match integratedCommitSha" };
  }
  if (!input.reviewerApproved) return { ok: false, error: "cross-family reviewer approval is required" };
  if (input.reviewerSeat === input.leaderSeat || input.reviewerFamily === input.leaderFamily) {
    return { ok: false, error: "closure requires cross-family independent review" };
  }
  if (!input.allRegressionTestsPassed) return { ok: false, error: "full relevant regression tests must pass before merge" };
  if (!input.docsUpdated) return { ok: false, error: "Achieve.md and Workthrough.md must be updated before merge" };
  if (input.mergeForce === true) return { ok: false, error: "force merge or force push is forbidden" };
  if (!nonEmpty(input.issueBranch) || !nonEmpty(input.targetDevBranch) || input.issueBranch === input.targetDevBranch) {
    return { ok: false, error: "source issueBranch and targetDevBranch must be valid and distinct" };
  }
  if (input.requireMergeVerified || input.mergeVerified !== undefined) {
    const mv = input.mergeVerified;
    if (!mv || mv.mergedInto !== input.targetDevBranch || !FULL_SHA.test(mv.targetHeadSha) || mv.ancestryOk !== true || mv.clean !== true || mv.force !== false) {
      return { ok: false, error: "clean non-force merge onto targetDevBranch must be verified before closing the issue" };
    }
  }
  return {
    ok: true,
    mergePlan: {
      sourceBranch: input.issueBranch,
      targetBranch: input.targetDevBranch,
      commitSha: input.integratedCommitSha,
      force: false,
      closeIssue: input.issueKey,
    },
  };
}

export interface IssueStageCommentInput {
  issueKey: string;
  round: number;
  baseSha: string;
  integratedCommitSha: string;
  leaderSeat: string;
  advisorSeat: string;
  reviewerSeat: string;
  subtaskSummaries: { subtaskId: string; workerSeat: string; commitSha: string; slurmJobIds: string[]; status: string }[];
  coreMetricsSummary: string;
  completedItems: string[];
  pendingItems: string[];
  verdict: "continue" | "close";
  nextPlanOrSummary: string;
}

export function formatIssueStageComment(input: IssueStageCommentInput): string {
  const workers = input.subtaskSummaries.length === 0
    ? "- (none)"
    : input.subtaskSummaries.map((s) =>
      `- \`${s.subtaskId}\` | seat=\`${s.workerSeat}\` | sha=\`${s.commitSha.slice(0, 10)}\` | slurm=\`${s.slurmJobIds.join(",") || "none"}\` | ${s.status}`
    ).join("\n");
  const doneList = input.completedItems.length === 0 ? "- (none)" : input.completedItems.map((x) => `- ${x}`).join("\n");
  const pendingList = input.pendingItems.length === 0 ? "- (none)" : input.pendingItems.map((x) => `- ${x}`).join("\n");
  return [
    `## V2.5 Autonomous Team — Issue #${input.issueKey} Round ${input.round} (${input.verdict === "close" ? "Final Verification & Close" : "Stage Summary"})`,
    "",
    `- **Base SHA**: \`${input.baseSha}\``,
    `- **Integrated SHA**: \`${input.integratedCommitSha}\``,
    `- **Seats**: Leader=\`${input.leaderSeat}\`, Advisor=\`${input.advisorSeat}\`, Reviewer=\`${input.reviewerSeat}\``,
    `- **Metrics**: ${input.coreMetricsSummary}`,
    "",
    "### Subtasks & Slurm Receipts",
    workers,
    "",
    "### Completed This Round",
    doneList,
    "",
    "### Pending (`out_of_scope_pending` / Open)",
    pendingList,
    "",
    "### Next Action",
    input.nextPlanOrSummary,
  ].join("\n");
}
