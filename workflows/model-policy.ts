// Single source of truth for the allowed T3 team seats.
// Five model/effort combinations across seven execution seats (two API-billed codex_2 routes).
// Pure data/functions: no imports, no I/O, safe to inline into the deployed workflow.

export type SeatId = "solXhigh" | "solApiXhigh" | "neonHigh" | "lunaMax" | "lunaApiMax" | "hydrogenHigh" | "deepseekFlashHigh";
export type Family = "codex" | "antigravity" | "claudeAgent";
export type BillingPool = "subscription" | "api" | "managed";

export interface ModelOption {
  id: string;
  value: string;
}

export interface Seat {
  seatId: SeatId;
  label: string;
  instanceId: string;
  model: string;
  options: ModelOption[];
  family: Family;
  billingPool: BillingPool;
}

export interface ModelSelection {
  instanceId: string;
  model: string;
  options?: ModelOption[] | Record<string, string>;
}

export interface VerificationEvent {
  threadId: string;
  worktree: string;
  modelSelection: ModelSelection;
  checkedAt: string;
  source: string;
}

export interface VerificationResult {
  ok: boolean;
  seatId?: SeatId;
  error?: string;
}

export interface QuotaFailure {
  kind: "quota" | "other";
  resetKnown: boolean;
  resetHours?: number | null;
  allUnavailable?: boolean;
}

export type QuotaDecision =
  | { action: "hold"; reason: string }
  | { action: "park"; reason: string }
  | { action: "await-signal"; reason: string }
  | { action: "durable-sleep"; seconds: number }
  | { action: "switch-model"; reason: string };

export const SEATS: Record<SeatId, Seat> = {
  solXhigh: {
    seatId: "solXhigh",
    label: "GPT-6.2 Sol Extra High (subscription)",
    instanceId: "codex",
    model: "gpt-6.2-sol",
    options: [{ id: "reasoningEffort", value: "xhigh" }],
    family: "codex",
    billingPool: "subscription",
  },
  solApiXhigh: {
    seatId: "solApiXhigh",
    label: "GPT-6.2 Sol Extra High (API-billed codex_2)",
    instanceId: "codex_2",
    model: "gpt-6.2-sol",
    options: [{ id: "reasoningEffort", value: "xhigh" }],
    family: "codex",
    billingPool: "api",
  },
  neonHigh: {
    seatId: "neonHigh",
    label: "Gemini 4 Neon High",
    instanceId: "antigravity",
    model: "gemini-4-neon",
    options: [{ id: "thought_level", value: "high" }],
    family: "antigravity",
    billingPool: "managed",
  },
  lunaMax: {
    seatId: "lunaMax",
    label: "GPT-6 Luna Max (subscription)",
    instanceId: "codex",
    model: "gpt-6-luna",
    options: [{ id: "reasoningEffort", value: "max" }],
    family: "codex",
    billingPool: "subscription",
  },
  lunaApiMax: {
    seatId: "lunaApiMax",
    label: "GPT-6 Luna Max (API-billed codex_2)",
    instanceId: "codex_2",
    model: "gpt-6-luna",
    options: [{ id: "reasoningEffort", value: "max" }],
    family: "codex",
    billingPool: "api",
  },
  hydrogenHigh: {
    seatId: "hydrogenHigh",
    label: "Gemini 4 Hydrogen High",
    instanceId: "antigravity",
    model: "gemini-4-hydrogen",
    options: [{ id: "thought_level", value: "high" }],
    family: "antigravity",
    billingPool: "managed",
  },
  deepseekFlashHigh: {
    seatId: "deepseekFlashHigh",
    label: "DeepSeek-V4-Flash High",
    instanceId: "claudeAgent",
    model: "deepseek-v4-flash",
    options: [{ id: "effort", value: "high" }],
    family: "claudeAgent",
    billingPool: "managed",
  },
};

export const SEAT_IDS: SeatId[] = ["neonHigh", "solXhigh", "solApiXhigh", "lunaMax", "lunaApiMax", "hydrogenHigh", "deepseekFlashHigh"];
export const DEFAULT_LEADER: SeatId = "neonHigh";
export const LEADER_REPLACEMENT: SeatId = "solXhigh";
export const ADVISOR: SeatId = "solXhigh";
export const ADVISOR_API: SeatId = "solApiXhigh";
export const ADVISOR_FALLBACK: SeatId = "neonHigh";
export const WORKER_PRIORITY: SeatId[] = ["lunaMax", "lunaApiMax", "hydrogenHigh", "deepseekFlashHigh"];
export const LEADER_ORDER: SeatId[] = ["neonHigh", "solXhigh", "solApiXhigh"];
export const MAX_ROUNDS = 3;
export const API_SEATS: SeatId[] = ["solApiXhigh", "lunaApiMax"];

export interface RoleDefaultsOverrides {
  leader?: SeatId | ModelSelection;
  worker?: SeatId | ModelSelection;
  advisor?: SeatId | ModelSelection;
  reviewer?: SeatId | ModelSelection;
  leaderSeat?: SeatId | ModelSelection;
  workerSeat?: SeatId | ModelSelection;
  advisorSeat?: SeatId | ModelSelection;
  reviewerSeat?: SeatId | ModelSelection;
  paidRun?: boolean;
  paidCallAllowance?: number;
}

export interface RoleDefaults {
  leaderSeat: SeatId;
  workerSeat: SeatId;
  advisorSeat: SeatId;
  reviewerSeat: SeatId;
  paidRun: boolean;
  paidCallAllowance: number;
}

export const ROLE_DEFAULTS = {
  leader: "neonHigh" as SeatId,
  worker: "lunaMax" as SeatId,
  advisor: "solXhigh" as SeatId,
  reviewer: "solXhigh" as SeatId,
  paidRun: false,
  paidCallAllowance: 0,
  allowedAdvisorSeats: ["solXhigh", "solApiXhigh", "neonHigh"] as SeatId[],
};

export const SINGLE_LEADER_ROLE_DEFAULTS = {
  leader: "neonHigh" as SeatId,
  worker: "lunaMax" as SeatId,
  advisor: "solXhigh" as SeatId,
  reviewer: "deepseekFlashHigh" as SeatId,
  paidRun: false,
  paidCallAllowance: 0,
  allowedAdvisorSeats: ["solXhigh", "solApiXhigh", "neonHigh"] as SeatId[],
};

function roleSeatId(choice: SeatId | ModelSelection | undefined): SeatId | undefined {
  if (choice === undefined) return undefined;
  if (typeof choice === "string") return isSeatId(choice) ? choice : undefined;
  return identifySeat(choice);
}

function resolveRoleDefaultsInternal(
  customOverrides: unknown,
  baseDefaults: typeof ROLE_DEFAULTS,
  requireCrossFamilyReviewer: boolean,
): { ok: boolean; value?: RoleDefaults; error?: string } {
  if (!customOverrides || typeof customOverrides !== "object" || Array.isArray(customOverrides)) {
    return { ok: false, error: "role overrides must be an object" };
  }
  const overrides = customOverrides as RoleDefaultsOverrides;
  const allowedOverrideKeys = new Set(["leader", "worker", "advisor", "reviewer", "leaderSeat", "workerSeat", "advisorSeat", "reviewerSeat", "paidRun", "paidCallAllowance"]);
  if (Object.keys(overrides).some((key) => !allowedOverrideKeys.has(key))) return { ok: false, error: "role overrides contain an unsupported field" };
  for (const role of ["leader", "worker", "advisor", "reviewer"] as const) {
    if (Object.prototype.hasOwnProperty.call(overrides, role) && Object.prototype.hasOwnProperty.call(overrides, `${role}Seat`)) {
      return { ok: false, error: `${role} override must use only one seat field` };
    }
  }
  const paidRun = Object.prototype.hasOwnProperty.call(overrides, "paidRun") ? overrides.paidRun : baseDefaults.paidRun;
  const paidCallAllowance = Object.prototype.hasOwnProperty.call(overrides, "paidCallAllowance") ? overrides.paidCallAllowance : baseDefaults.paidCallAllowance;
  if (typeof paidRun !== "boolean") return { ok: false, error: "paidRun must be boolean" };
  if (!Number.isInteger(paidCallAllowance) || paidCallAllowance < 0) return { ok: false, error: "paidCallAllowance must be a non-negative integer" };
  if (paidRun === false && paidCallAllowance !== 0) return { ok: false, error: "paidCallAllowance must be zero when paidRun is false" };
  if (paidRun === true && paidCallAllowance < 1) return { ok: false, error: "paidRun requires an explicit bounded paidCallAllowance" };

  const leaderChoice = Object.prototype.hasOwnProperty.call(overrides, "leader") ? overrides.leader : overrides.leaderSeat;
  const workerChoice = Object.prototype.hasOwnProperty.call(overrides, "worker") ? overrides.worker : overrides.workerSeat;
  const advisorChoice = Object.prototype.hasOwnProperty.call(overrides, "advisor") ? overrides.advisor : overrides.advisorSeat;
  const reviewerChoice = Object.prototype.hasOwnProperty.call(overrides, "reviewer") ? overrides.reviewer : overrides.reviewerSeat;
  const leaderSeat = roleSeatId(leaderChoice) ?? (leaderChoice === undefined ? baseDefaults.leader : undefined);
  const workerSeat = roleSeatId(workerChoice) ?? (workerChoice === undefined ? baseDefaults.worker : undefined);
  const advisorSeat = roleSeatId(advisorChoice) ?? (advisorChoice === undefined ? baseDefaults.advisor : undefined);
  if (leaderSeat === undefined || !LEADER_ORDER.includes(leaderSeat) || (isApiSeat(leaderSeat) && !paidRun)) {
    return { ok: false, error: "leader override is not an allowed paid-enabled leader seat/model selection" };
  }
  if (workerSeat === undefined || !WORKER_PRIORITY.includes(workerSeat) || (isApiSeat(workerSeat) && !paidRun)) {
    return { ok: false, error: "worker override is not an allowed paid-enabled worker seat/model selection" };
  }
  if (advisorSeat === undefined || !baseDefaults.allowedAdvisorSeats.includes(advisorSeat) || (isApiSeat(advisorSeat) && !paidRun)) {
    return { ok: false, error: "advisor override is not an allowed paid-enabled advisor seat/model selection" };
  }

  const defaultReviewer = SEATS[baseDefaults.reviewer].model !== SEATS[leaderSeat].model
    ? baseDefaults.reviewer
    : SEAT_IDS.find((seat) => SEATS[seat].model !== SEATS[leaderSeat].model && (!isApiSeat(seat) || paidRun));
  const reviewerSeat = roleSeatId(reviewerChoice) ?? (reviewerChoice === undefined ? defaultReviewer : undefined);
  if (reviewerSeat === undefined || (isApiSeat(reviewerSeat) && !paidRun)) {
    return { ok: false, error: "reviewer override is not an allowed paid-enabled model selection" };
  }
  const reviewerCheck = reviewerAllowed(reviewerSeat, leaderSeat);
  if (!reviewerCheck.ok) return { ok: false, error: reviewerCheck.error };
  if (requireCrossFamilyReviewer && SEATS[reviewerSeat].family === SEATS[leaderSeat].family) {
    return { ok: false, error: "single-leader topology requires a cross-family reviewer seat" };
  }
  if (reviewerChoice !== undefined && !isSeatId(reviewerSeat)) {
    return { ok: false, error: "reviewer model/effort/options are not one of the allowed execution seats" };
  }
  return { ok: true, value: { leaderSeat, workerSeat, advisorSeat, reviewerSeat, paidRun, paidCallAllowance } };
}

export function resolveRoleDefaults(
  customOverrides: unknown = {},
): { ok: boolean; value?: RoleDefaults; error?: string } {
  return resolveRoleDefaultsInternal(customOverrides, ROLE_DEFAULTS, false);
}

/** Single-leader subagent tree defaults: Leader=neonHigh, Advisor=solXhigh, Worker=lunaMax, Reviewer=deepseekFlashHigh. */
export function resolveSingleLeaderRoleDefaults(
  customOverrides: unknown = {},
): { ok: boolean; value?: RoleDefaults; error?: string } {
  return resolveRoleDefaultsInternal(customOverrides, SINGLE_LEADER_ROLE_DEFAULTS, true);
}

export function seatById(id: string): Seat | undefined {
  return (SEATS as Record<string, Seat>)[id];
}

export function isSeatId(value: unknown): value is SeatId {
  return typeof value === "string" && Object.prototype.hasOwnProperty.call(SEATS, value);
}

export function modelSelectionFor(id: SeatId): { instanceId: string; model: string; options: ModelOption[] } {
  const seat = SEATS[id];
  return { instanceId: seat.instanceId, model: seat.model, options: seat.options.map((o) => ({ ...o })) };
}

function normalizeOptions(options: ModelSelection["options"]): ModelOption[] | undefined {
  if (options === undefined) return [];
  if (Array.isArray(options)) {
    const seen = new Set<string>();
    const normalized: ModelOption[] = [];
    for (const option of options) {
      if (!option || typeof option.id !== "string" || typeof option.value !== "string") return undefined;
      if (seen.has(option.id)) return undefined;
      seen.add(option.id);
      normalized.push({ id: option.id, value: option.value });
    }
    return normalized;
  }
  if (typeof options === "object" && options !== null) {
    const normalized: ModelOption[] = [];
    for (const [id, value] of Object.entries(options)) {
      if (typeof value !== "string") return undefined;
      normalized.push({ id, value });
    }
    return normalized;
  }
  return undefined;
}

function sameOptions(a: ModelOption[], b: ModelOption[]): boolean {
  if (a.length !== b.length) return false;
  const left = [...a].sort((x, y) => x.id.localeCompare(y.id));
  const right = [...b].sort((x, y) => x.id.localeCompare(y.id));
  return left.every((option, index) => option.id === right[index].id && option.value === right[index].value);
}

function requiredOptionsMatch(seat: Seat, options: ModelOption[]): boolean {
  const required = seat.options.every((option) => options.some((given) => given.id === option.id && given.value === option.value));
  if (!required) return false;
  const allowedIds = new Set(seat.options.map((option) => option.id));
  if (seat.billingPool === "api") allowedIds.add("serviceTier");
  if (!options.every((option) => allowedIds.has(option.id))) return false;
  return options.filter((option) => option.id === "serviceTier").every((option) => option.value === "default");
}

export function identifySeat(selection: ModelSelection): SeatId | undefined {
  if (!selection || typeof selection.instanceId !== "string" || typeof selection.model !== "string") return undefined;
  const options = normalizeOptions(selection.options);
  if (options === undefined) return undefined;
  for (const id of SEAT_IDS) {
    const seat = SEATS[id];
    if (seat.instanceId === selection.instanceId && seat.model === selection.model && requiredOptionsMatch(seat, options)) {
      return id;
    }
  }
  return undefined;
}

export function isApiSeat(seatId: string): boolean {
  const seat = seatById(seatId);
  return seat !== undefined && seat.billingPool === "api";
}

export function billingPoolOf(seatId: string): BillingPool | undefined {
  return seatById(seatId)?.billingPool;
}

export function paidCallAllowed(input: {
  seatId: string;
  paidRunEnabled: boolean;
  allowance?: number | null;
  used?: number | null;
}): { ok: boolean; paid: boolean; remaining?: number; error?: string } {
  const seat = seatById(input.seatId);
  if (seat === undefined) return { ok: false, paid: false, error: "seat is not allowed" };
  if (seat.billingPool !== "api") return { ok: true, paid: false, remaining: 0 };
  if (input.paidRunEnabled !== true) return { ok: false, paid: true, error: "paid run is not enabled; no API-billed launch" };
  if (!Number.isInteger(input.allowance) || (input.allowance as number) < 1) {
    return { ok: false, paid: true, error: "no bounded paid call allowance; paid launch denied" };
  }
  const used = input.used ?? 0;
  if (!Number.isInteger(used) || used < 0) return { ok: false, paid: true, error: "paid usage counter is invalid" };
  if (used >= (input.allowance as number)) return { ok: false, paid: true, error: "paid call allowance exhausted" };
  return { ok: true, paid: true, remaining: (input.allowance as number) - used };
}

export function verifySeatSelection(selection: unknown): VerificationResult {
  if (!selection || typeof selection !== "object") return { ok: false, error: "model selection is missing" };
  const seatId = identifySeat(selection as ModelSelection);
  if (seatId === undefined) return { ok: false, error: "provider/model/options are not one of the allowed execution seats" };
  return { ok: true, seatId };
}

export function verifyThreadEvent(
  event: unknown,
  expected: { seatId?: SeatId; threadId?: string; worktree?: string },
): VerificationResult {
  if (!event || typeof event !== "object") return { ok: false, error: "verification event is missing" };
  const value = event as VerificationEvent;
  if (typeof value.threadId !== "string" || value.threadId.trim() === "") return { ok: false, error: "threadId is missing" };
  if (typeof value.worktree !== "string" || !value.worktree.startsWith("/")) return { ok: false, error: "absolute worktree is missing" };
  if (typeof value.checkedAt !== "string" || Number.isNaN(Date.parse(value.checkedAt))) {
    return { ok: false, error: "checkedAt must be an ISO timestamp" };
  }
  if (typeof value.source !== "string" || value.source.trim() === "") return { ok: false, error: "verification source is missing" };
  const model = verifySeatSelection(value.modelSelection);
  if (!model.ok) return model;
  if (expected.threadId !== undefined && value.threadId !== expected.threadId) {
    return { ok: false, error: `thread changed: ${value.threadId} != ${expected.threadId}` };
  }
  if (expected.worktree !== undefined && value.worktree !== expected.worktree) {
    return { ok: false, error: `worktree changed: ${value.worktree} != ${expected.worktree}` };
  }
  if (expected.seatId !== undefined && model.seatId !== expected.seatId) {
    return { ok: false, error: `seat changed: ${model.seatId} != ${expected.seatId}` };
  }
  return model;
}

export function workerOrder(available: readonly string[], options: { paidRunEnabled?: boolean } = {}): SeatId[] {
  const set = new Set(available);
  return WORKER_PRIORITY.filter((id) => set.has(id) && (id !== "lunaApiMax" || options.paidRunEnabled === true));
}

export function workerMigration(
  failedSeat: string,
  available: readonly string[],
  options: { paidRunEnabled?: boolean } = {},
): { action: "switch" | "park"; seatId?: SeatId; reason?: string } {
  const candidates = workerOrder(available, options).filter((id) => id !== failedSeat);
  if (candidates.length === 0) return { action: "park", reason: "no allowed worker seat is available; park durable wait" };
  return { action: "switch", seatId: candidates[0] };
}

export function leaderOrder(options: { paidRunEnabled?: boolean } = {}): SeatId[] {
  return LEADER_ORDER.filter((id) => id !== "solApiXhigh" || options.paidRunEnabled === true);
}

export function quotaDecision(failure: QuotaFailure): QuotaDecision {
  if (failure.kind !== "quota") return { action: "hold", reason: "normal failure: hold for evidence, do not migrate" };
  if (failure.allUnavailable === true) return { action: "park", reason: "all allowed seats unavailable; park durable wait" };
  if (failure.resetKnown !== true || failure.resetHours === undefined || failure.resetHours === null) {
    return { action: "await-signal", reason: "reset time unknown; do not guess, await external signal" };
  }
  if (!Number.isFinite(failure.resetHours) || failure.resetHours < 0) {
    return { action: "await-signal", reason: "reset hours invalid; await external signal" };
  }
  if (failure.resetHours <= 5) {
    return { action: "durable-sleep", seconds: Math.round(failure.resetHours * 3600) };
  }
  return { action: "switch-model", reason: "over 5h: weekly-limit routing heuristic, not a quota classification" };
}

export function leaderReplacement(currentLeader: SeatId, options: { paidRunEnabled?: boolean } = {}): SeatId | undefined {
  return leaderOrder(options).find((id) => id !== currentLeader);
}

export function leaderQuotaDecision(
  currentLeader: SeatId,
  failure: QuotaFailure,
  options: { paidRunEnabled?: boolean } = {},
): QuotaDecision & { replacement?: SeatId } {
  const decision = quotaDecision(failure);
  if (decision.action === "switch-model") {
    const replacement = leaderReplacement(currentLeader, options);
    if (replacement === undefined) return { action: "park", reason: "no allowed leader replacement; park durable wait" };
    return { ...decision, replacement };
  }
  return decision;
}

export function advisorPlan(input: {
  solWeeklyBlocked: boolean;
  neonAvailable: boolean;
  leaderSeat: SeatId;
  apiSolAvailable?: boolean;
  paidRunEnabled?: boolean;
}): { action: "use" | "park"; seatId?: SeatId; fallbackUsed?: boolean; apiFallback?: boolean; independent?: boolean; reason?: string } {
  const leader = SEATS[input.leaderSeat];
  if (!input.solWeeklyBlocked) {
    return {
      action: "use",
      seatId: ADVISOR,
      fallbackUsed: false,
      apiFallback: false,
      independent: SEATS[ADVISOR].model !== leader.model,
    };
  }
  if (input.paidRunEnabled === true && input.apiSolAvailable === true) {
    return {
      action: "use",
      seatId: ADVISOR_API,
      fallbackUsed: true,
      apiFallback: true,
      independent: SEATS[ADVISOR_API].model !== leader.model,
    };
  }
  if (input.neonAvailable) {
    return {
      action: "use",
      seatId: ADVISOR_FALLBACK,
      fallbackUsed: true,
      apiFallback: false,
      independent: SEATS[ADVISOR_FALLBACK].model !== leader.model,
    };
  }
  return { action: "park", reason: "advisor subscription Sol weekly-blocked, paid API not enabled/available, and Neon unavailable; park durable wait" };
}

export function reviewerAllowed(reviewerSeat: string, leaderSeat: string): { ok: boolean; error?: string } {
  const reviewer = seatById(reviewerSeat);
  const leader = seatById(leaderSeat);
  if (reviewer === undefined || leader === undefined) return { ok: false, error: "reviewer or leader is not an allowed seat" };
  if (reviewer.model === leader.model) return { ok: false, error: "reviewer model must differ from the current leader model" };
  return { ok: true };
}

export interface WorkerPlan {
  seat: SeatId;
  threadId: string;
  worktree: string;
  brief: string;
}

export interface RoundPlan {
  leaderSeat: SeatId;
  workers: WorkerPlan[];
  concurrency: number;
  reviewSeat: SeatId;
}

export interface ContextWorktrees {
  leader?: string;
  advisor?: string;
  reviewer?: string;
  leaderWorktree?: string;
  advisorWorktree?: string;
  reviewerWorktree?: string;
}

export function canonicalWorktree(worktree: string): string {
  const segments: string[] = [];
  for (const segment of worktree.replace(/\\/g, "/").split("/")) {
    if (segment === "" || segment === ".") continue;
    if (segment === "..") {
      if (segments.length > 0) segments.pop();
      else segments.push("..");
    } else {
      segments.push(segment);
    }
  }
  return `/${segments.join("/")}` || "/";
}

export function validateRoundPlan(
  plan: unknown,
  availableSeats: readonly string[],
  options: { paidRunEnabled?: boolean; contextWorktrees?: ContextWorktrees } = {},
  contextWorktrees?: ContextWorktrees,
): { ok: boolean; value?: RoundPlan; error?: string } {
  if (!plan || typeof plan !== "object") return { ok: false, error: "round plan is missing" };
  const candidate = plan as Partial<RoundPlan>;
  if (!isSeatId(candidate.leaderSeat) || !leaderOrder(options).includes(candidate.leaderSeat)) {
    return { ok: false, error: "leaderSeat must be neonHigh, solXhigh, or paid-enabled solApiXhigh" };
  }
  if (!isSeatId(candidate.reviewSeat) || !availableSeats.includes(candidate.reviewSeat)) {
    return { ok: false, error: "reviewSeat is not an available allowed seat" };
  }
  if (isApiSeat(candidate.reviewSeat) && options.paidRunEnabled !== true) {
    return { ok: false, error: "reviewSeat requires a paid-enabled run with a bounded allowance" };
  }
  const review = reviewerAllowed(candidate.reviewSeat, candidate.leaderSeat);
  if (!review.ok) return { ok: false, error: review.error };
  if (!Array.isArray(candidate.workers) || candidate.workers.length < 1) {
    return { ok: false, error: "workers must contain at least one independent slice" };
  }
  const threads = new Set<string>();
  const worktrees = new Set<string>();
  const workers: WorkerPlan[] = [];
  const contexts = contextWorktrees ?? options.contextWorktrees;
  const protectedWorktrees = [
    contexts?.leader ?? contexts?.leaderWorktree,
    contexts?.advisor ?? contexts?.advisorWorktree,
    contexts?.reviewer ?? contexts?.reviewerWorktree,
  ].filter((worktree): worktree is string => worktree !== undefined);
  for (const worktree of protectedWorktrees) {
    if (typeof worktree !== "string" || !worktree.startsWith("/")) return { ok: false, error: "context worktrees must be absolute" };
  }
  const canonicalProtected = new Set(protectedWorktrees.map(canonicalWorktree));
  for (const worker of candidate.workers) {
    if (!worker || !isSeatId(worker.seat) || !workerOrder(availableSeats, options).includes(worker.seat)) {
      return { ok: false, error: "worker seat is not an allowed/available worker seat for this run" };
    }
    if (!availableSeats.includes(worker.seat)) return { ok: false, error: `worker seat ${worker.seat} is unavailable` };
    if (typeof worker.threadId !== "string" || worker.threadId.trim() === "") return { ok: false, error: "worker threadId is missing" };
    if (threads.has(worker.threadId)) return { ok: false, error: "a worker thread may appear only once per round" };
    if (typeof worker.worktree !== "string" || !worker.worktree.startsWith("/")) return { ok: false, error: "worker worktree must be absolute" };
    const canonical = canonicalWorktree(worker.worktree);
    if (worktrees.has(canonical)) return { ok: false, error: "worker worktree paths must be unique after canonicalization" };
    if (canonicalProtected.has(canonical)) return { ok: false, error: "worker worktree collides with a leader, advisor, or reviewer worktree" };
    if (typeof worker.brief !== "string" || worker.brief.trim() === "") return { ok: false, error: "worker brief is missing" };
    threads.add(worker.threadId);
    worktrees.add(canonical);
    workers.push({ seat: worker.seat, threadId: worker.threadId, worktree: worker.worktree, brief: worker.brief });
  }
  const concurrency = candidate.concurrency;
  if (!Number.isInteger(concurrency) || concurrency! < 1 || concurrency! > workers.length) {
    return { ok: false, error: "concurrency must be a whole number between 1 and the worker count" };
  }
  return {
    ok: true,
    value: { leaderSeat: candidate.leaderSeat, workers, concurrency: concurrency!, reviewSeat: candidate.reviewSeat },
  };
}

export function mayPush(input: {
  issueState: string;
  issueCloseAuthorized: boolean;
  reviewsComplete: boolean;
  writesIntegrated: boolean;
  repoClean: boolean;
  ancestryOk: boolean;
  pushCount: number;
  commitSha: string;
}): { ok: boolean; error?: string; force?: boolean } {
  if (!/^[0-9a-f]{40}$/.test(input.commitSha)) return { ok: false, error: "commit SHA must be a full 40-hex id" };
  if (input.issueState !== "closed") return { ok: false, error: "issue is not actually closed" };
  if (!input.issueCloseAuthorized) return { ok: false, error: "issue closure lacks explicit authorization" };
  if (!input.reviewsComplete) return { ok: false, error: "review loop is not complete" };
  if (!input.writesIntegrated) return { ok: false, error: "worker writes are not integrated" };
  if (!input.repoClean) return { ok: false, error: "working tree is not clean" };
  if (!input.ancestryOk) return { ok: false, error: "commit ancestry check failed" };
  if (input.pushCount !== 0) return { ok: false, error: "final push already performed; do not duplicate" };
  return { ok: true, force: false };
}

export function idempotencyKey(parts: readonly (string | number)[]): string {
  return parts
    .map((part) => String(part))
    .map((part) => part.replace(/[^A-Za-z0-9._:-]+/g, "-").replace(/^-+|-+$/g, ""))
    .filter((part) => part !== "")
    .join("/");
}

export function retryBudget(attempt: number): { allow: boolean; note: string } {
  if (attempt < 0) return { allow: false, note: "attempt must be non-negative" };
  if (attempt === 0) return { allow: true, note: "one application retry allowed; T3 engine built-in retry remains" };
  return { allow: false, note: "bounded retries exhausted; park or hand off" };
}
