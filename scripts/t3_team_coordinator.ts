#!/usr/bin/env node
// Local durable coordinator for betabattery-team-v242 and betabattery-team-v25.
// Drives verified thread checks, quota preflight checks, real git+test worker
// evidence, isolated git integration + tests, and bounded recovery without
// relying on the user's main session. Never fabricates Git, test, or quota evidence.

import { createHash, randomUUID } from "node:crypto";
import { execFileSync, spawnSync } from "node:child_process";
import {
  closeSync,
  existsSync,
  mkdirSync,
  openSync,
  readFileSync,
  realpathSync,
  renameSync,
  appendFileSync,
  statSync,
  unlinkSync,
  writeFileSync,
} from "node:fs";
import { hostname } from "node:os";
import { dirname, join, resolve } from "node:path";
import {
  buildIntegrationSignal,
  buildRepoVerifiedSignal,
  buildWorkerEvidenceSignal,
  acquireFencedLease,
  applyOrderedCoordinatorEvent,
  buildEventLogEntry,
  canonicalSignalId,
  classifyWaitGate,
  computeLatencyStats,
  createInitialOutbox,
  createInitialCheckpoint,
  createOutboxIntent,
  evaluateFailureInspectionGate,
  evaluatePreflightGate,
  evaluateRecoveryGate,
  evaluateSlurmSubmissionGate,
  evaluateSlurmTerminalGate,
  evaluateVerifyGate,
  findActiveWaitingSteps,
  hasSentForWait,
  hasSentSignal,
  isLeaseValid,
  isWaitCompleted,
  markIntentAcked,
  markIntentSent,
  receiptStoreKey,
  recordSentSignal,
  replayPendingIntents,
  renewFencedLease,
  resolveExpectedTargetForGate,
  validateBoundThreadReceipt,
  validateBoundThreadReceiptV25,
  validateApprovalEscalation,
  type CoordinatorOutbox,
  type CoordinatorCheckpoint,
  type CoordinatorStateSnapshot,
  type EventLogEntry,
  type LeaseState,
  type OutboxIntent,
  type GitWorkerObservation,
  type LiveThreadInfo,
  type T3RunShowSnapshot,
  type VerifiedThreadReceipt,
} from "../workflows/coordinator-core.ts";
import {
  ensureBoundReceiptWithLedger,
  hasAcpMcpBridgeEnv,
} from "./t3_receipt_bridge.ts";
import { parsePaidState, workflowNamespace } from "../workflows/team-runtime.ts";
import { billingPoolOf, SEATS } from "../workflows/model-policy.ts";
import type { QuotaEvidence } from "../workflows/quota-evidence.ts";
import type { VerifiedWorkerTest } from "../workflows/team-loop.ts";
import {
  parseSacctmgrOutput,
  parseSacctOutput,
  parseSinfoOutput,
  parseSqueueOutput,
  reconcileUncertainSubmission,
  slurmPollAllowed,
  type SlurmSubmissionRecord,
  type SlurmSubmissionRequest,
} from "../workflows/slurm-bridge.ts";

interface CoordinatorConfig {
  integrationWorktree?: string;
  mainWorktree?: string;
  workerVerifyCommands?: string[][];
  integrationVerifyCommands?: string[][];
  threadReceipts?: VerifiedThreadReceipt[];
  quotaEvidence?: QuotaEvidence[];
  smokeThreadFixtures?: Record<string, LiveThreadInfo>;
  paidRunEnabled?: boolean;
  paidCallAllowance?: number;
  maxFreshMinutes?: number;
  slurmBinDir?: string;
  slurmPollSeconds?: number;
  artifactCompletionSuffix?: string;
  approvalReceipts?: Record<string, unknown>;
}

interface CliArgs {
  runId: string;
  stateDir: string;
  configPath?: string;
  once: boolean;
  watch: boolean;
  pollMs: number;
  slurmPollSeconds: number;
  benchmarkSummary: boolean;
  versionCheck: boolean;
  maxCycles?: number;
  t3Bin: string;
  acpBin?: string;
  noAcpBridge: boolean;
  baseDir?: string;
  allowSmokeFixtures: boolean;
  json: boolean;
}

function parseArgs(argv: string[]): CliArgs {
  let runId = "";
  let stateDir = "";
  let configPath: string | undefined;
  let once = false;
  let watch = false;
  let pollMs = 1000;
  let slurmPollSeconds = 600;
  let benchmarkSummary = false;
  let versionCheck = false;
  let maxCycles: number | undefined;
  let t3Bin = process.env.T3_BIN || "t3";
  let acpBin: string | undefined;
  let noAcpBridge = false;
  let baseDir: string | undefined;
  let allowSmokeFixtures = false;
  let json = false;

  for (let i = 0; i < argv.length; i++) {
    const arg = argv[i];
    if (arg === "--run" && argv[i + 1]) runId = argv[++i];
    else if (arg.startsWith("--run=")) runId = arg.slice("--run=".length);
    else if (arg === "--state-dir" && argv[i + 1]) stateDir = argv[++i];
    else if (arg.startsWith("--state-dir=")) stateDir = arg.slice("--state-dir=".length);
    else if (arg === "--config" && argv[i + 1]) configPath = argv[++i];
    else if (arg.startsWith("--config=")) configPath = arg.slice("--config=".length);
    else if (arg === "--once") once = true;
    else if (arg === "--watch") watch = true;
    else if (arg === "--poll-ms" && argv[i + 1]) pollMs = Number(argv[++i]);
    else if (arg.startsWith("--poll-ms=")) pollMs = Number(arg.slice("--poll-ms=".length));
    else if (arg === "--slurm-poll-seconds" && argv[i + 1]) slurmPollSeconds = Number(argv[++i]);
    else if (arg.startsWith("--slurm-poll-seconds=")) slurmPollSeconds = Number(arg.slice("--slurm-poll-seconds=".length));
    else if (arg === "--benchmark-summary") benchmarkSummary = true;
    else if (arg === "--version-check") versionCheck = true;
    else if (arg === "--max-cycles" && argv[i + 1]) maxCycles = Number(argv[++i]);
    else if (arg.startsWith("--max-cycles=")) maxCycles = Number(arg.slice("--max-cycles=".length));
    else if (arg === "--t3-bin" && argv[i + 1]) t3Bin = argv[++i];
    else if (arg.startsWith("--t3-bin=")) t3Bin = arg.slice("--t3-bin=".length);
    else if (arg === "--acp-bin" && argv[i + 1]) acpBin = argv[++i];
    else if (arg.startsWith("--acp-bin=")) acpBin = arg.slice("--acp-bin=".length);
    else if (arg === "--no-acp-bridge") noAcpBridge = true;
    else if (arg === "--base-dir" && argv[i + 1]) baseDir = argv[++i];
    else if (arg.startsWith("--base-dir=")) baseDir = arg.slice("--base-dir=".length);
    else if (arg === "--allow-smoke-fixtures") allowSmokeFixtures = true;
    else if (arg === "--json") json = true;
    else if (arg === "--help" || arg === "-h") {
      console.log([
        "Usage: node scripts/t3_team_coordinator.ts --run <runId> [--once | --watch] [options]",
        "Options:",
        "  --state-dir <dir>         Checkpoint & lock directory",
        "  --config <json>           Coordinator verification & worktree config",
        "  --once                    Process currently reachable gates and exit",
        "  --watch                   Poll until terminal or hold state",
        "  --poll-ms <ms>            Poll interval in --watch mode (default 1000)",
        "  --slurm-poll-seconds <s>  Minimum Slurm accounting poll interval (default 600)",
        "  --version-check           Validate the run's workflow name and exit",
        "  --benchmark-summary      Print ACK latency and timeout summary",
        "  --max-cycles <n>          Maximum poll iterations in --watch mode",
        "  --t3-bin <path>           Override t3 CLI binary (testing)",
        "  --acp-bin <path>          Override ACP-MCP binary for receipt bridge (testing)",
        "  --no-acp-bridge           Disable automatic on-demand ACP-MCP receipt refresh",
        "  --base-dir <path>         Forward --base-dir to t3 CLI",
        "  --allow-smoke-fixtures    Allow smokeThreadFixtures ONLY when run mode is smoke",
        "  --json                    Print JSON summary",
      ].join("\n"));
      process.exit(0);
    } else {
      throw new Error(`Unknown argument: ${arg}`);
    }
  }
  if (!/^[A-Za-z0-9._:-]+$/.test(runId)) {
    throw new Error("--run <runId> is required and must be safe");
  }
  if (!once && !watch) once = true;
  if (!stateDir) {
    const t3Home = process.env.T3CODE_HOME || process.env.T3_HOME || join(process.env.HOME || ".", ".t3");
    stateDir = join(t3Home, "caches", "betabattery-coordinator");
  }
  if (!Number.isFinite(pollMs) || pollMs < 1) throw new Error("--poll-ms must be a positive integer");
  if (!Number.isInteger(slurmPollSeconds) || slurmPollSeconds < 0) throw new Error("--slurm-poll-seconds must be a non-negative integer");
  return {
    runId, stateDir: resolve(stateDir), configPath, once, watch, pollMs, slurmPollSeconds, benchmarkSummary, versionCheck, maxCycles,
    t3Bin, acpBin, noAcpBridge, baseDir, allowSmokeFixtures, json,
  };
}

function sha256Hex(value: unknown): string {
  return createHash("sha256").update(JSON.stringify(value), "utf8").digest("hex");
}

function isPidAlive(pid: number): boolean {
  if (!Number.isInteger(pid) || pid <= 0) return false;
  try {
    process.kill(pid, 0);
    return true;
  } catch (error) {
    const code = (error as { code?: string }).code;
    return code === "EPERM";
  }
}

function acquireLock(lockPath: string, runId: string): () => void {
  const payload = JSON.stringify({ pid: process.pid, host: hostname(), runId, acquiredAt: new Date().toISOString() });
  for (let attempt = 0; attempt < 2; attempt++) {
    try {
      const fd = openSync(lockPath, "wx");
      try {
        writeFileSync(fd, payload, "utf8");
      } finally {
        closeSync(fd);
      }
      return () => {
        try {
          unlinkSync(lockPath);
        } catch {
          // ignore
        }
      };
    } catch (error) {
      const code = (error as { code?: string }).code;
      if (code !== "EEXIST") throw error;
      let existingPid = -1;
      try {
        const raw = JSON.parse(readFileSync(lockPath, "utf8")) as { pid?: number };
        existingPid = typeof raw.pid === "number" ? raw.pid : -1;
      } catch {
        existingPid = -1;
      }
      if (existingPid !== process.pid && isPidAlive(existingPid)) {
        throw new Error(`Coordinator lock held by active PID ${existingPid} for run ${runId}`);
      }
      // Stale lock from dead process
      try {
        unlinkSync(lockPath);
      } catch {
        // ignore
      }
    }
  }
  throw new Error(`Failed to acquire coordinator lock for run ${runId}`);
}

function loadCheckpoint(checkpointPath: string, runId: string, workflowName: string): CoordinatorCheckpoint {
  if (!existsSync(checkpointPath)) {
    return createInitialCheckpoint({
      runId,
      workflow: workflowName,
      controllerId: `coordinator:${hostname()}:${process.pid}`,
      nowIso: new Date().toISOString(),
    });
  }
  const parsed = JSON.parse(readFileSync(checkpointPath, "utf8")) as CoordinatorCheckpoint;
  if (parsed.runId !== runId) {
    throw new Error(`Checkpoint runId mismatch: ${parsed.runId} != ${runId}`);
  }
  return parsed;
}

function saveCheckpoint(checkpointPath: string, checkpoint: CoordinatorCheckpoint): void {
  const tmpPath = `${checkpointPath}.tmp.${process.pid}`;
  writeFileSync(tmpPath, JSON.stringify(checkpoint, null, 2) + "\n", "utf8");
  renameSync(tmpPath, checkpointPath);
}

function writeJsonAtomic(path: string, value: unknown): void {
  const tmpPath = `${path}.tmp.${process.pid}`;
  writeFileSync(tmpPath, JSON.stringify(value, null, 2) + "\n", "utf8");
  renameSync(tmpPath, path);
}

function outboxPathFor(checkpointPath: string, runId: string): string {
  return join(dirname(checkpointPath), `${runId}.outbox.json`);
}

function loadOutbox(path: string, runId: string): CoordinatorOutbox {
  if (!existsSync(path)) return createInitialOutbox(runId, new Date().toISOString());
  const parsed = JSON.parse(readFileSync(path, "utf8")) as CoordinatorOutbox;
  if (parsed.version !== 1 || parsed.runId !== runId || !parsed.intents || typeof parsed.intents !== "object") {
    throw new Error(`invalid durable outbox for run ${runId}`);
  }
  return parsed;
}

function saveOutbox(path: string, outbox: CoordinatorOutbox): void {
  writeJsonAtomic(path, outbox);
}

function eventLogPathFor(checkpointPath: string, runId: string): string {
  return join(dirname(checkpointPath), `${runId}.events.ndjson`);
}

function appendCoordinatorEvent(checkpointPath: string, runId: string, entry: Omit<EventLogEntry, "runId" | "leaseEpoch">, leaseEpoch: number): void {
  const normalized = buildEventLogEntry({ ...entry, runId, leaseEpoch });
  appendFileSync(eventLogPathFor(checkpointPath, runId), `${JSON.stringify(normalized)}\n`, "utf8");
}

function readCoordinatorEvents(checkpointPath: string, runId: string): EventLogEntry[] {
  const path = eventLogPathFor(checkpointPath, runId);
  if (!existsSync(path)) return [];
  const out: EventLogEntry[] = [];
  for (const line of readFileSync(path, "utf8").split("\n")) {
    if (!line.trim()) continue;
    try {
      const value = JSON.parse(line) as EventLogEntry;
      if (value.runId === runId && typeof value.event === "string") out.push(value);
    } catch {
      // An incomplete final append is ignored; earlier newline-terminated entries remain authoritative.
    }
  }
  return out;
}

function benchmarkSummary(checkpointPath: string, runId: string): Record<string, unknown> {
  const events = readCoordinatorEvents(checkpointPath, runId);
  const latencies = events.map((event) => event.ackLatencyMs).filter((value): value is number => typeof value === "number");
  return {
    ...computeLatencyStats(latencies),
    ackedCount: latencies.length,
    timeouts: events.filter((event) => event.event === "timeout").length,
    missed: events.filter((event) => event.event === "missed").length,
  };
}

let activeLease: LeaseState | undefined;
let activeLeasePath: string | undefined;
let activeContractDigest: string | undefined;

function readLease(path: string): LeaseState | undefined {
  if (!existsSync(path)) return undefined;
  try { return JSON.parse(readFileSync(path, "utf8")) as LeaseState; } catch { return undefined; }
}

function acquireRunLease(stateDir: string, runId: string): { state: LeaseState; renew: () => LeaseState; release: () => void } {
  const path = join(stateDir, `${runId}.lease.json`);
  const owner = `${hostname()}:${process.pid}:${randomUUID()}`;
  const nowIso = new Date().toISOString();
  const result = acquireFencedLease(readLease(path), { leaseOwner: owner, nowIso, ttlMs: 300_000 });
  if (!result.ok) throw new Error(`Coordinator fenced lease unavailable: ${result.error}`);
  let current = result.state;
  writeJsonAtomic(path, current);
  activeLease = current;
  activeLeasePath = path;
  return {
    state: current,
    renew: () => {
      const onDisk = readLease(path);
      if (!isLeaseValid(onDisk, { leaseOwner: current.leaseOwner, leaseEpoch: current.leaseEpoch, nowIso: new Date().toISOString() })) {
        throw new Error("Coordinator lease fencing token lost or lease expired");
      }
      const renewed = renewFencedLease(onDisk!, { leaseOwner: current.leaseOwner, leaseEpoch: current.leaseEpoch, nowIso: new Date().toISOString(), ttlMs: 300_000 });
      if (!renewed.ok) throw new Error(`Coordinator lease renewal failed: ${renewed.error}`);
      current = renewed.state;
      activeLease = current;
      writeJsonAtomic(path, current);
      return current;
    },
    release: () => {
      const onDisk = readLease(path);
      if (onDisk && onDisk.leaseOwner === current.leaseOwner && onDisk.leaseEpoch === current.leaseEpoch) {
        const released = { ...onDisk, heartbeatAt: new Date().toISOString(), leaseExpiresAt: new Date().toISOString() };
        writeJsonAtomic(path, released);
      }
      activeLease = undefined;
      activeLeasePath = undefined;
    },
  };
}

function assertCurrentLease(): number {
  if (!activeLease || !activeLeasePath || !isLeaseValid(readLease(activeLeasePath), {
    leaseOwner: activeLease.leaseOwner,
    leaseEpoch: activeLease.leaseEpoch,
    nowIso: new Date().toISOString(),
  })) throw new Error("Coordinator lease is no longer valid; refusing state changes");
  return activeLease.leaseEpoch;
}

function renewCurrentLease(ttlMs = 300_000): number {
  const epoch = assertCurrentLease();
  const nowIso = new Date().toISOString();
  const onDisk = readLease(activeLeasePath!)!;
  const renewed = renewFencedLease(onDisk, {
    leaseOwner: activeLease!.leaseOwner,
    leaseEpoch: epoch,
    nowIso,
    ttlMs,
  });
  if (!renewed.ok) {
    throw new Error(`Coordinator lease renewal failed: ${renewed.error}`);
  }
  activeLease = renewed.state;
  writeJsonAtomic(activeLeasePath!, renewed.state);
  return epoch;
}

function runT3(args: CliArgs, subArgs: string[]): string {
  const full = [...subArgs];
  if (args.baseDir) {
    full.push("--base-dir", args.baseDir);
  }
  return execFileSync(args.t3Bin, full, { encoding: "utf8" });
}

function readRunShow(args: CliArgs): T3RunShowSnapshot {
  const out = runT3(args, ["workflow", "show", "--json", args.runId]);
  return JSON.parse(out) as T3RunShowSnapshot;
}

function readStoreEntries(args: CliArgs, workflowName: string): {
  state?: CoordinatorStateSnapshot;
  storedQuota: QuotaEvidence[];
  storedReceipts: Record<string, VerifiedThreadReceipt>;
  paidUsed: number;
  slurmRequests: Record<string, unknown>;
  contracts: Record<number, Record<string, unknown>>;
} {
  const prefix = `${workflowNamespace(workflowName)}/${args.runId}/`;
  const out = runT3(args, ["workflow", "store", "list", "--json", prefix]);
  const entries = JSON.parse(out) as { key: string; value: unknown }[];
  let state: CoordinatorStateSnapshot | undefined;
  const storedQuota: QuotaEvidence[] = [];
  const storedReceipts: Record<string, VerifiedThreadReceipt> = {};
  const slurmRequests: Record<string, unknown> = {};
  const contracts: Record<number, Record<string, unknown>> = {};
  let paidUsed = 0;

  for (const entry of entries) {
    if (entry.key === `${prefix}state` && typeof entry.value === "string") {
      state = JSON.parse(entry.value) as CoordinatorStateSnapshot;
    } else if (entry.key.startsWith(`${prefix}evidence/`) && typeof entry.value === "string") {
      try {
        const parsed = JSON.parse(entry.value) as QuotaEvidence;
        if (parsed && typeof parsed.seatId === "string" && typeof parsed.observedAt === "string") {
          storedQuota.push(parsed);
        }
      } catch {
        // ignore malformed evidence entry
      }
    } else if (entry.key.startsWith(`${prefix}receipts/verify/`) && typeof entry.value === "string") {
      try {
        const parsed = JSON.parse(entry.value) as VerifiedThreadReceipt;
        if (parsed && typeof parsed.threadId === "string" && typeof parsed.checkedAt === "string") {
          storedReceipts[entry.key] = parsed;
        }
      } catch {
        // ignore malformed receipt entry
      }
    } else if (entry.key === `${prefix}paid-state` && typeof entry.value === "string") {
      paidUsed = parsePaidState(entry.value, 0).used;
    } else if (entry.key.startsWith(`${prefix}slurm-request/`) && typeof entry.value === "string") {
      try { slurmRequests[entry.key.slice(`${prefix}slurm-request/`.length)] = JSON.parse(entry.value); } catch { /* malformed request is fail-closed when used */ }
    } else if (entry.key.startsWith(`${prefix}contract/`) && typeof entry.value === "string") {
      const roundText = entry.key.slice(`${prefix}contract/`.length);
      const round = Number(roundText);
      if (Number.isInteger(round) && round >= 0) {
        try {
          const parsed = JSON.parse(entry.value) as unknown;
          if (parsed && typeof parsed === "object" && !Array.isArray(parsed)) {
            const wrapped = parsed as { contract?: unknown };
            contracts[round] = (wrapped.contract && typeof wrapped.contract === "object" ? wrapped.contract : parsed) as Record<string, unknown>;
          }
        } catch { /* malformed frozen contract is fail-closed when used */ }
      }
    }
  }
  return { state, storedQuota, storedReceipts, paidUsed, slurmRequests, contracts };
}

function resolveThreadAndReceipt(input: {
  args: CliArgs;
  config: CoordinatorConfig;
  workflowName: string;
  runMode: string;
  round: number;
  gate: string;
  seatId: string;
  threadId: string;
  worktree: string;
  storedReceipts: Record<string, VerifiedThreadReceipt>;
  nowIso: string;
  maxFreshMinutes: number;
}): { liveThread?: LiveThreadInfo; configureReceipt?: VerifiedThreadReceipt; bridgeError?: string } {
  let liveThread = readLiveThread(input.args, input.threadId, input.config, input.runMode);
  const storeKey = receiptStoreKey(input.workflowName, input.args.runId, input.round, input.gate);
  const candidates: (VerifiedThreadReceipt | undefined)[] = [
    input.storedReceipts[storeKey],
    ...(input.config.threadReceipts ?? []).filter((r) => r.threadId === input.threadId),
  ];

  for (const candidate of candidates) {
    if (!candidate) continue;
    const validate = input.workflowName === "betabattery-team-v25"
      ? validateBoundThreadReceiptV25
      : validateBoundThreadReceipt;
    const valid = validate(candidate, {
      runId: input.args.runId,
      round: input.round,
      gate: input.gate,
      seatId: input.seatId,
      threadId: input.threadId,
      worktree: input.worktree,
      nowIso: input.nowIso,
      maxFreshMinutes: input.maxFreshMinutes,
    });
    if (valid.ok && valid.normalized) {
      return { liveThread, configureReceipt: valid.normalized };
    }
  }

  const hasSmokeOptions = Boolean(
    input.runMode === "smoke"
    && input.args.allowSmokeFixtures
    && liveThread?.modelSelection?.options !== undefined,
  );
  if (!hasSmokeOptions && !input.args.noAcpBridge && hasAcpMcpBridgeEnv({ acpNode: input.args.acpBin })) {
    const bridged = ensureBoundReceiptWithLedger({
      workflowName: input.workflowName,
      runId: input.args.runId,
      round: input.round,
      gate: input.gate,
      seatId: input.seatId,
      threadId: input.threadId,
      worktree: input.worktree,
      stateDir: input.args.stateDir,
      publishStore: false,
      nowIso: input.nowIso,
      maxFreshMinutes: input.maxFreshMinutes,
      acpOptions: {
        acpNode: input.args.acpBin,
        t3Bin: input.args.t3Bin,
        baseDir: input.args.baseDir,
        maxFreshMinutes: input.maxFreshMinutes,
      },
    });
    if (bridged.liveThread) liveThread = bridged.liveThread;
    if (bridged.ok && bridged.receipt) {
      return { liveThread, configureReceipt: bridged.receipt };
    }
    return { liveThread, bridgeError: bridged.error };
  }

  return { liveThread };
}

function readLiveThread(
  args: CliArgs,
  threadId: string,
  config: CoordinatorConfig,
  runMode: string,
): LiveThreadInfo | undefined {
  if (runMode === "smoke" && args.allowSmokeFixtures && config.smokeThreadFixtures?.[threadId]) {
    return config.smokeThreadFixtures[threadId];
  }
  try {
    const out = runT3(args, ["thread", "show", "--json", "--messages", "0", threadId]);
    const parsed = JSON.parse(out) as {
      thread?: {
        threadId?: string;
        worktreePath?: string;
        providerInstanceId?: string;
        model?: string;
        snoozed?: boolean;
        status?: string;
      };
      error?: string | null;
    };
    if (!parsed.thread || !parsed.thread.threadId) return undefined;
    return {
      threadId: parsed.thread.threadId,
      worktreePath: parsed.thread.worktreePath ?? "",
      providerInstanceId: parsed.thread.providerInstanceId ?? "",
      model: parsed.thread.model ?? "",
      snoozed: parsed.thread.snoozed === true,
      status: parsed.thread.status ?? "",
      error: parsed.error ?? null,
    };
  } catch {
    return undefined;
  }
}

function readRawThreadFailure(args: CliArgs, threadId: string): { rawThreadError: string; source: string; wrapperReason?: string } | undefined {
  try {
    const parsed = JSON.parse(runT3(args, ["thread", "show", "--json", "--messages", "20", threadId])) as {
      error?: unknown;
      thread?: { error?: unknown; [key: string]: unknown };
      messages?: unknown;
      activity?: unknown;
    };
    const strings: string[] = [];
    const collect = (value: unknown): void => {
      if (typeof value === "string") strings.push(value);
      else if (Array.isArray(value)) for (const item of value) collect(item);
      else if (value && typeof value === "object") {
        for (const [key, child] of Object.entries(value as Record<string, unknown>)) {
          if (/error|message|content|text|reason/i.test(key)) collect(child);
        }
      }
    };
    const wrapperReason = typeof parsed.error === "string" ? parsed.error : (typeof parsed.thread?.error === "string" ? parsed.thread.error : undefined);
    collect(parsed.messages);
    collect(parsed.activity);
    collect(parsed.thread);
    const rawThreadError = strings.map((item) => item.trim()).filter(Boolean).join("\n");
    if (rawThreadError) return { rawThreadError, source: "t3_thread_show:live_messages", ...(wrapperReason ? { wrapperReason } : {}) };
    if (wrapperReason) return { rawThreadError: wrapperReason, wrapperReason, source: "t3_thread_show:live_error" };
    return undefined;
  } catch {
    return undefined;
  }
}

function runGit(worktree: string, gitArgs: string[]): { ok: boolean; stdout: string; stderr: string; exitCode: number } {
  const res = spawnSync("git", ["-C", worktree, ...gitArgs], { encoding: "utf8", shell: false });
  return {
    ok: res.status === 0,
    stdout: (res.stdout ?? "").trim(),
    stderr: (res.stderr ?? "").trim(),
    exitCode: res.status ?? 1,
  };
}

function runVerificationCommands(worktree: string, commands: string[][]): { tests: VerifiedWorkerTest[]; allPassed: boolean; failureDetail?: string } {
  if (commands.length === 0) {
    return { tests: [], allPassed: false, failureDetail: "no verification test commands configured" };
  }
  const tests: VerifiedWorkerTest[] = [];
  for (const cmd of commands) {
    if (!Array.isArray(cmd) || cmd.length === 0 || typeof cmd[0] !== "string" || cmd[0].trim() === "") {
      return { tests, allPassed: false, failureDetail: "malformed verification command" };
    }
    const res = spawnSync(cmd[0], cmd.slice(1), { cwd: worktree, shell: false, encoding: "utf8" });
    const exitCode = res.status ?? 1;
    const observedAt = new Date().toISOString();
    tests.push({ command: cmd.join(" "), exitCode, observedAt });
    if (exitCode !== 0) {
      const detail = (res.stderr || res.stdout || "").trim().slice(0, 400);
      return {
        tests,
        allPassed: false,
        failureDetail: `command '${cmd.join(" ")}' failed with exit=${exitCode}${detail ? `: ${detail}` : ""}`,
      };
    }
  }
  return { tests, allPassed: true };
}

function inspectWorkerGitAndTests(input: {
  seat: string;
  threadId: string;
  worktree: string;
  baseSha: string;
  commands: string[][];
  source: string;
}): GitWorkerObservation {
  const nowIso = new Date().toISOString();
  if (!existsSync(input.worktree)) {
    return {
      seat: input.seat, threadId: input.threadId, worktree: input.worktree, baseSha: input.baseSha,
      headSha: "", clean: false, ancestryOk: false, uncommitted: 1, changedFiles: [], tests: [],
      source: input.source, observedAt: nowIso, error: `worker worktree does not exist: ${input.worktree}`,
    };
  }
  const headRes = runGit(input.worktree, ["rev-parse", "HEAD"]);
  if (!headRes.ok || !/^[0-9a-f]{40}$/.test(headRes.stdout)) {
    return {
      seat: input.seat, threadId: input.threadId, worktree: input.worktree, baseSha: input.baseSha,
      headSha: "", clean: false, ancestryOk: false, uncommitted: 1, changedFiles: [], tests: [],
      source: input.source, observedAt: nowIso, error: `failed to read HEAD in ${input.worktree}: ${headRes.stderr}`,
    };
  }
  const headSha = headRes.stdout;
  const statusRes = runGit(input.worktree, ["status", "--porcelain"]);
  const dirtyLines = statusRes.stdout === "" ? [] : statusRes.stdout.split("\n").filter((l) => l.trim() !== "");
  const clean = statusRes.ok && dirtyLines.length === 0;
  const uncommitted = dirtyLines.length;
  const ancRes = runGit(input.worktree, ["merge-base", "--is-ancestor", input.baseSha, "HEAD"]);
  const ancestryOk = ancRes.ok;
  const diffRes = runGit(input.worktree, ["diff", "--name-only", `${input.baseSha}..HEAD`]);
  const changedFiles = diffRes.ok && diffRes.stdout !== ""
    ? diffRes.stdout.split("\n").map((s) => s.trim()).filter(Boolean)
    : [];

  if (!clean) {
    return {
      seat: input.seat, threadId: input.threadId, worktree: input.worktree, baseSha: input.baseSha,
      headSha, clean: false, ancestryOk, uncommitted, changedFiles, tests: [],
      source: input.source, observedAt: nowIso, error: `worker worktree has ${uncommitted} uncommitted change(s): ${input.worktree}`,
    };
  }
  if (!ancestryOk) {
    return {
      seat: input.seat, threadId: input.threadId, worktree: input.worktree, baseSha: input.baseSha,
      headSha, clean, ancestryOk: false, uncommitted, changedFiles, tests: [],
      source: input.source, observedAt: nowIso, error: `worker HEAD ${headSha} is not descended from baseSha ${input.baseSha}`,
    };
  }
  const testRun = runVerificationCommands(input.worktree, input.commands);
  return {
    seat: input.seat,
    threadId: input.threadId,
    worktree: input.worktree,
    baseSha: input.baseSha,
    headSha,
    clean,
    ancestryOk,
    uncommitted,
    changedFiles,
    tests: testRun.tests,
    source: input.source,
    observedAt: new Date().toISOString(),
    ...(testRun.allPassed ? {} : { error: testRun.failureDetail }),
  };
}

function integrateAndTest(input: {
  runId: string;
  round: number;
  branch: string;
  baseSha: string;
  integrationWorktree: string;
  mainWorktree?: string;
  workerCommits: { threadId: string; commitSha: string }[];
  commands: string[][];
  source: string;
}) {
  const nowIso = new Date().toISOString();
  if (!existsSync(input.integrationWorktree)) {
    return buildIntegrationSignal({
      runId: input.runId, round: input.round, branch: input.branch, baseSha: input.baseSha,
      worktree: input.integrationWorktree, expectedWorkerCommits: input.workerCommits,
      headSha: "", clean: false, ancestryOk: false, uncommitted: 1, tests: [], nowIso, source: input.source,
      error: `integration worktree missing: ${input.integrationWorktree}`,
    });
  }
  if (input.mainWorktree && existsSync(input.mainWorktree)) {
    if (realpathSync(input.integrationWorktree) === realpathSync(input.mainWorktree)) {
      return buildIntegrationSignal({
        runId: input.runId, round: input.round, branch: input.branch, baseSha: input.baseSha,
        worktree: input.integrationWorktree, expectedWorkerCommits: input.workerCommits,
        headSha: "", clean: false, ancestryOk: false, uncommitted: 1, tests: [], nowIso, source: input.source,
        error: "refusing to integrate inside mainWorktree; isolated integration worktree required",
      });
    }
  }
  const branchRes = runGit(input.integrationWorktree, ["rev-parse", "--abbrev-ref", "HEAD"]);
  if (!branchRes.ok || branchRes.stdout !== input.branch) {
    return buildIntegrationSignal({
      runId: input.runId, round: input.round, branch: input.branch, baseSha: input.baseSha,
      worktree: input.integrationWorktree, expectedWorkerCommits: input.workerCommits,
      headSha: "", clean: false, ancestryOk: false, uncommitted: 1, tests: [], nowIso, source: input.source,
      error: `integration worktree branch mismatch: ${branchRes.stdout} != ${input.branch}`,
    });
  }
  const statusBefore = runGit(input.integrationWorktree, ["status", "--porcelain"]);
  const dirtyBefore = statusBefore.stdout === "" ? [] : statusBefore.stdout.split("\n").filter((l) => l.trim() !== "");
  if (!statusBefore.ok || dirtyBefore.length > 0) {
    return buildIntegrationSignal({
      runId: input.runId, round: input.round, branch: input.branch, baseSha: input.baseSha,
      worktree: input.integrationWorktree, expectedWorkerCommits: input.workerCommits,
      headSha: "", clean: false, ancestryOk: false, uncommitted: dirtyBefore.length, tests: [], nowIso, source: input.source,
      error: `integration worktree is not clean (${dirtyBefore.length} dirty entries)`,
    });
  }

  for (const item of input.workerCommits) {
    const already = runGit(input.integrationWorktree, ["merge-base", "--is-ancestor", item.commitSha, "HEAD"]);
    if (already.ok) continue;
    const mergeRes = runGit(input.integrationWorktree, ["merge", "--no-edit", item.commitSha]);
    if (!mergeRes.ok) {
      runGit(input.integrationWorktree, ["merge", "--abort"]);
      return buildIntegrationSignal({
        runId: input.runId, round: input.round, branch: input.branch, baseSha: input.baseSha,
        worktree: input.integrationWorktree, expectedWorkerCommits: input.workerCommits,
        headSha: "", clean: false, ancestryOk: false, uncommitted: 0, tests: [], nowIso, source: input.source,
        error: `git merge failed for ${item.commitSha}: ${mergeRes.stderr || mergeRes.stdout}`,
      });
    }
  }

  const headRes = runGit(input.integrationWorktree, ["rev-parse", "HEAD"]);
  const headSha = headRes.ok ? headRes.stdout : "";
  const statusAfter = runGit(input.integrationWorktree, ["status", "--porcelain"]);
  const dirtyAfter = statusAfter.stdout === "" ? [] : statusAfter.stdout.split("\n").filter((l) => l.trim() !== "");
  const cleanAfter = statusAfter.ok && dirtyAfter.length === 0;
  const ancRes = runGit(input.integrationWorktree, ["merge-base", "--is-ancestor", input.baseSha, "HEAD"]);
  const testRun = runVerificationCommands(input.integrationWorktree, input.commands);

  return buildIntegrationSignal({
    runId: input.runId,
    round: input.round,
    branch: input.branch,
    baseSha: input.baseSha,
    worktree: input.integrationWorktree,
    expectedWorkerCommits: input.workerCommits,
    headSha,
    clean: cleanAfter,
    ancestryOk: ancRes.ok,
    uncommitted: dirtyAfter.length,
    tests: testRun.tests,
    nowIso: new Date().toISOString(),
    source: input.source,
    ...(testRun.allPassed ? {} : { error: testRun.failureDetail }),
  });
}

function sendWorkflowSignal(
  args: CliArgs,
  checkpoint: CoordinatorCheckpoint,
  checkpointPath: string,
  waitName: string,
  round: number,
  kind: string,
  payload: unknown,
): { sent: boolean; deduplicated: boolean; checkpoint: CoordinatorCheckpoint; error?: string; pending?: boolean } {
  const digest = sha256Hex(payload).slice(0, 16);
  if (checkpoint.workflow === "betabattery-team-v25") {
    const epoch = assertCurrentLease();
    const path = outboxPathFor(checkpointPath, args.runId);
    let outbox = loadOutbox(path, args.runId);
    let intent = replayPendingIntents(outbox).find((item) => item.waitName === waitName);
    if (!intent) {
      const signalId = canonicalSignalId(args.runId, waitName, digest);
      const emittedAt = new Date().toISOString();
      outbox = createOutboxIntent(outbox, {
        waitName,
        signalId,
        payload,
        payloadDigest: digest,
        contractDigest: typeof (payload as { contractDigest?: unknown })?.contractDigest === "string"
          ? String((payload as { contractDigest: string }).contractDigest) : activeContractDigest,
        round,
        kind,
        emittedAt,
      });
      intent = outbox.intents[signalId];
      saveOutbox(path, outbox); // durable intent precedes the external signal call
      appendCoordinatorEvent(checkpointPath, args.runId, {
        event: "intent_persisted", waitName, signalId, emittedAt,
        contractDigest: typeof (payload as { contractDigest?: unknown })?.contractDigest === "string"
          ? String((payload as { contractDigest: string }).contractDigest) : intent.contractDigest,
      }, epoch);
    } else if (intent.payloadDigest !== digest || JSON.stringify(intent.payload) !== JSON.stringify(payload)) {
      throw new Error(`refusing to change persisted outbox payload for ${waitName}`);
    }

    const completed = readRunShow(args);
    if (isWaitCompleted(completed, intent.waitName)) {
      const ackedAt = new Date().toISOString();
      outbox = markIntentAcked(outbox, intent.signalId, ackedAt, { consumed: true, runId: args.runId, waitName });
      saveOutbox(path, outbox);
      appendCoordinatorEvent(checkpointPath, args.runId, {
        event: "acked", waitName, signalId: intent.signalId, emittedAt: intent.emittedAt,
        ackedAt, ackLatencyMs: Date.parse(ackedAt) - Date.parse(intent.emittedAt),
        contractDigest: intent.contractDigest,
      }, epoch);
      return { sent: false, deduplicated: true, checkpoint };
    }

    try {
      runT3(args, [
        "workflow", "signal", JSON.stringify(intent.payload), "--run", args.runId,
        "--wait", intent.waitName, "--id", intent.signalId,
      ]);
      const sentAt = new Date().toISOString();
      outbox = markIntentSent(outbox, intent.signalId, sentAt);
      saveOutbox(path, outbox);
      appendCoordinatorEvent(checkpointPath, args.runId, {
        event: "signal_sent", waitName, signalId: intent.signalId, emittedAt: intent.emittedAt,
        contractDigest: intent.contractDigest,
      }, epoch);
    } catch (error) {
      appendCoordinatorEvent(checkpointPath, args.runId, {
        event: "timeout", waitName, signalId: intent.signalId, emittedAt: intent.emittedAt,
        contractDigest: intent.contractDigest,
        detail: { message: String(error) },
      }, epoch);
      // A client timeout is ambiguous. Read T3 before deciding whether to replay.
      try {
        const afterTimeout = readRunShow(args);
        if (isWaitCompleted(afterTimeout, intent.waitName)) {
          const ackedAt = new Date().toISOString();
          outbox = markIntentAcked(outbox, intent.signalId, ackedAt, { consumed: true, runId: args.runId, waitName });
          saveOutbox(path, outbox);
          appendCoordinatorEvent(checkpointPath, args.runId, {
            event: "acked", waitName, signalId: intent.signalId, emittedAt: intent.emittedAt,
            ackedAt, ackLatencyMs: Date.parse(ackedAt) - Date.parse(intent.emittedAt),
            contractDigest: intent.contractDigest,
          }, epoch);
          return { sent: true, deduplicated: false, checkpoint };
        }
      } catch {
        // Keep the exact pending intent for the next watcher cycle.
      }
      return { sent: false, deduplicated: false, checkpoint, error: String(error) };
    }

    const afterSignal = readRunShow(args);
    if (isWaitCompleted(afterSignal, intent.waitName)) {
      const ackedAt = new Date().toISOString();
      outbox = markIntentAcked(outbox, intent.signalId, ackedAt, { consumed: true, runId: args.runId, waitName });
      saveOutbox(path, outbox);
      appendCoordinatorEvent(checkpointPath, args.runId, {
        event: "acked", waitName, signalId: intent.signalId, emittedAt: intent.emittedAt,
        ackedAt, ackLatencyMs: Date.parse(ackedAt) - Date.parse(intent.emittedAt),
        contractDigest: intent.contractDigest,
      }, epoch);
      return { sent: true, deduplicated: false, checkpoint };
    }
    return { sent: true, deduplicated: false, checkpoint, pending: true };
  }

  const signalId = canonicalSignalId(args.runId, waitName, digest);
  if (hasSentSignal(checkpoint, waitName, signalId) || hasSentForWait(checkpoint, waitName) !== undefined) {
    return { sent: false, deduplicated: true, checkpoint };
  }
  runT3(args, [
    "workflow",
    "signal",
    JSON.stringify(payload),
    "--run",
    args.runId,
    "--wait",
    waitName,
    "--id",
    signalId,
  ]);
  const updated = recordSentSignal(checkpoint, {
    waitName,
    signalId,
    sentAt: new Date().toISOString(),
    round,
    kind,
    payloadDigest: digest,
  });
  saveCheckpoint(checkpointPath, updated);
  return { sent: true, deduplicated: false, checkpoint: updated };
}

function replayV25Outbox(
  args: CliArgs,
  checkpointPath: string,
  runShow: T3RunShowSnapshot,
): { runShow: T3RunShowSnapshot; actions: string[]; blocked: boolean } {
  const path = outboxPathFor(checkpointPath, args.runId);
  if (!existsSync(path) || runShow.run.workflow !== "betabattery-team-v25") return { runShow, actions: [], blocked: false };
  let outbox = loadOutbox(path, args.runId);
  const actions: string[] = [];
  const epoch = assertCurrentLease();
  let currentShow = runShow;
  for (const intent of replayPendingIntents(outbox)) {
    if (isWaitCompleted(currentShow, intent.waitName)) {
      const ackedAt = new Date().toISOString();
      outbox = markIntentAcked(outbox, intent.signalId, ackedAt, { consumed: true, runId: args.runId, waitName: intent.waitName });
      saveOutbox(path, outbox);
      appendCoordinatorEvent(checkpointPath, args.runId, {
        event: "acked", waitName: intent.waitName, signalId: intent.signalId, emittedAt: intent.emittedAt,
        ackedAt, ackLatencyMs: Date.parse(ackedAt) - Date.parse(intent.emittedAt),
        contractDigest: intent.contractDigest,
      }, epoch);
      actions.push(`acked:${intent.waitName}`);
      continue;
    }
    const activeWait = findActiveWaitingSteps(currentShow).find((step) => step.name === intent.waitName);
    if (!activeWait) {
      const disappeared = currentShow.steps.some((step) => step.name === intent.waitName && step.status !== "running" && step.status !== "completed");
      if (disappeared && !readCoordinatorEvents(checkpointPath, args.runId).some((ev) => ev.event === "missed" && ev.signalId === intent.signalId)) {
        appendCoordinatorEvent(checkpointPath, args.runId, {
          event: "missed", waitName: intent.waitName, signalId: intent.signalId, emittedAt: intent.emittedAt,
          contractDigest: intent.contractDigest,
        }, epoch);
        actions.push(`missed:${intent.waitName}`);
      }
      continue;
    }
    try {
      runT3(args, [
        "workflow", "signal", JSON.stringify(intent.payload), "--run", args.runId,
        "--wait", intent.waitName, "--id", intent.signalId,
      ]);
      outbox = markIntentSent(outbox, intent.signalId, new Date().toISOString());
      saveOutbox(path, outbox);
      appendCoordinatorEvent(checkpointPath, args.runId, {
        event: "signal_replayed", waitName: intent.waitName, signalId: intent.signalId, emittedAt: intent.emittedAt,
        contractDigest: intent.contractDigest,
      }, epoch);
      actions.push(`replayed:${intent.waitName}`);
    } catch (error) {
      appendCoordinatorEvent(checkpointPath, args.runId, {
        event: "timeout", waitName: intent.waitName, signalId: intent.signalId,
        emittedAt: intent.emittedAt, contractDigest: intent.contractDigest, detail: { message: String(error) },
      }, epoch);
      currentShow = readRunShow(args);
      if (isWaitCompleted(currentShow, intent.waitName)) {
        const ackedAt = new Date().toISOString();
        outbox = markIntentAcked(outbox, intent.signalId, ackedAt, { consumed: true, runId: args.runId, waitName: intent.waitName });
        saveOutbox(path, outbox);
        appendCoordinatorEvent(checkpointPath, args.runId, {
          event: "acked", waitName: intent.waitName, signalId: intent.signalId, emittedAt: intent.emittedAt,
          ackedAt, ackLatencyMs: Date.parse(ackedAt) - Date.parse(intent.emittedAt),
          contractDigest: intent.contractDigest,
        }, epoch);
        actions.push(`acked:${intent.waitName}`);
      } else {
        return { runShow: currentShow, actions, blocked: true };
      }
    }
    currentShow = readRunShow(args);
    if (isWaitCompleted(currentShow, intent.waitName) && outbox.intents[intent.signalId].status !== "acked") {
      const ackedAt = new Date().toISOString();
      outbox = markIntentAcked(outbox, intent.signalId, ackedAt, { consumed: true, runId: args.runId, waitName: intent.waitName });
      saveOutbox(path, outbox);
      appendCoordinatorEvent(checkpointPath, args.runId, {
        event: "acked", waitName: intent.waitName, signalId: intent.signalId, emittedAt: intent.emittedAt,
        ackedAt, ackLatencyMs: Date.parse(ackedAt) - Date.parse(intent.emittedAt),
        contractDigest: intent.contractDigest,
      }, epoch);
      actions.push(`acked:${intent.waitName}`);
    } else if (findActiveWaitingSteps(currentShow).some((step) => step.name === intent.waitName)) {
      // Delivery may be asynchronous. Do not recompute a new payload for this
      // gate while its exact persisted intent is still awaiting consumption.
      return { runShow: currentShow, actions, blocked: true };
    }
  }
  return { runShow: currentShow, actions, blocked: false };
}

function slurmLedgerPath(stateDir: string, runId: string): string {
  return join(stateDir, `${runId}.slurm.json`);
}

function loadSlurmLedger(stateDir: string, runId: string): SlurmSubmissionRecord[] {
  const path = slurmLedgerPath(stateDir, runId);
  if (!existsSync(path)) return [];
  const parsed = JSON.parse(readFileSync(path, "utf8")) as { version?: number; runId?: string; records?: SlurmSubmissionRecord[] };
  if (parsed.version !== 1 || parsed.runId !== runId || !Array.isArray(parsed.records)) throw new Error(`invalid Slurm ledger for ${runId}`);
  return parsed.records;
}

function saveSlurmLedger(stateDir: string, runId: string, records: SlurmSubmissionRecord[]): void {
  writeJsonAtomic(slurmLedgerPath(stateDir, runId), { version: 1, runId, records, updatedAt: new Date().toISOString() });
}

function runSlurmCli(config: CoordinatorConfig, name: string, argv: string[], env?: Record<string, string>): string {
  const bin = config.slurmBinDir ? join(config.slurmBinDir, name) : name;
  const res = spawnSync(bin, argv, { encoding: "utf8", shell: false, env: { ...process.env, ...(env ?? {}) } });
  if (res.error) throw res.error;
  if (res.status !== 0) throw new Error(`${name} failed (${res.status ?? "signal"}): ${(res.stderr || res.stdout || "").trim()}`);
  return (res.stdout ?? "").trim();
}

function inspectSlurm(config: CoordinatorConfig): {
  partitions: ReturnType<typeof parseSinfoOutput>;
  associations: ReturnType<typeof parseSacctmgrOutput>;
  queue: ReturnType<typeof parseSqueueOutput>;
} {
  const sinfo = parseSinfoOutput(runSlurmCli(config, "sinfo", ["-h", "-o", "%P|%a|%c|%m"]));
  const sacctmgr = parseSacctmgrOutput(runSlurmCli(config, "sacctmgr", ["show", "assoc", "-nP", "format=Cluster,Account,User,MaxJobs,MaxWall"]));
  const queueText = runSlurmCli(config, "squeue", ["-h", "-o", "%A|%j|%T|%P|%u|%k"]);
  const queue = queueText === "" ? { ok: true as const, rows: [] } : parseSqueueOutput(queueText);
  return { partitions: sinfo, associations: sacctmgr, queue };
}

function parseWallMinutes(raw: string | undefined): number | undefined {
  if (!raw || raw === "None" || raw === "N/A") return undefined;
  if (/^\d+$/.test(raw)) return Number(raw) * 60;
  const m = /^(\d+)-(\d+):(\d+):(\d+)$/.exec(raw);
  const h = /^(\d+):(\d+):(\d+)$/.exec(raw);
  if (m) return Number(m[1]) * 1440 + Number(m[2]) * 60 + Number(m[3]) + Number(m[4]) / 60;
  if (h) return Number(h[1]) * 60 + Number(h[2]) + Number(h[3]) / 60;
  return undefined;
}

function handleSlurmSubmit(input: {
  args: CliArgs;
  config: CoordinatorConfig;
  state: CoordinatorStateSnapshot;
  contracts: Record<number, Record<string, unknown>>;
  request: unknown;
  round: number;
  jobKey: string;
}): { ok: boolean; payload?: Record<string, unknown>; reason?: string; action: string } {
  const nowIso = new Date().toISOString();
  const ledger = loadSlurmLedger(input.args.stateDir, input.args.runId);
  const submissionKey = `${input.args.runId}/round/${input.round}/${input.jobKey}`;
  const existing = ledger.find((record) => record.submissionKey === submissionKey);
  const request = input.request && typeof input.request === "object" ? input.request as SlurmSubmissionRequest : undefined;
  if (!request) return { ok: false, action: "hold", reason: "persisted Slurm request is missing or malformed" };
  if (request.comment !== submissionKey) return { ok: false, action: "escalate", reason: "Slurm comment must equal the stable submissionKey" };

  let inspected: ReturnType<typeof inspectSlurm>;
  try { inspected = inspectSlurm(input.config); } catch (error) { return { ok: false, action: "hold", reason: `Slurm preflight command failed: ${String(error)}` }; }
  if (!inspected.partitions.ok || !inspected.partitions.partitions || !inspected.associations.ok || !inspected.associations.rows || !inspected.queue.ok || !inspected.queue.rows) {
    return { ok: false, action: "hold", reason: "sinfo/sacctmgr/squeue inspection could not be parsed" };
  }

  const contract = input.contracts[input.round];
  const resourceBudget = contract?.resourceBudget as { slurmMaxJobs?: number; slurmMaxWallMinutes?: number } | undefined;
  const dataManifest = contract?.dataManifest as { sealedDatasets?: string[]; sealedCellIds?: number[] } | undefined;
  if (!resourceBudget || !Number.isInteger(resourceBudget.slurmMaxJobs) || !Number.isInteger(resourceBudget.slurmMaxWallMinutes)) {
    return { ok: false, action: "escalate", reason: "frozen contract has no valid Slurm budget" };
  }
  const accountRow = inspected.associations.rows.find((row) => row.user === (process.env.USER ?? ""));
  if (!accountRow) return { ok: false, action: "escalate", reason: "sacctmgr has no association for the current user" };
  const maxJobs = accountRow.maxJobs ? Number(accountRow.maxJobs) : undefined;
  const maxWallMinutes = parseWallMinutes(accountRow.maxWall);
  const userJobs = inspected.queue.rows.filter((row) => row.user === (process.env.USER ?? "")).length;
  if (maxJobs !== undefined && Number.isFinite(maxJobs) && (maxJobs < resourceBudget.slurmMaxJobs || userJobs >= maxJobs)) {
    return { ok: false, action: "escalate", reason: "frozen per-round Slurm budget exceeds the account MaxJobs limit" };
  }
  if (maxWallMinutes !== undefined && maxWallMinutes < resourceBudget.slurmMaxWallMinutes) {
    return { ok: false, action: "escalate", reason: "frozen Slurm wall budget exceeds the account MaxWall limit" };
  }

  const outputPaths = ledger.map((record) => record.outputPath);
  if (typeof request.outputPath !== "string" || request.outputPath.trim() === "") return { ok: false, action: "escalate", reason: "Slurm outputPath is missing" };
  if (typeof request.scriptPath !== "string" || request.scriptPath.trim() === "" || !request.scriptPath.startsWith("/")) {
    return { ok: false, action: "escalate", reason: "Slurm scriptPath is required and must be an absolute path" };
  }
  const submittedJobsInRound = ledger.filter((record) => record.round === input.round && ["submitted", "pending_reconcile", "running", "completed"].includes(record.status)).length;
  const normalizedRequest: SlurmSubmissionRequest = {
    ...request,
    preregistered: true,
    outputPathUnique: !outputPaths.some((path) => path.toLowerCase() === request.outputPath.toLowerCase()),
    existingOutputPaths: outputPaths,
    outputExists: existsSync(request.outputPath),
    submittedJobsInRound,
  };
  const decision = evaluateSlurmSubmissionGate({
    request: normalizedRequest,
    contract: {
      maxJobsPerRound: resourceBudget.slurmMaxJobs,
      maxWallMinutes: resourceBudget.slurmMaxWallMinutes,
      sealedDatasets: dataManifest?.sealedDatasets ?? [],
      sealedCellIds: dataManifest?.sealedCellIds ?? [],
    },
    clusterInfo: { partitions: inspected.partitions.partitions },
    ledger,
    submissionKey,
  });
  if (decision.action === "escalate") return { ok: false, action: "escalate", reason: decision.reason };

  if (existing) {
    if (existing.jobId) return { ok: true, action: "reuse", payload: { event: "slurm-submit", submissionKey, jobId: existing.jobId, status: existing.status, round: input.round, contractDigest: existing.contractDigest, source: "coordinator:slurm-ledger" } };
    if (existing.status !== "intent" && existing.status !== "pending_reconcile") return { ok: false, action: "hold", reason: "existing Slurm submission has no recoverable jobId" };
    const squeueRows = inspected.queue.rows;
    let sacctRows: { jobId: string; name?: string; jobName?: string; comment?: string }[] = [];
    try {
      const sacct = runSlurmCli(input.config, "sacct", ["-n", "-P", `--name=${existing.jobName}`, "--format=JobIDRaw,JobName,Comment,State,ExitCode"]);
      const parsed = parseSacctOutput(sacct);
      if (parsed.ok) sacctRows = parsed.rows ?? [];
    } catch { /* unavailable accounting data leaves the intent pending */ }
    const reconciled = reconcileUncertainSubmission(existing, squeueRows, sacctRows);
    if (reconciled.action !== "recovered") {
      return { ok: false, action: "pending_reconcile", reason: "uncertain Slurm submission has zero or multiple exact matches; sbatch will not be repeated" };
    }
    const recovered: SlurmSubmissionRecord = { ...existing, status: "submitted", jobId: reconciled.jobId, updatedAt: nowIso };
    saveSlurmLedger(input.args.stateDir, input.args.runId, ledger.map((item) => item.submissionKey === submissionKey ? recovered : item));
    return { ok: true, action: "reconciled", payload: { event: "slurm-submit", submissionKey, jobId: reconciled.jobId, status: "submitted", round: input.round, contractDigest: recovered.contractDigest, source: "coordinator:squeue+sacct" } };
  }

  if (decision.action !== "submit") return { ok: false, action: "hold", reason: "Slurm submission could not be authorized" };
  const record: SlurmSubmissionRecord = {
    submissionKey,
    contractDigest: input.state.contractDigest ?? String(contract.contractDigest ?? ""),
    runId: input.args.runId,
    round: input.round,
    jobName: request.jobName,
    comment: submissionKey,
    status: "intent",
    outputPath: request.outputPath,
    createdAt: nowIso,
    updatedAt: nowIso,
  };
  ledger.push(record);
  saveSlurmLedger(input.args.stateDir, input.args.runId, ledger); // intent is durable before sbatch

  try {
    const bin = input.config.slurmBinDir ? join(input.config.slurmBinDir, "sbatch") : "sbatch";
    const submitted = spawnSync(bin, decision.plan.argv, { encoding: "utf8", shell: false, env: { ...process.env, ...decision.plan.env } });
    if (submitted.error) throw submitted.error;
    if (submitted.status !== 0) throw new Error(`sbatch exited ${submitted.status ?? "signal"}: ${(submitted.stderr || submitted.stdout || "").trim()}`);
    const jobId = (submitted.stdout ?? "").trim().split(/[;\s]/)[0];
    if (!/^\d+(?:_\d+)?$/.test(jobId)) throw new Error("sbatch returned an invalid parsable job id");
    const updated: SlurmSubmissionRecord = { ...record, status: "submitted", jobId, updatedAt: new Date().toISOString() };
    saveSlurmLedger(input.args.stateDir, input.args.runId, ledger.map((item) => item.submissionKey === submissionKey ? updated : item));
    return { ok: true, action: "submitted", payload: { event: "slurm-submit", submissionKey, jobId, status: "submitted", round: input.round, contractDigest: updated.contractDigest, source: "coordinator:sbatch" } };
  } catch (error) {
    const uncertain: SlurmSubmissionRecord = { ...record, status: "pending_reconcile", updatedAt: new Date().toISOString() };
    saveSlurmLedger(input.args.stateDir, input.args.runId, ledger.map((item) => item.submissionKey === submissionKey ? uncertain : item));
    return { ok: false, action: "pending_reconcile", reason: `sbatch result is uncertain (${String(error)}); exact queue/accounting reconciliation required, no resubmit` };
  }
}

function handleSlurmTerminal(input: {
  args: CliArgs;
  config: CoordinatorConfig;
  runId: string;
  round: number;
  jobKey: string;
}): { ok: boolean; payload?: Record<string, unknown>; reason?: string; action: string } {
  const ledger = loadSlurmLedger(input.args.stateDir, input.runId);
  const submissionKey = `${input.runId}/round/${input.round}/${input.jobKey}`;
  const record = ledger.find((item) => item.submissionKey === submissionKey);
  if (!record?.jobId) return { ok: false, action: "hold", reason: "Slurm terminal gate has no submitted ledger record/jobId" };
  const nowIso = new Date().toISOString();
  const minPoll = input.config.slurmPollSeconds ?? input.args.slurmPollSeconds;
  if (record.updatedAt && !slurmPollAllowed(record.updatedAt, nowIso, minPoll)) return { ok: false, action: "poll-deferred", reason: `Slurm accounting poll is rate limited to ${minPoll} seconds` };
  try {
    const output = runSlurmCli(input.config, "sacct", ["-n", "-P", "-j", record.jobId, "--format=JobIDRaw,State,ExitCode"]);
    const suffix = input.config.artifactCompletionSuffix ?? ".complete";
    const markerPath = `${record.outputPath}${suffix}`;
    const artifactExists = existsSync(record.outputPath);
    const artifactNonEmpty = artifactExists && statSync(record.outputPath).size > 0;
    const markerExists = existsSync(markerPath);
    const result = evaluateSlurmTerminalGate({
      record: { ...record, updatedAt: record.updatedAt },
      sacctStdout: output,
      artifactCheck: { exists: artifactExists, nonEmpty: artifactNonEmpty, atomicComplete: markerExists },
      nowIso,
      minPollSeconds: minPoll,
    });
    if (result.action === "hold") {
      const updated = { ...record, updatedAt: nowIso };
      saveSlurmLedger(input.args.stateDir, input.runId, ledger.map((item) => item.submissionKey === submissionKey ? updated : item));
      return { ok: false, action: "poll-pending", reason: result.reason };
    }
    const updated = { ...record, status: "completed" as const, updatedAt: nowIso };
    saveSlurmLedger(input.args.stateDir, input.runId, ledger.map((item) => item.submissionKey === submissionKey ? updated : item));
    return { ok: true, action: "terminal-verified", payload: result.payload };
  } catch (error) {
    return { ok: false, action: "hold", reason: `sacct terminal check failed: ${String(error)}` };
  }
}

function runOnce(args: CliArgs, config: CoordinatorConfig, checkpointPath: string): {
  status: CoordinatorCheckpoint["status"];
  actions: string[];
  checkpoint: CoordinatorCheckpoint;
} {
  const maxFreshMinutes = config.maxFreshMinutes ?? 60;
  let runShow = readRunShow(args);
  workflowNamespace(runShow.run.workflow); // fail closed for unknown workflow names
  let checkpoint = loadCheckpoint(checkpointPath, args.runId, runShow.run.workflow);
  const actions: string[] = [];

  for (let pass = 0; pass < 32; pass++) {
    renewCurrentLease();
    runShow = readRunShow(args);
    const replay = replayV25Outbox(args, checkpointPath, runShow);
    runShow = replay.runShow;
    actions.push(...replay.actions);
    if (replay.blocked) return { status: "active", actions, checkpoint };
    const runStatus = runShow.run.status;
    if (runStatus === "completed" || runStatus === "stopped" || runStatus === "cancelled") {
      checkpoint = { ...checkpoint, status: runStatus, updatedAt: new Date().toISOString() };
      saveCheckpoint(checkpointPath, checkpoint);
      return { status: checkpoint.status, actions, checkpoint };
    }
    if (runStatus !== "waiting") {
      // Workflow is currently executing a step or agent turn.
      return { status: "active", actions, checkpoint };
    }

    const waitingSteps = findActiveWaitingSteps(runShow);
    if (waitingSteps.length === 0) {
      return { status: "active", actions, checkpoint };
    }
    const { state, storedQuota, storedReceipts, paidUsed, slurmRequests, contracts } = readStoreEntries(args, runShow.run.workflow);
    if (!state) {
      checkpoint = {
        ...checkpoint,
        status: "paused_hold",
        holdReason: "workflow state missing from T3 store; cannot verify run identity safely",
        holdNeedsUser: true,
        updatedAt: new Date().toISOString(),
      };
      saveCheckpoint(checkpointPath, checkpoint);
      return { status: checkpoint.status, actions, checkpoint };
    }
    activeContractDigest = state.contractDigest;

    const waitStep = waitingSteps[0];
    const waitName = waitStep.name;

    if (hasSentForWait(checkpoint, waitName) !== undefined) {
      // Wait already signaled by us and still shown waiting (eventual delivery lag) -> stop pass cleanly.
      actions.push(`deduplicated:${waitName}`);
      return { status: checkpoint.status, actions, checkpoint };
    }

    const gate = classifyWaitGate(waitName, state);
    if ("round" in gate && gate.round !== state.round) {
      actions.push(`rejected:stale-round:${waitName}`);
      return { status: checkpoint.status, actions, checkpoint };
    }
    if (gate.kind === "external-ready") {
      actions.push(`awaiting-external-signal:${waitName}`);
      return { status: "active", actions, checkpoint };
    }
    if (gate.kind === "hold") {
      checkpoint = {
        ...checkpoint,
        status: "paused_hold",
        holdReason: gate.reason,
        holdNeedsUser: gate.needsUser,
        holdGate: waitName,
        updatedAt: new Date().toISOString(),
      };
      saveCheckpoint(checkpointPath, checkpoint);
      actions.push(`hold:${waitName}`);
      return { status: checkpoint.status, actions, checkpoint };
    }
    if (checkpoint.status === "paused_hold") {
      checkpoint = {
        ...checkpoint,
        status: "active",
        holdReason: undefined,
        holdNeedsUser: undefined,
        holdGate: undefined,
        updatedAt: new Date().toISOString(),
      };
      saveCheckpoint(checkpointPath, checkpoint);
    }

    const evidencePool: QuotaEvidence[] = [...storedQuota, ...(config.quotaEvidence ?? [])];
    const nowIso = new Date().toISOString();

    if (gate.kind === "smoke-machine") {
      if (state.mode !== "smoke") {
        actions.push(`rejected:smoke-gate-outside-smoke:${waitName}`);
        return { status: checkpoint.status, actions, checkpoint };
      }
      const payload = { runId: args.runId, round: gate.round, gate: waitName, accepted: true, observedAt: nowIso, source: "coordinator:smoke-machine" };
      const sent = sendWorkflowSignal(args, checkpoint, checkpointPath, waitName, gate.round, "smoke-machine", payload);
      checkpoint = sent.checkpoint;
      actions.push(sent.error ? `pending:${waitName}` : (sent.sent ? `signaled:${waitName}` : `deduplicated:${waitName}`));
      if (sent.error || sent.pending) return { status: "active", actions, checkpoint };
      continue;
    }

    if (gate.kind === "failure-inspect") {
      const pending = state.pendingWait;
      const matchingPending = pending?.expectedThreadId === gate.threadId && pending.expectedSeat && pending.expectedWorktree
        ? { seat: pending.expectedSeat, threadId: pending.expectedThreadId, worktree: pending.expectedWorktree }
        : undefined;
      const worker = state.activeRoster.find((item) => item.threadId === gate.threadId)
        ?? state.currentPlan?.workers.find((item) => item.threadId === gate.threadId);
      const failure = readRawThreadFailure(args, gate.threadId);
      const attempt = Number.isInteger(pending?.attempt) ? pending!.attempt! : waitStep.attempts;
      const target = matchingPending ?? worker;
      const seat = target ? SEATS[target.seat as keyof typeof SEATS] : undefined;
      const billingPool = target ? billingPoolOf(target.seat) : undefined;
      const wrapperReason = pending?.wrapperReason ?? waitStep.detail ?? "";
      if (!target || !seat || !billingPool || !Number.isInteger(attempt) || !failure || !wrapperReason.trim()) {
        const reason = "raw failure inspection lacks exact attempt/thread/worktree/instance/pool binding";
        checkpoint = { ...checkpoint, status: "paused_hold", holdReason: reason, holdNeedsUser: true, holdGate: waitName, updatedAt: nowIso };
        saveCheckpoint(checkpointPath, checkpoint);
        actions.push(`hold:${waitName}`);
        return { status: checkpoint.status, actions, checkpoint };
      }
      const failureEvidence = {
        attempt,
        runId: args.runId,
        round: gate.round,
        gate: waitName,
        seatId: target.seat,
        instanceId: seat.instanceId,
        billingPool,
        threadId: gate.threadId,
        worktree: target.worktree,
        wrapperReason,
        rawThreadError: failure.rawThreadError,
        observedAt: nowIso,
        source: failure.source,
      };
      const inspected = evaluateFailureInspectionGate({
        evidence: failureEvidence,
        expected: {
          attempt: attempt!, runId: args.runId, round: gate.round, gate: waitName,
          seatId: target.seat, instanceId: seat.instanceId, billingPool,
          threadId: gate.threadId, worktree: target.worktree,
        },
      });
      if (inspected.action !== "signal") {
        checkpoint = { ...checkpoint, status: "paused_hold", holdReason: inspected.reason, holdNeedsUser: true, holdGate: waitName, updatedAt: nowIso };
        saveCheckpoint(checkpointPath, checkpoint);
        actions.push(`hold:${waitName}`);
        return { status: checkpoint.status, actions, checkpoint };
      }
      const sent = sendWorkflowSignal(args, checkpoint, checkpointPath, waitName, gate.round, "failure-inspect", {
        ...inspected.payload,
        failureKind: inspected.classification.kind,
        classificationReason: inspected.classification.reason,
      });
      checkpoint = sent.checkpoint;
      actions.push(sent.error ? `pending:${waitName}` : (sent.sent ? `signaled:${waitName}` : `deduplicated:${waitName}`));
      if (sent.error || sent.pending) return { status: "active", actions, checkpoint };
      continue;
    }

    if (gate.kind === "slurm-submit") {
      const request = slurmRequests[`${gate.round}/${gate.jobKey}`]
        ?? slurmRequests[waitName]
        ?? (state.pendingWait as { slurmRequest?: unknown } | undefined)?.slurmRequest;
      const submitted = handleSlurmSubmit({ args, config, state, contracts, request, round: gate.round, jobKey: gate.jobKey });
      if (submitted.action === "pending_reconcile") {
        actions.push(`pending:${waitName}`);
        return { status: "active", actions, checkpoint };
      }
      if (!submitted.ok && submitted.action === "hold") {
        checkpoint = { ...checkpoint, status: "paused_hold", holdReason: submitted.reason, holdNeedsUser: true, holdGate: waitName, updatedAt: nowIso };
        saveCheckpoint(checkpointPath, checkpoint);
        actions.push(`hold:${waitName}`);
        return { status: checkpoint.status, actions, checkpoint };
      }
      const payload = submitted.ok
        ? submitted.payload!
        : { event: "slurm-submit", submissionKey: `${args.runId}/round/${gate.round}/${gate.jobKey}`, status: "approval-required", runId: args.runId, round: gate.round, jobKey: gate.jobKey, contractDigest: state.contractDigest ?? "", reason: submitted.reason ?? "Slurm policy requires human approval", source: "coordinator:slurm-preflight" };
      const sent = sendWorkflowSignal(args, checkpoint, checkpointPath, waitName, gate.round, "slurm-submit", payload);
      checkpoint = sent.checkpoint;
      actions.push(sent.error ? `pending:${waitName}` : (sent.sent ? `signaled:${waitName}` : `deduplicated:${waitName}`));
      if (sent.error || sent.pending) return { status: "active", actions, checkpoint };
      continue;
    }

    if (gate.kind === "slurm-terminal") {
      const terminal = handleSlurmTerminal({ args, config, runId: args.runId, round: gate.round, jobKey: gate.jobKey });
      if (!terminal.ok) {
        actions.push(`${terminal.action}:${waitName}`);
        if (terminal.action === "hold") {
          checkpoint = { ...checkpoint, status: "paused_hold", holdReason: terminal.reason, holdNeedsUser: true, holdGate: waitName, updatedAt: nowIso };
          saveCheckpoint(checkpointPath, checkpoint);
          return { status: checkpoint.status, actions, checkpoint };
        }
        return { status: "active", actions, checkpoint };
      }
      const sent = sendWorkflowSignal(args, checkpoint, checkpointPath, waitName, gate.round, "slurm-terminal", terminal.payload);
      checkpoint = sent.checkpoint;
      actions.push(sent.error ? `pending:${waitName}` : (sent.sent ? `signaled:${waitName}` : `deduplicated:${waitName}`));
      if (sent.error || sent.pending) return { status: "active", actions, checkpoint };
      continue;
    }

    if (gate.kind === "approval-escalation") {
      const receipt = config.approvalReceipts?.[waitName];
      const checked = validateApprovalEscalation(receipt, { runId: args.runId, round: gate.round, gate: waitName, label: gate.label });
      if (!checked.ok) {
        checkpoint = { ...checkpoint, status: "paused_hold", holdReason: checked.error ?? "explicit approval required", holdNeedsUser: true, holdGate: waitName, updatedAt: nowIso };
        saveCheckpoint(checkpointPath, checkpoint);
        actions.push(`hold:${waitName}`);
        return { status: checkpoint.status, actions, checkpoint };
      }
      const sent = sendWorkflowSignal(args, checkpoint, checkpointPath, waitName, gate.round, "approval-escalation", receipt);
      checkpoint = sent.checkpoint;
      actions.push(sent.error ? `pending:${waitName}` : (sent.sent ? `signaled:${waitName}` : `deduplicated:${waitName}`));
      if (sent.error || sent.pending) return { status: "active", actions, checkpoint };
      continue;
    }

    if (gate.kind === "review") {
      const worktree = state.reviewer.worktree;
      const head = runGit(worktree, ["rev-parse", "HEAD"]);
      const status = runGit(worktree, ["status", "--porcelain"]);
      const dirty = status.stdout === "" ? [] : status.stdout.split("\n").filter((line) => line.trim() !== "");
      const payload = {
        runId: args.runId,
        round: gate.round,
        gate: waitName,
        reviewerWorktreeClean: status.ok && dirty.length === 0,
        reviewedCommitSha: head.ok ? head.stdout : "",
        verifiedIntegrationCommit: state.integratedCommitSha ?? "",
        worktree,
        observedAt: nowIso,
        source: "coordinator:reviewer-git-check",
      };
      const sent = sendWorkflowSignal(args, checkpoint, checkpointPath, waitName, gate.round, "review", payload);
      checkpoint = sent.checkpoint;
      actions.push(sent.error ? `pending:${waitName}` : (sent.sent ? `signaled:${waitName}` : `deduplicated:${waitName}`));
      if (sent.error || sent.pending) return { status: "active", actions, checkpoint };
      continue;
    }

    if (gate.kind === "verify") {
      const target = resolveExpectedTargetForGate(gate, state);
      if ("error" in target) {
        checkpoint = { ...checkpoint, status: "paused_hold", holdReason: target.error, holdNeedsUser: true, holdGate: waitName, updatedAt: nowIso };
        saveCheckpoint(checkpointPath, checkpoint);
        actions.push(`hold:${waitName}`);
        return { status: checkpoint.status, actions, checkpoint };
      }
      const resolved = resolveThreadAndReceipt({
        args,
        config,
        workflowName: runShow.run.workflow,
        runMode: state.mode,
        round: target.round,
        gate: waitName,
        seatId: target.seat,
        threadId: target.threadId,
        worktree: target.worktree,
        storedReceipts,
        nowIso,
        maxFreshMinutes,
      });
      const decision = evaluateVerifyGate({
        runId: args.runId,
        round: target.round,
        gate: waitName,
        issueKey: state.issueKey,
        expectedSeat: target.seat,
        expectedThreadId: target.threadId,
        expectedWorktree: target.worktree,
        liveThread: resolved.liveThread,
        configureReceipt: resolved.configureReceipt,
        strictBound: workflowNamespace(runShow.run.workflow) === "betabattery-team-v25",
        nowIso,
        maxFreshMinutes,
      });
      if (decision.action === "hold") {
        const nextReqs = decision.actionRequest
          ? [...checkpoint.actionRequests.filter((r) => r.requestKey !== decision.actionRequest!.requestKey), decision.actionRequest]
          : checkpoint.actionRequests;
        const holdReason = resolved.bridgeError ? `${decision.reason} (${resolved.bridgeError})` : decision.reason;
        checkpoint = {
          ...checkpoint,
          status: "paused_hold",
          holdReason,
          holdNeedsUser: true,
          holdGate: waitName,
          actionRequests: nextReqs,
          updatedAt: nowIso,
        };
        saveCheckpoint(checkpointPath, checkpoint);
        actions.push(`hold:${waitName}`);
        return { status: checkpoint.status, actions, checkpoint };
      }
      const sent = sendWorkflowSignal(args, checkpoint, checkpointPath, waitName, target.round, "verify", decision.payload);
      checkpoint = sent.checkpoint;
      actions.push(sent.sent ? `signaled:${waitName}` : `deduplicated:${waitName}`);
      if (sent.error || sent.pending) return { status: "active", actions, checkpoint };
      continue;
    }

    if (gate.kind === "preflight") {
      const target = resolveExpectedTargetForGate(gate, state);
      if ("error" in target) {
        checkpoint = { ...checkpoint, status: "paused_hold", holdReason: target.error, holdNeedsUser: true, holdGate: waitName, updatedAt: nowIso };
        saveCheckpoint(checkpointPath, checkpoint);
        actions.push(`hold:${waitName}`);
        return { status: checkpoint.status, actions, checkpoint };
      }
      const liveThread = readLiveThread(args, target.threadId, config, state.mode);
      const decision = evaluatePreflightGate({
        runId: args.runId,
        round: target.round,
        gate: waitName,
        expectedSeat: target.seat,
        expectedThreadId: target.threadId,
        expectedWorktree: target.worktree,
        liveThread,
        evidencePool,
        nowIso,
        maxFreshMinutes,
      });
      if (decision.action === "hold") {
        checkpoint = {
          ...checkpoint,
          status: "paused_hold",
          holdReason: decision.reason,
          holdNeedsUser: true,
          holdGate: waitName,
          updatedAt: nowIso,
        };
        saveCheckpoint(checkpointPath, checkpoint);
        actions.push(`hold:${waitName}`);
        return { status: checkpoint.status, actions, checkpoint };
      }
      const sent = sendWorkflowSignal(args, checkpoint, checkpointPath, waitName, target.round, "preflight", decision.payload);
      checkpoint = sent.checkpoint;
      actions.push(sent.sent ? `signaled:${waitName}` : `deduplicated:${waitName}`);
      if (sent.error || sent.pending) return { status: "active", actions, checkpoint };
      if (decision.blocked) {
        checkpoint = {
          ...checkpoint,
          status: "paused_hold",
          holdReason: `Seat ${target.seat} is blocked; signaled preflight park`,
          holdNeedsUser: true,
          holdGate: `${waitName}/park`,
          updatedAt: new Date().toISOString(),
        };
        saveCheckpoint(checkpointPath, checkpoint);
        return { status: checkpoint.status, actions, checkpoint };
      }
      continue;
    }

    if (gate.kind === "recovery") {
      const failedWorker = state.activeRoster.find((w) => w.threadId === gate.threadId)
        ?? state.currentPlan?.workers[gate.index];
      if (!failedWorker) {
        checkpoint = { ...checkpoint, status: "paused_hold", holdReason: `recovery worker missing for ${gate.threadId}`, holdNeedsUser: true, holdGate: waitName, updatedAt: nowIso };
        saveCheckpoint(checkpointPath, checkpoint);
        actions.push(`hold:${waitName}`);
        return { status: checkpoint.status, actions, checkpoint };
      }
      const paidRunEnabled = config.paidRunEnabled === true;
      const paidRemaining = Math.max(0, (config.paidCallAllowance ?? 0) - paidUsed);
      const recoveryCandidates = ["lunaMax", "lunaApiMax", "hydrogenHigh", "deepseekFlashHigh"].filter((id) => id !== failedWorker.seat);
      let resolvedRecovery: { liveThread?: LiveThreadInfo; configureReceipt?: VerifiedThreadReceipt; bridgeError?: string } = {
        liveThread: readLiveThread(args, gate.threadId, config, state.mode),
        configureReceipt: (config.threadReceipts ?? []).find((r) => r.threadId === gate.threadId),
      };
      if (!resolvedRecovery.configureReceipt && !args.noAcpBridge && hasAcpMcpBridgeEnv({ acpNode: args.acpBin })) {
        const probeSeat = resolvedRecovery.liveThread
          ? recoveryCandidates.find((id) => {
            const seatModel = id === "lunaMax" || id === "lunaApiMax" ? "gpt-6-luna" : (id === "hydrogenHigh" ? "gemini-4-hydrogen" : "deepseek-v4-flash");
            return seatModel === resolvedRecovery.liveThread?.model;
          })
          : recoveryCandidates[0];
        if (probeSeat) {
          resolvedRecovery = resolveThreadAndReceipt({
            args,
            config,
            workflowName: runShow.run.workflow,
            runMode: state.mode,
            round: gate.round,
            gate: waitName,
            seatId: probeSeat,
            threadId: gate.threadId,
            worktree: failedWorker.worktree,
            storedReceipts,
            nowIso,
            maxFreshMinutes,
          });
        }
      }
      const decision = evaluateRecoveryGate({
        runId: args.runId,
        round: gate.round,
        gate: waitName,
        issueKey: state.issueKey,
        failedSeat: failedWorker.seat,
        threadId: gate.threadId,
        worktree: failedWorker.worktree,
        paidRunEnabled,
        paidRemaining,
        evidencePool,
        liveThread: resolvedRecovery.liveThread,
        configureReceipt: resolvedRecovery.configureReceipt,
        strictBound: workflowNamespace(runShow.run.workflow) === "betabattery-team-v25",
        nowIso,
        maxFreshMinutes,
      });
      if (decision.action === "hold") {
        const nextReqs = decision.actionRequest
          ? [...checkpoint.actionRequests.filter((r) => r.requestKey !== decision.actionRequest!.requestKey), decision.actionRequest]
          : checkpoint.actionRequests;
        checkpoint = {
          ...checkpoint,
          status: "paused_hold",
          holdReason: decision.reason,
          holdNeedsUser: true,
          holdGate: waitName,
          actionRequests: nextReqs,
          updatedAt: nowIso,
        };
        saveCheckpoint(checkpointPath, checkpoint);
        actions.push(`hold:${waitName}`);
        return { status: checkpoint.status, actions, checkpoint };
      }
      const sent = sendWorkflowSignal(args, checkpoint, checkpointPath, waitName, gate.round, "recovery", decision.payload);
      checkpoint = sent.checkpoint;
      actions.push(sent.sent ? `signaled:${waitName}` : `deduplicated:${waitName}`);
      if (sent.error || sent.pending) return { status: "active", actions, checkpoint };
      continue;
    }

    if (gate.kind === "worker-evidence") {
      const planned = state.currentPlan?.workers ?? [];
      const expectedWorkers = state.activeRoster.filter((w) => planned.some((p) => p.threadId === w.threadId));
      if (expectedWorkers.length === 0) {
        checkpoint = { ...checkpoint, status: "paused_hold", holdReason: "currentPlan workers missing for worker-evidence", holdNeedsUser: true, holdGate: waitName, updatedAt: nowIso };
        saveCheckpoint(checkpointPath, checkpoint);
        actions.push(`hold:${waitName}`);
        return { status: checkpoint.status, actions, checkpoint };
      }
      const source = state.mode === "smoke" ? "smoke:git-test" : "coordinator:git-test";
      const commands = config.workerVerifyCommands ?? [];
      renewCurrentLease();
      const observations = expectedWorkers.map((w) => inspectWorkerGitAndTests({
        seat: w.seat,
        threadId: w.threadId,
        worktree: w.worktree,
        baseSha: state.baseSha,
        commands,
        source,
      }));
      renewCurrentLease();
      const built = buildWorkerEvidenceSignal({
        runId: args.runId,
        round: gate.round,
        baseSha: state.baseSha,
        expectedWorkers,
        observations,
        nowIso: new Date().toISOString(),
        source,
      });
      const sent = sendWorkflowSignal(args, checkpoint, checkpointPath, waitName, gate.round, "worker-evidence", built.payload);
      checkpoint = sent.checkpoint;
      actions.push(sent.sent ? `signaled:${waitName}` : `deduplicated:${waitName}`);
      if (sent.error || sent.pending) return { status: "active", actions, checkpoint };
      if (!built.ok) {
        checkpoint = {
          ...checkpoint,
          status: "paused_hold",
          holdReason: built.holdReason ?? "worker evidence verification failed",
          holdNeedsUser: true,
          holdGate: waitName,
          updatedAt: new Date().toISOString(),
        };
        saveCheckpoint(checkpointPath, checkpoint);
        return { status: checkpoint.status, actions, checkpoint };
      }
      continue;
    }

    if (gate.kind === "integration") {
      const workerCommits = state.verifiedWorkerCommits ?? [];
      const integrationWorktree = config.integrationWorktree ?? state.leader.worktree;
      const source = state.mode === "smoke" ? "smoke:git-integration" : "coordinator:git-integration";
      const commands = config.integrationVerifyCommands ?? config.workerVerifyCommands ?? [];
      renewCurrentLease();
      const built = integrateAndTest({
        runId: args.runId,
        round: gate.round,
        branch: state.branch,
        baseSha: state.baseSha,
        integrationWorktree,
        mainWorktree: config.mainWorktree,
        workerCommits,
        commands,
        source,
      });
      renewCurrentLease();
      const sent = sendWorkflowSignal(args, checkpoint, checkpointPath, waitName, gate.round, "integration", built.payload);
      checkpoint = sent.checkpoint;
      actions.push(sent.sent ? `signaled:${waitName}` : `deduplicated:${waitName}`);
      if (sent.error || sent.pending) return { status: "active", actions, checkpoint };
      if (!built.ok) {
        checkpoint = {
          ...checkpoint,
          status: "paused_hold",
          holdReason: built.holdReason ?? "integration failed",
          holdNeedsUser: true,
          holdGate: waitName,
          updatedAt: new Date().toISOString(),
        };
        saveCheckpoint(checkpointPath, checkpoint);
        return { status: checkpoint.status, actions, checkpoint };
      }
      continue;
    }

    if (gate.kind === "repo-verified") {
      const expectedSha = state.pendingWait?.expectedCommitSha ?? state.integratedCommitSha ?? "";
      const worktree = config.integrationWorktree ?? state.leader.worktree;
      const branchRes = runGit(worktree, ["rev-parse", "--abbrev-ref", "HEAD"]);
      const headRes = runGit(worktree, ["rev-parse", "HEAD"]);
      const statusRes = runGit(worktree, ["status", "--porcelain"]);
      const dirtyLines = statusRes.stdout === "" ? [] : statusRes.stdout.split("\n").filter((l) => l.trim() !== "");
      const ancRes = expectedSha ? runGit(worktree, ["merge-base", "--is-ancestor", state.baseSha, "HEAD"]) : { ok: false };
      const built = buildRepoVerifiedSignal({
        branch: branchRes.stdout,
        expectedCommitSha: expectedSha,
        headSha: headRes.stdout,
        clean: statusRes.ok && dirtyLines.length === 0,
        ancestryOk: ancRes.ok,
        uncommitted: dirtyLines.length,
      });
      if (!built.ok || !built.payload) {
        checkpoint = {
          ...checkpoint,
          status: "paused_hold",
          holdReason: built.reason ?? "repo verification failed",
          holdNeedsUser: true,
          holdGate: waitName,
          updatedAt: nowIso,
        };
        saveCheckpoint(checkpointPath, checkpoint);
        actions.push(`hold:${waitName}`);
        return { status: checkpoint.status, actions, checkpoint };
      }
      const sent = sendWorkflowSignal(args, checkpoint, checkpointPath, waitName, state.round, "repo-verified", built.payload);
      checkpoint = sent.checkpoint;
      actions.push(sent.sent ? `signaled:${waitName}` : `deduplicated:${waitName}`);
      if (sent.error || sent.pending) return { status: "active", actions, checkpoint };
      continue;
    }
  }
  return { status: checkpoint.status, actions, checkpoint };
}

function sleepMs(ms: number): Promise<void> {
  return new Promise((resolvePromise) => setTimeout(resolvePromise, ms));
}

async function main(): Promise<void> {
  const args = parseArgs(process.argv.slice(2));
  const config: CoordinatorConfig = args.configPath
    ? (JSON.parse(readFileSync(args.configPath, "utf8")) as CoordinatorConfig)
    : {};
  if (args.versionCheck) {
    const runShow = readRunShow(args);
    const namespace = workflowNamespace(runShow.run.workflow);
    console.log(JSON.stringify({ ok: true, runId: args.runId, workflow: runShow.run.workflow, namespace }));
    return;
  }
  mkdirSync(args.stateDir, { recursive: true });
  const lockPath = join(args.stateDir, `${args.runId}.lock`);
  const checkpointPath = join(args.stateDir, `${args.runId}.json`);
  const release = acquireLock(lockPath, args.runId);
  let lease: ReturnType<typeof acquireRunLease>;
  try {
    lease = acquireRunLease(args.stateDir, args.runId);
  } catch (error) {
    release();
    throw error;
  }
  const allActions: string[] = [];
  try {
    if (args.watch) {
      let cycles = 0;
      while (true) {
        cycles += 1;
        lease.renew();
        const result = runOnce(args, config, checkpointPath);
        allActions.push(...result.actions);
        if (
          result.status === "completed"
          || result.status === "stopped"
          || result.status === "cancelled"
          || result.status === "paused_hold"
        ) {
          if (args.json) {
            console.log(JSON.stringify({ ok: true, cycles, status: result.status, actions: allActions, checkpoint: result.checkpoint, ...(args.benchmarkSummary ? { benchmark: benchmarkSummary(checkpointPath, args.runId) } : {}) }, null, 2));
          } else {
            console.log(`[${args.runId}] status=${result.status} actions=${allActions.join(",")}${result.checkpoint.holdReason ? ` hold=${result.checkpoint.holdReason}` : ""}`);
          }
          break;
        }
        if (args.maxCycles !== undefined && cycles >= args.maxCycles) {
          if (args.json) {
            console.log(JSON.stringify({ ok: true, cycles, status: result.status, maxCyclesReached: true, actions: allActions, checkpoint: result.checkpoint, ...(args.benchmarkSummary ? { benchmark: benchmarkSummary(checkpointPath, args.runId) } : {}) }, null, 2));
          } else {
            console.log(`[${args.runId}] maxCycles=${args.maxCycles} reached; status=${result.status}`);
          }
          break;
        }
        await sleepMs(args.pollMs);
      }
    } else {
      lease.renew();
      const result = runOnce(args, config, checkpointPath);
      allActions.push(...result.actions);
      if (args.json) {
        console.log(JSON.stringify({ ok: true, status: result.status, actions: allActions, checkpoint: result.checkpoint, ...(args.benchmarkSummary ? { benchmark: benchmarkSummary(checkpointPath, args.runId) } : {}) }, null, 2));
      } else {
        console.log(`[${args.runId}] status=${result.status} actions=${allActions.join(",")}${result.checkpoint.holdReason ? ` hold=${result.checkpoint.holdReason}` : ""}`);
      }
    }
  } finally {
    lease.release();
    release();
  }
}

main().catch((err) => {
  console.error(String(err));
  process.exit(1);
});
