#!/usr/bin/env node
// Single independent durable coordinator for betabattery-team-v242.
// Drives verified thread checks, quota preflight checks, real git+test worker
// evidence, isolated git integration + tests, and bounded recovery without
// relying on the user's main session. Never fabricates Git, test, or quota evidence.

import { createHash } from "node:crypto";
import { execFileSync, spawnSync } from "node:child_process";
import {
  closeSync,
  existsSync,
  mkdirSync,
  openSync,
  readFileSync,
  realpathSync,
  renameSync,
  unlinkSync,
  writeFileSync,
} from "node:fs";
import { hostname } from "node:os";
import { join, resolve } from "node:path";
import {
  buildIntegrationSignal,
  buildRepoVerifiedSignal,
  buildWorkerEvidenceSignal,
  canonicalSignalId,
  classifyWaitGate,
  createInitialCheckpoint,
  evaluatePreflightGate,
  evaluateRecoveryGate,
  evaluateVerifyGate,
  findActiveWaitingSteps,
  hasSentForWait,
  hasSentSignal,
  receiptStoreKey,
  recordSentSignal,
  resolveExpectedTargetForGate,
  validateBoundThreadReceipt,
  type CoordinatorCheckpoint,
  type CoordinatorStateSnapshot,
  type GitWorkerObservation,
  type LiveThreadInfo,
  type T3RunShowSnapshot,
  type VerifiedThreadReceipt,
} from "../workflows/coordinator-core.ts";
import {
  ensureBoundReceiptWithLedger,
  hasAcpMcpBridgeEnv,
} from "./t3_receipt_bridge.ts";
import { parsePaidState } from "../workflows/team-runtime.ts";
import type { QuotaEvidence } from "../workflows/quota-evidence.ts";
import type { VerifiedWorkerTest } from "../workflows/team-loop.ts";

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
}

interface CliArgs {
  runId: string;
  stateDir: string;
  configPath?: string;
  once: boolean;
  watch: boolean;
  pollMs: number;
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
  let pollMs = 2000;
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
        "  --poll-ms <ms>            Poll interval in --watch mode (default 2000)",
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
  return {
    runId, stateDir: resolve(stateDir), configPath, once, watch, pollMs, maxCycles,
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
} {
  const prefix = workflowName === "betabattery-team-v241"
    ? `betabattery/team-v241/${args.runId}/`
    : `betabattery/team-v242/${args.runId}/`;
  const out = runT3(args, ["workflow", "store", "list", "--json", prefix]);
  const entries = JSON.parse(out) as { key: string; value: unknown }[];
  let state: CoordinatorStateSnapshot | undefined;
  const storedQuota: QuotaEvidence[] = [];
  const storedReceipts: Record<string, VerifiedThreadReceipt> = {};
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
    }
  }
  return { state, storedQuota, storedReceipts, paidUsed };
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
    const valid = validateBoundThreadReceipt(candidate, {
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
): { sent: boolean; deduplicated: boolean; checkpoint: CoordinatorCheckpoint } {
  const digest = sha256Hex(payload).slice(0, 16);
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

function runOnce(args: CliArgs, config: CoordinatorConfig, checkpointPath: string): {
  status: CoordinatorCheckpoint["status"];
  actions: string[];
  checkpoint: CoordinatorCheckpoint;
} {
  const maxFreshMinutes = config.maxFreshMinutes ?? 60;
  let runShow = readRunShow(args);
  let checkpoint = loadCheckpoint(checkpointPath, args.runId, runShow.run.workflow);
  const actions: string[] = [];

  for (let pass = 0; pass < 32; pass++) {
    runShow = readRunShow(args);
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
    const { state, storedQuota, storedReceipts, paidUsed } = readStoreEntries(args, runShow.run.workflow);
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

    const waitStep = waitingSteps[0];
    const waitName = waitStep.name;

    if (hasSentForWait(checkpoint, waitName) !== undefined) {
      // Wait already signaled by us and still shown waiting (eventual delivery lag) -> stop pass cleanly.
      actions.push(`deduplicated:${waitName}`);
      return { status: checkpoint.status, actions, checkpoint };
    }

    const gate = classifyWaitGate(waitName, state);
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
      const observations = expectedWorkers.map((w) => inspectWorkerGitAndTests({
        seat: w.seat,
        threadId: w.threadId,
        worktree: w.worktree,
        baseSha: state.baseSha,
        commands,
        source,
      }));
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
      const sent = sendWorkflowSignal(args, checkpoint, checkpointPath, waitName, gate.round, "integration", built.payload);
      checkpoint = sent.checkpoint;
      actions.push(sent.sent ? `signaled:${waitName}` : `deduplicated:${waitName}`);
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
  mkdirSync(args.stateDir, { recursive: true });
  const lockPath = join(args.stateDir, `${args.runId}.lock`);
  const checkpointPath = join(args.stateDir, `${args.runId}.json`);
  const release = acquireLock(lockPath, args.runId);
  const allActions: string[] = [];
  try {
    if (args.watch) {
      let cycles = 0;
      while (true) {
        cycles += 1;
        const result = runOnce(args, config, checkpointPath);
        allActions.push(...result.actions);
        if (
          result.status === "completed"
          || result.status === "stopped"
          || result.status === "cancelled"
          || result.status === "paused_hold"
        ) {
          if (args.json) {
            console.log(JSON.stringify({ ok: true, cycles, status: result.status, actions: allActions, checkpoint: result.checkpoint }, null, 2));
          } else {
            console.log(`[${args.runId}] status=${result.status} actions=${allActions.join(",")}${result.checkpoint.holdReason ? ` hold=${result.checkpoint.holdReason}` : ""}`);
          }
          break;
        }
        if (args.maxCycles !== undefined && cycles >= args.maxCycles) {
          if (args.json) {
            console.log(JSON.stringify({ ok: true, cycles, status: result.status, maxCyclesReached: true, actions: allActions, checkpoint: result.checkpoint }, null, 2));
          } else {
            console.log(`[${args.runId}] maxCycles=${args.maxCycles} reached; status=${result.status}`);
          }
          break;
        }
        await sleepMs(args.pollMs);
      }
    } else {
      const result = runOnce(args, config, checkpointPath);
      allActions.push(...result.actions);
      if (args.json) {
        console.log(JSON.stringify({ ok: true, status: result.status, actions: allActions, checkpoint: result.checkpoint }, null, 2));
      } else {
        console.log(`[${args.runId}] status=${result.status} actions=${allActions.join(",")}${result.checkpoint.holdReason ? ` hold=${result.checkpoint.holdReason}` : ""}`);
      }
    }
  } finally {
    release();
  }
}

main().catch((err) => {
  console.error(String(err));
  process.exit(1);
});
