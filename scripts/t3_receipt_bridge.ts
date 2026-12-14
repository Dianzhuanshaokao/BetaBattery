#!/usr/bin/env node
// Narrow, read-only, durable receipt bridge for known BetaBattery team workflow namespaces.
// Uses the official T3 ACP-MCP bridge (acp-mcp-call) to obtain read-only
// t3_thread_configure + t3_thread_read receipts on demand, validates bindings
// (runId, round, gate, seatId, threadId, worktree, options, freshness),
// deduplicates in a durable ledger, and publishes valid receipts to T3 store.
// Never modifies threads, never writes secrets, never scans ~/.t3/userdata.

import { execFileSync } from "node:child_process";
import {
  closeSync,
  existsSync,
  mkdirSync,
  openSync,
  readFileSync,
  renameSync,
  unlinkSync,
  writeFileSync,
} from "node:fs";
import { hostname } from "node:os";
import { join, resolve } from "node:path";
import { pathToFileURL } from "node:url";
import {
  bridgeLedgerKey,
  buildBoundReceiptFromAcp,
  classifyWaitGate,
  findActiveWaitingSteps,
  receiptStoreKey,
  resolveExpectedTargetForGate,
  validateBoundThreadReceipt,
  validateBoundThreadReceiptV25,
  type BoundReceiptLedgerEntry,
  type CoordinatorStateSnapshot,
  type LiveThreadInfo,
  type ReceiptBridgeCheckpoint,
  type T3RunShowSnapshot,
  type VerifiedThreadReceipt,
} from "../workflows/coordinator-core.ts";
import { freshnessDecision, workflowNamespace } from "../workflows/team-runtime.ts";

export interface AcpBridgeOptions {
  acpNode?: string;
  acpEntrypoint?: string;
  t3Bin?: string;
  baseDir?: string;
  maxFreshMinutes?: number;
}

export function hasAcpMcpBridgeEnv(opts: AcpBridgeOptions = {}): boolean {
  const nodeBin = opts.acpNode ?? process.env.T3_ACP_MCP_NODE ?? "";
  const endpoint = process.env.T3_ACP_MCP_ENDPOINT ?? "";
  const auth = process.env.T3_ACP_MCP_AUTHORIZATION ?? "";
  if (opts.acpNode) {
    // Explicit override (e.g., isolated test harness executable)
    return nodeBin.trim() !== "";
  }
  return nodeBin.trim() !== "" && endpoint.trim() !== "" && auth.trim() !== "";
}

export function callAcpMcpReadOnly(
  toolName: "t3_thread_configure" | "t3_thread_read",
  payload: Record<string, unknown>,
  opts: AcpBridgeOptions = {},
): unknown {
  if (toolName === "t3_thread_configure" && "modelSelection" in payload) {
    throw new Error("Refusing write call: receipt bridge only permits read-only t3_thread_configure");
  }
  const acpNode = opts.acpNode ?? process.env.T3_ACP_MCP_NODE;
  if (!acpNode) {
    throw new Error("T3_ACP_MCP_NODE is unavailable outside a T3 ACP-MCP session");
  }
  const entrypoint = opts.acpEntrypoint ?? process.env.T3_ACP_MCP_ENTRYPOINT;
  const cmdArgs = [
    ...(entrypoint ? [entrypoint] : []),
    "acp-mcp-call",
    toolName,
    JSON.stringify(payload),
  ];
  const env = opts.acpNode
    ? process.env
    : { ...process.env, ELECTRON_RUN_AS_NODE: "1" };
  const stdout = execFileSync(acpNode, cmdArgs, { encoding: "utf8", env });
  const parsed = JSON.parse(stdout) as { isError?: boolean; content?: unknown; structuredContent?: unknown };
  if (parsed && parsed.isError === true) {
    throw new Error(`ACP-MCP tool ${toolName} returned isError=true: ${stdout.slice(0, 300)}`);
  }
  return parsed;
}

export function fetchBoundThreadReceiptViaAcp(input: {
  runId: string;
  round: number;
  gate: string;
  seatId: string;
  threadId: string;
  worktree: string;
  nowIso?: string;
  maxFreshMinutes?: number;
  acpOptions?: AcpBridgeOptions;
}): { ok: boolean; receipt?: VerifiedThreadReceipt; liveThread?: LiveThreadInfo; error?: string } {
  const nowIso = input.nowIso ?? new Date().toISOString();
  const maxFreshMinutes = input.maxFreshMinutes ?? input.acpOptions?.maxFreshMinutes ?? 60;
  try {
    const configureResponse = callAcpMcpReadOnly("t3_thread_configure", { threadId: input.threadId }, input.acpOptions);
    const readResponse = callAcpMcpReadOnly("t3_thread_read", { threadId: input.threadId, limit: 1 }, input.acpOptions);
    return buildBoundReceiptFromAcp({
      runId: input.runId,
      round: input.round,
      gate: input.gate,
      seatId: input.seatId,
      expectedThreadId: input.threadId,
      expectedWorktree: input.worktree,
      configureResponse,
      readResponse,
      nowIso,
      maxFreshMinutes,
    });
  } catch (error) {
    return { ok: false, error: String(error) };
  }
}

function isPidAlive(pid: number): boolean {
  if (!Number.isInteger(pid) || pid <= 0) return false;
  try {
    process.kill(pid, 0);
    return true;
  } catch (error) {
    return (error as { code?: string }).code === "EPERM";
  }
}

function acquireBridgeLock(lockPath: string, runId: string): () => void {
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
        try { unlinkSync(lockPath); } catch { /* ignore */ }
      };
    } catch (error) {
      if ((error as { code?: string }).code !== "EEXIST") throw error;
      let existingPid = -1;
      try {
        const raw = JSON.parse(readFileSync(lockPath, "utf8")) as { pid?: number };
        existingPid = typeof raw.pid === "number" ? raw.pid : -1;
      } catch {
        existingPid = -1;
      }
      if (existingPid !== process.pid && isPidAlive(existingPid)) {
        throw new Error(`Receipt bridge lock held by active PID ${existingPid} for run ${runId}`);
      }
      try { unlinkSync(lockPath); } catch { /* ignore */ }
    }
  }
  throw new Error(`Failed to acquire receipt bridge lock for run ${runId}`);
}

export function loadBridgeCheckpoint(path: string, runId: string): ReceiptBridgeCheckpoint {
  if (!existsSync(path)) {
    return { version: 1, runId, entries: {}, updatedAt: new Date().toISOString() };
  }
  const parsed = JSON.parse(readFileSync(path, "utf8")) as ReceiptBridgeCheckpoint;
  if (parsed.runId !== runId) {
    throw new Error(`Bridge checkpoint runId mismatch: ${parsed.runId} != ${runId}`);
  }
  return parsed;
}

export function saveBridgeCheckpoint(path: string, cp: ReceiptBridgeCheckpoint): void {
  const tmp = `${path}.tmp.${process.pid}`;
  writeFileSync(tmp, JSON.stringify(cp, null, 2) + "\n", "utf8");
  renameSync(tmp, path);
}

function runT3Cli(subArgs: string[], opts: AcpBridgeOptions): string {
  const t3Bin = opts.t3Bin ?? process.env.T3_BIN ?? "t3";
  const full = [...subArgs];
  if (opts.baseDir) full.push("--base-dir", opts.baseDir);
  return execFileSync(t3Bin, full, { encoding: "utf8" });
}

export function publishReceiptToStore(
  workflowName: string,
  receipt: VerifiedThreadReceipt,
  opts: AcpBridgeOptions,
): string {
  const key = receiptStoreKey(workflowName, receipt.runId ?? "", receipt.round ?? 0, receipt.gate ?? "");
  runT3Cli(["workflow", "store", "set", key, JSON.stringify(JSON.stringify(receipt))], opts);
  return key;
}

export function ensureBoundReceiptWithLedger(input: {
  workflowName: string;
  runId: string;
  round: number;
  gate: string;
  seatId: string;
  threadId: string;
  worktree: string;
  stateDir: string;
  publishStore?: boolean;
  nowIso?: string;
  maxFreshMinutes?: number;
  acpOptions?: AcpBridgeOptions;
}): {
  ok: boolean;
  deduplicated: boolean;
  receipt?: VerifiedThreadReceipt;
  liveThread?: LiveThreadInfo;
  storeKey?: string;
  error?: string;
} {
  const nowIso = input.nowIso ?? new Date().toISOString();
  const maxFreshMinutes = input.maxFreshMinutes ?? 60;
  mkdirSync(input.stateDir, { recursive: true });
  const cpPath = join(input.stateDir, `${input.runId}.bridge.json`);
  const cp = loadBridgeCheckpoint(cpPath, input.runId);
  const strictReceipt = input.workflowName === "betabattery-team-v25";
  const key = bridgeLedgerKey(input.runId, input.round, input.gate, input.threadId, input.seatId);
  const existing = cp.entries[key];
  if (existing && existing.ok && existing.receipt) {
    if (input.publishStore === true && existing.publishedToStore !== true) {
      try {
        // Retry publication of the exact durable value before considering a
        // refresh. A failed publish must never turn into a cache hit/skip.
        const storeKey = publishReceiptToStore(input.workflowName, existing.receipt, input.acpOptions ?? {});
        cp.entries[key] = { ...existing, publishedToStore: true };
        cp.updatedAt = nowIso;
        saveBridgeCheckpoint(cpPath, cp);
        return { ok: true, deduplicated: true, receipt: existing.receipt, storeKey };
      } catch (error) {
        return { ok: false, deduplicated: true, receipt: existing.receipt, error: `receipt store publish failed: ${String(error)}` };
      }
    }
    const validate = strictReceipt ? validateBoundThreadReceiptV25 : validateBoundThreadReceipt;
    const stillValid = validate(existing.receipt, {
      runId: input.runId,
      round: input.round,
      gate: input.gate,
      seatId: input.seatId,
      threadId: input.threadId,
      worktree: input.worktree,
      nowIso,
      maxFreshMinutes,
    });
    if (stillValid.ok && stillValid.normalized) {
      return {
        ok: true,
        deduplicated: true,
        receipt: existing.receipt,
      };
    }
  }

  const fetched = fetchBoundThreadReceiptViaAcp({
    runId: input.runId,
    round: input.round,
    gate: input.gate,
    seatId: input.seatId,
    threadId: input.threadId,
    worktree: input.worktree,
    nowIso,
    maxFreshMinutes,
    acpOptions: input.acpOptions,
  });

  const entry: BoundReceiptLedgerEntry = {
    key,
    runId: input.runId,
    round: input.round,
    gate: input.gate,
    seatId: input.seatId,
    threadId: input.threadId,
    worktree: input.worktree,
    ok: fetched.ok,
    ...(fetched.error ? { error: fetched.error } : {}),
    ...(fetched.receipt ? { receipt: fetched.receipt } : {}),
    publishedToStore: false,
    observedAt: nowIso,
  };
  cp.entries[key] = entry;
  cp.updatedAt = nowIso;
  saveBridgeCheckpoint(cpPath, cp);

  let storeKey: string | undefined;
  if (fetched.ok && fetched.receipt && input.publishStore) {
    try {
      storeKey = publishReceiptToStore(input.workflowName, fetched.receipt, input.acpOptions ?? {});
      cp.entries[key] = { ...entry, publishedToStore: true };
      cp.updatedAt = nowIso;
      saveBridgeCheckpoint(cpPath, cp);
    } catch (error) {
      return {
        ok: false,
        deduplicated: false,
        receipt: fetched.receipt,
        liveThread: fetched.liveThread,
        error: `receipt store publish failed: ${String(error)}`,
      };
    }
  }
  return {
    ok: fetched.ok,
    deduplicated: false,
    receipt: fetched.receipt,
    liveThread: fetched.liveThread,
    storeKey,
    error: fetched.error,
  };
}

function readRunAndState(runId: string, opts: AcpBridgeOptions): {
  runShow: T3RunShowSnapshot;
  state?: CoordinatorStateSnapshot;
} {
  const runShow = JSON.parse(runT3Cli(["workflow", "show", "--json", runId], opts)) as T3RunShowSnapshot;
  const prefix = `${workflowNamespace(runShow.run.workflow)}/${runId}/`;
  const entries = JSON.parse(runT3Cli(["workflow", "store", "list", "--json", prefix], opts)) as { key: string; value: unknown }[];
  const stateEntry = entries.find((e) => e.key === `${prefix}state` && typeof e.value === "string");
  const state = stateEntry ? (JSON.parse(stateEntry.value as string) as CoordinatorStateSnapshot) : undefined;
  return { runShow, state };
}

function bridgePassForRun(input: {
  runId: string;
  stateDir: string;
  maxFreshMinutes: number;
  acpOptions: AcpBridgeOptions;
}): { status: string; action: string; detail?: unknown } {
  const { runShow, state } = readRunAndState(input.runId, input.acpOptions);
  if (runShow.run.status === "completed" || runShow.run.status === "stopped" || runShow.run.status === "cancelled") {
    return { status: runShow.run.status, action: "terminal" };
  }
  if (runShow.run.status !== "waiting") {
    return { status: runShow.run.status, action: "active" };
  }
  if (!state) {
    return { status: "hold", action: "missing-state" };
  }
  const waits = findActiveWaitingSteps(runShow);
  if (waits.length === 0) return { status: "active", action: "no-wait" };
  const waitName = waits[0].name;
  const gate = classifyWaitGate(waitName, state);
  if (gate.kind !== "verify") {
    return { status: "waiting", action: `skip:${gate.kind}`, detail: { waitName } };
  }
  const target = resolveExpectedTargetForGate(gate, state);
  if ("error" in target) {
    return { status: "hold", action: "target-error", detail: target };
  }
  const res = ensureBoundReceiptWithLedger({
    workflowName: runShow.run.workflow,
    runId: input.runId,
    round: target.round,
    gate: waitName,
    seatId: target.seat,
    threadId: target.threadId,
    worktree: target.worktree,
    stateDir: input.stateDir,
    publishStore: true,
    maxFreshMinutes: input.maxFreshMinutes,
    acpOptions: input.acpOptions,
  });
  return {
    status: res.ok ? "refreshed" : "hold",
    action: res.deduplicated ? `deduplicated:${waitName}` : (res.ok ? `published:${waitName}` : `failed:${waitName}`),
    detail: res,
  };
}

function parseCliArgs(argv: string[]) {
  let runId = "";
  let probeThread = "";
  let seatId = "";
  let worktree = "";
  let round = 0;
  let gate = "verify/probe/0";
  let stateDir = "";
  let once = false;
  let watch = false;
  let pollMs = 2000;
  let maxCycles: number | undefined;
  let maxFreshMinutes = 60;
  let t3Bin = process.env.T3_BIN || "t3";
  let acpNode: string | undefined;
  let baseDir: string | undefined;
  let json = false;

  for (let i = 0; i < argv.length; i++) {
    const arg = argv[i];
    if (arg === "--run" && argv[i + 1]) runId = argv[++i];
    else if (arg === "--probe-thread" && argv[i + 1]) probeThread = argv[++i];
    else if (arg === "--seat" && argv[i + 1]) seatId = argv[++i];
    else if (arg === "--worktree" && argv[i + 1]) worktree = argv[++i];
    else if (arg === "--round" && argv[i + 1]) round = Number(argv[++i]);
    else if (arg === "--gate" && argv[i + 1]) gate = argv[++i];
    else if (arg === "--state-dir" && argv[i + 1]) stateDir = argv[++i];
    else if (arg === "--once") once = true;
    else if (arg === "--watch") watch = true;
    else if (arg === "--poll-ms" && argv[i + 1]) pollMs = Number(argv[++i]);
    else if (arg === "--max-cycles" && argv[i + 1]) maxCycles = Number(argv[++i]);
    else if (arg === "--max-fresh-minutes" && argv[i + 1]) maxFreshMinutes = Number(argv[++i]);
    else if (arg === "--t3-bin" && argv[i + 1]) t3Bin = argv[++i];
    else if (arg === "--acp-bin" && argv[i + 1]) acpNode = argv[++i];
    else if (arg === "--base-dir" && argv[i + 1]) baseDir = argv[++i];
    else if (arg === "--json") json = true;
    else if (arg === "--help" || arg === "-h") {
      console.log([
        "Usage:",
        "  node scripts/t3_receipt_bridge.ts --run <runId> [--once | --watch] [--state-dir <dir>] [--json]",
        "  node scripts/t3_receipt_bridge.ts --probe-thread <threadId> --seat <seatId> --worktree <abs> [--run <id>] [--round <n>] [--gate <gate>] [--json]",
      ].join("\n"));
      process.exit(0);
    } else {
      throw new Error(`Unknown argument: ${arg}`);
    }
  }
  if (!stateDir) {
    const t3Home = process.env.T3CODE_HOME || process.env.T3_HOME || join(process.env.HOME || ".", ".t3");
    stateDir = join(t3Home, "caches", "betabattery-coordinator");
  }
  if (!once && !watch) once = true;
  return {
    runId, probeThread, seatId, worktree, round, gate,
    stateDir: resolve(stateDir), once, watch, pollMs, maxCycles, maxFreshMinutes,
    t3Bin, acpNode, baseDir, json,
  };
}

function sleepMs(ms: number): Promise<void> {
  return new Promise((resolvePromise) => setTimeout(resolvePromise, ms));
}

async function main(): Promise<void> {
  const args = parseCliArgs(process.argv.slice(2));
  const acpOptions: AcpBridgeOptions = {
    acpNode: args.acpNode,
    t3Bin: args.t3Bin,
    baseDir: args.baseDir,
    maxFreshMinutes: args.maxFreshMinutes,
  };
  if (args.probeThread) {
    if (!args.seatId || !args.worktree) {
      throw new Error("--probe-thread requires --seat and --worktree");
    }
    const effectiveRunId = args.runId || "readonly-probe";
    if (!hasAcpMcpBridgeEnv(acpOptions)) {
      throw new Error("T3 ACP-MCP bridge environment (T3_ACP_MCP_NODE / T3_ACP_MCP_ENDPOINT / T3_ACP_MCP_AUTHORIZATION) is absent");
    }
    const res = ensureBoundReceiptWithLedger({
      workflowName: "betabattery-team-v242",
      runId: effectiveRunId,
      round: args.round,
      gate: args.gate,
      seatId: args.seatId,
      threadId: args.probeThread,
      worktree: args.worktree,
      stateDir: args.stateDir,
      publishStore: false,
      maxFreshMinutes: args.maxFreshMinutes,
      acpOptions,
    });
    if (args.json) {
      console.log(JSON.stringify(res, null, 2));
    } else {
      console.log(`[probe] ok=${res.ok} deduplicated=${res.deduplicated}${res.error ? ` error=${res.error}` : ""}`);
    }
    process.exit(res.ok ? 0 : 2);
  }

  if (!/^[A-Za-z0-9._:-]+$/.test(args.runId)) {
    throw new Error("--run <runId> or --probe-thread <threadId> is required");
  }
  if (!hasAcpMcpBridgeEnv(acpOptions)) {
    throw new Error("T3 ACP-MCP bridge environment (T3_ACP_MCP_NODE / T3_ACP_MCP_ENDPOINT / T3_ACP_MCP_AUTHORIZATION) is absent");
  }
  mkdirSync(args.stateDir, { recursive: true });
  const release = acquireBridgeLock(join(args.stateDir, `${args.runId}.bridge.lock`), args.runId);
  try {
    if (args.watch) {
      let cycles = 0;
      while (true) {
        cycles += 1;
        const out = bridgePassForRun({
          runId: args.runId,
          stateDir: args.stateDir,
          maxFreshMinutes: args.maxFreshMinutes,
          acpOptions,
        });
        if (out.status === "completed" || out.status === "stopped" || out.status === "cancelled" || out.status === "hold") {
          if (args.json) console.log(JSON.stringify({ cycles, ...out }, null, 2));
          else console.log(`[bridge ${args.runId}] status=${out.status} action=${out.action}`);
          break;
        }
        if (args.maxCycles !== undefined && cycles >= args.maxCycles) {
          if (args.json) console.log(JSON.stringify({ cycles, maxCyclesReached: true, ...out }, null, 2));
          else console.log(`[bridge ${args.runId}] maxCycles=${args.maxCycles} status=${out.status}`);
          break;
        }
        await sleepMs(args.pollMs);
      }
    } else {
      const out = bridgePassForRun({
        runId: args.runId,
        stateDir: args.stateDir,
        maxFreshMinutes: args.maxFreshMinutes,
        acpOptions,
      });
      if (args.json) console.log(JSON.stringify(out, null, 2));
      else console.log(`[bridge ${args.runId}] status=${out.status} action=${out.action}`);
    }
  } finally {
    release();
  }
}

if (process.argv[1] && import.meta.url === pathToFileURL(resolve(process.argv[1])).href) {
  main().catch((err) => {
    console.error(String(err));
    process.exit(1);
  });
}
