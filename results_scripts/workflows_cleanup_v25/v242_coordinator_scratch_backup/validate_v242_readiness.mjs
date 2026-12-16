#!/usr/bin/env node
import { execFileSync } from "node:child_process";
import { existsSync, readFileSync, realpathSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const V242_WORKTREE = "/home/zxsun/.t3/worktrees/BetaBattery/fix-t3-v241-autohandoff-e7497b5861a84f4f";
const V242_COMMIT = "eaa0d3b219d8eef551a59bf5ab6880d0db5a7ed4";
const EXPECTED_BASE_SHA = "87f7744a981a3cc4e144297998a3c254321b5947";
const DEPLOYED_V242 = join(process.env.HOME || "", ".t3/workflows/betabattery-team-v242.ts");
const DEPLOYED_V242_MANIFEST = join(process.env.HOME || "", ".t3/workflows/betabattery-team-v242.manifest.json");
const DEPLOYED_V241 = join(process.env.HOME || "", ".t3/workflows/betabattery-team-v241.ts");

const here = dirname(fileURLToPath(import.meta.url));
const payloadDoc = JSON.parse(readFileSync(join(here, "start_payload.json"), "utf8"));
const coordCfg = JSON.parse(readFileSync(join(here, "coordinator_config.json"), "utf8"));

const { SEATS, identifySeat, reviewerAllowed } = await import(`${V242_WORKTREE}/workflows/model-policy.ts`);
const { fetchBoundThreadReceiptViaAcp, hasAcpMcpBridgeEnv } = await import(`${V242_WORKTREE}/scripts/t3_receipt_bridge.ts`);

function runCmd(cmd, args, cwd) {
  return execFileSync(cmd, args, { cwd, encoding: "utf8" }).trim();
}

const checks = [];
const blockers = [];

function record(name, ok, detail) {
  checks.push({ name, ok, detail });
  if (!ok) blockers.push(`${name}: ${typeof detail === "string" ? detail : JSON.stringify(detail)}`);
}

// 1. V2.4.2 branch & parallel deployment
const v242Head = runCmd("git", ["-C", V242_WORKTREE, "rev-parse", "HEAD"]);
record("v242_fix_sha", v242Head === V242_COMMIT, v242Head);
record("v242_deployed_parallel", existsSync(DEPLOYED_V242) && existsSync(DEPLOYED_V242_MANIFEST) && existsSync(DEPLOYED_V241), {
  v242: existsSync(DEPLOYED_V242),
  v242Manifest: existsSync(DEPLOYED_V242_MANIFEST),
  v241Untouched: existsSync(DEPLOYED_V241),
});

// 2. Payload static invariants, baseSha target, & multi-round closure policy
const p = payloadDoc.payload;
const loopPolicy = payloadDoc.loopClosurePolicy ?? {};
record("mode_normal", p.mode === "normal" && p.dryRun === false && p.baseSha === EXPECTED_BASE_SHA, {
  mode: p.mode,
  dryRun: p.dryRun,
  baseSha: p.baseSha,
  expectedBaseSha: EXPECTED_BASE_SHA,
});
record("multiround_loop_policy",
  p.maxRounds === undefined
    && loopPolicy.forbidCloseAfterSingleIntermediateSlice === true
    && loopPolicy.requiredDecisionWhileIncomplete === "continue"
    && String(p.taskId || "").includes("decision=continue"),
  {
    maxRoundsOmitted: p.maxRounds === undefined,
    forbidCloseAfterSingleIntermediateSlice: loopPolicy.forbidCloseAfterSingleIntermediateSlice,
    requiredDecisionWhileIncomplete: loopPolicy.requiredDecisionWhileIncomplete,
  });
record("autoCommentEnabled_false", p.autoCommentEnabled === false, p.autoCommentEnabled);
record("paid_allowance_zero", p.paidRun === false && p.paidCallAllowance === 0 && p.priorConsumedPaidCalls === 0, {
  paidRun: p.paidRun,
  paidCallAllowance: p.paidCallAllowance,
  priorConsumedPaidCalls: p.priorConsumedPaidCalls,
});
record("preflight_empty_no_fabricated_receipts", Array.isArray(p.preflight) && p.preflight.length === 0, p.preflight.length);

// 3. No secrets leaked in prepared configs
const rawFilesText = readFileSync(join(here, "start_payload.json"), "utf8") + readFileSync(join(here, "coordinator_config.json"), "utf8");
const hasSecretPattern = /T3_ACP_MCP_AUTHORIZATION|Bearer\s+[A-Za-z0-9._-]+|sk-[A-Za-z0-9]{10,}|ghp_[A-Za-z0-9]{10,}/i.test(rawFilesText);
record("no_secrets_in_configs", !hasSecretPattern, hasSecretPattern ? "secret pattern found" : "clean");

// 4. Model options exact match against model-policy.ts & distinct cross-family reviewer
const seatMatrixOk = {};
for (const [seatId, sel] of Object.entries(payloadDoc.allowedUnpaidModelSelections)) {
  const identified = identifySeat(sel);
  const policySeat = SEATS[seatId];
  seatMatrixOk[seatId] = identified === seatId && policySeat?.billingPool !== "api";
}
const revAllowed = reviewerAllowed(p.reviewer.seat, p.leader.seat);
const advisorIndependentOfLeader = SEATS[p.advisor.seat]?.model !== SEATS[p.leader.seat]?.model;
const crossFamilyReview = (
  SEATS[p.reviewer.seat]?.family !== SEATS[p.leader.seat]?.family
  && SEATS[p.reviewer.seat]?.family !== SEATS[p.workers[0].seat]?.family
);
record("model_selection_options_exact", Object.values(seatMatrixOk).every(Boolean) && revAllowed.ok, {
  seatMatrixOk,
  reviewerAllowed: revAllowed.ok,
  crossFamilyReview,
  advisorSeat: p.advisor.seat,
  advisorIndependentOfLeader,
  workerSeat: p.workers[0].seat,
});

// 5. Integration worktree & baseSha check (must NOT be mainWorktree)
const intWt = coordCfg.integrationWorktree;
const mainWt = coordCfg.mainWorktree;
const intNotMain = realpathSync(intWt) !== realpathSync(mainWt);
const intBranch = runCmd("git", ["-C", intWt, "rev-parse", "--abbrev-ref", "HEAD"]);
const intHead = runCmd("git", ["-C", intWt, "rev-parse", "HEAD"]);
const intStatus = runCmd("git", ["-C", intWt, "status", "--porcelain"]);
record("integration_worktree_isolated_clean_on_baseSha",
  intNotMain && intBranch === p.branch && intHead === p.baseSha && intStatus === "",
  { intWt, intNotMain, intBranch, expectedBranch: p.branch, intHead, expectedSha: p.baseSha, clean: intStatus === "" });

// 6. Coordinator config: paid disabled, no stale quotaEvidence, verify commands valid
const hasStaleQuotaEvidence = Array.isArray(coordCfg.quotaEvidence) && coordCfg.quotaEvidence.length > 0;
const verifyCmdsValid = Array.isArray(coordCfg.workerVerifyCommands) && coordCfg.workerVerifyCommands.length > 0
  && Array.isArray(coordCfg.integrationVerifyCommands) && coordCfg.integrationVerifyCommands.length > 0;
record("coordinator_config_paid_disabled_and_no_stale_quota",
  coordCfg.paidRunEnabled === false && coordCfg.paidCallAllowance === 0 && !hasStaleQuotaEvidence && verifyCmdsValid,
  {
    paidRunEnabled: coordCfg.paidRunEnabled,
    paidCallAllowance: coordCfg.paidCallAllowance,
    quotaEvidenceCount: Array.isArray(coordCfg.quotaEvidence) ? coordCfg.quotaEvidence.length : 0,
    verifyCmdsValid,
  });

// 7. Dedupe key uniqueness & active run conflict check via t3 workflow list
const runs = JSON.parse(runCmd("t3", ["workflow", "list", "--json"]));
const activeIssue33 = runs.filter((r) =>
  (r.status === "waiting" || r.status === "running")
  && (String(r.title || "").includes("issue33") || String(r.workflow || "").startsWith("betabattery-team-v24")),
).map((r) => ({ runId: r.runId, workflow: r.workflow, status: r.status, title: r.title, detail: r.detail }));
const dedupeKeyCollision = runs.some((r) => String(r.title || "").includes(payloadDoc.dedupeKey));
record("dedupe_key_unique", !dedupeKeyCollision, payloadDoc.dedupeKey);
record("no_active_conflicting_run", activeIssue33.length === 0, activeIssue33);

// 8. Bound threads: non-placeholder, isolated, no active run, clean worktree at baseSha, and real read-only ACP-MCP options readback
const roles = [
  ["leader", p.leader],
  ["advisor", p.advisor],
  ["reviewer", p.reviewer],
  ["worker[0]", p.workers[0]],
];
const seenThreads = new Set();
const seenWorktrees = new Set([realpathSync(mainWt), realpathSync(intWt)]);
const acpAvailable = hasAcpMcpBridgeEnv();
const busyStatuses = new Set(["running", "starting", "preparing", "queued"]);
const slotDetails = {};
let allSlotsValid = true;

for (const [role, entry] of roles) {
  const hasPlaceholder = String(entry.threadId).includes("<REPLACE")
    || String(entry.threadId).includes("<UNBOUND")
    || String(entry.worktree).includes("<REPLACE")
    || String(entry.seat).includes("<REPLACE");
  if (hasPlaceholder) {
    allSlotsValid = false;
    slotDetails[role] = { ok: false, error: "unresolved placeholder" };
    continue;
  }
  const uniqueThread = !seenThreads.has(entry.threadId);
  seenThreads.add(entry.threadId);
  const wtExists = existsSync(entry.worktree);
  const wtReal = wtExists ? realpathSync(entry.worktree) : "";
  const uniqueWt = wtExists && !seenWorktrees.has(wtReal);
  if (wtExists) seenWorktrees.add(wtReal);

  let live = null;
  try {
    live = JSON.parse(runCmd("t3", ["thread", "show", "--json", "--messages", "0", entry.threadId])).thread;
  } catch (err) {
    allSlotsValid = false;
    slotDetails[role] = { ok: false, error: `t3 thread show failed: ${String(err)}` };
    continue;
  }
  const wtHead = wtExists ? runCmd("git", ["-C", entry.worktree, "rev-parse", "HEAD"]) : "";
  const wtDirty = wtExists ? runCmd("git", ["-C", entry.worktree, "status", "--porcelain"]) : "missing";
  const expectedSeat = SEATS[entry.seat];
  const liveOk = Boolean(
    live
    && live.activeRunId === null
    && !busyStatuses.has(live.status)
    && live.snoozed === false
    && live.worktreePath === entry.worktree
    && expectedSeat
    && live.providerInstanceId === expectedSeat.instanceId
    && live.model === expectedSeat.model
    && uniqueThread
    && uniqueWt
    && wtHead === p.baseSha
    && wtDirty === "",
  );

  let acpReadbackOk = false;
  let acpOptions = null;
  let acpError = null;
  if (acpAvailable) {
    const probed = fetchBoundThreadReceiptViaAcp({
      runId: "readiness-check-r5-loop",
      round: 0,
      gate: `verify/${role}/0`,
      seatId: entry.seat,
      threadId: entry.threadId,
      worktree: entry.worktree,
    });
    acpReadbackOk = probed.ok;
    acpOptions = probed.receipt?.modelSelection?.options ?? null;
    acpError = probed.error ?? null;
  } else {
    acpError = "ACP-MCP env absent";
  }

  const slotOk = liveOk && acpReadbackOk;
  if (!slotOk) allSlotsValid = false;
  slotDetails[role] = {
    ok: slotOk,
    seat: entry.seat,
    threadId: entry.threadId,
    status: live?.status,
    activeRunId: live?.activeRunId,
    runCount: live?.runCount,
    worktree: entry.worktree,
    wtHead,
    wtClean: wtDirty === "",
    uniqueThread,
    uniqueWt,
    acpReadbackOk,
    acpOptions,
    ...(acpError ? { acpError } : {}),
  };
}

record("all_threads_bound_and_verified_readonly", allSlotsValid, slotDetails);

console.log(JSON.stringify({
  readyToStartNormalRun: blockers.length === 0,
  checks,
  blockers,
  acpEnvInCurrentShell: {
    T3_ACP_MCP_NODE: Boolean(process.env.T3_ACP_MCP_NODE),
    T3_ACP_MCP_ENDPOINT: Boolean(process.env.T3_ACP_MCP_ENDPOINT),
    T3_ACP_MCP_AUTHORIZATION: Boolean(process.env.T3_ACP_MCP_AUTHORIZATION),
  },
}, null, 2));
