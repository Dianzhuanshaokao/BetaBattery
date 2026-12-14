// Pure Slurm-to-T3 bridge planning. It never submits, cancels or polls in a loop.
// The external controller runs the printed command, verifies a terminal state, then signals T3.

export interface SlurmCapabilities {
  sacct: boolean;
  squeueWait: boolean;
}

export type SlurmPlan =
  | { ok: true; method: "sacct" | "squeue-wait"; command: string[]; note: string }
  | { ok: false; error: string };

const TERMINAL = new Set(["COMPLETED", "FAILED", "CANCELLED", "TIMEOUT", "OUT_OF_MEMORY", "NODE_FAIL", "PREEMPTED", "BOOT_FAIL", "DEADLINE"]);

export function parseJobId(input: unknown): { ok: boolean; jobId?: string; error?: string } {
  if (typeof input !== "string") return { ok: false, error: "job id must be a string" };
  const jobId = input.trim();
  if (!/^\d+(?:_\d+)?$/.test(jobId)) return { ok: false, error: "job id must be digits or digits_array, with no shell metacharacters" };
  return { ok: true, jobId };
}

export function terminalVerificationPlan(jobId: string, capabilities: SlurmCapabilities): SlurmPlan {
  const parsed = parseJobId(jobId);
  if (!parsed.ok || parsed.jobId === undefined) return { ok: false, error: parsed.error ?? "invalid job id" };
  if (!capabilities.sacct) {
    return { ok: false, error: "sacct is unavailable; refuse to guess terminal state from squeue or model output" };
  }
  return {
    ok: true,
    method: "sacct",
    command: ["sacct", "-n", "-P", "-j", parsed.jobId, "--format=JobIDRaw,State,ExitCode"],
    note: "run once; map only terminal states; then signal T3 with the parsed result",
  };
}

export function ordinaryWaitPlan(jobId: string, capabilities: SlurmCapabilities): SlurmPlan {
  const parsed = parseJobId(jobId);
  if (!parsed.ok || parsed.jobId === undefined) return { ok: false, error: parsed.error ?? "invalid job id" };
  if (!capabilities.squeueWait) {
    return { ok: false, error: "local squeue --wait is not confirmed supported; use the approved global wait rule instead" };
  }
  return {
    ok: true,
    method: "squeue-wait",
    command: ["squeue", "--wait", parsed.jobId],
    note: "only for scheduling/short ordinary waits; terminal verification still requires sacct",
  };
}

export interface SacctRow {
  jobId: string;
  state: string;
  exitCode: string;
  terminal: boolean;
  name?: string;
  jobName?: string;
  comment?: string;
}

export function parseSacctOutput(stdout: string): { ok: boolean; rows?: SacctRow[]; error?: string } {
  if (typeof stdout !== "string" || stdout.trim() === "") return { ok: false, error: "sacct returned no rows" };
  const rows: SacctRow[] = [];
  let header: string[] | undefined;
  for (const line of stdout.split("\n")) {
    const trimmed = line.trim();
    if (trimmed === "") continue;
    const parts = trimmed.split("|");
    const normalized = parts.map((part) => part.trim().toLowerCase().replace(/[^a-z0-9]/g, ""));
    if (normalized.some((part) => part === "jobid" || part === "jobidraw")) {
      header = normalized;
      continue;
    }
    if (parts.length < 3) return { ok: false, error: `malformed sacct row: ${trimmed}` };
    let jobId: string;
    let state: string;
    let exitCode: string;
    let name: string | undefined;
    let comment: string | undefined;
    if (header !== undefined) {
      const at = (names: string[]): string | undefined => {
        const index = header!.findIndex((column) => names.includes(column));
        return index < 0 ? undefined : parts[index]?.trim();
      };
      jobId = at(["jobidraw", "jobid"]) ?? "";
      state = at(["state", "statecompact"]) ?? "";
      exitCode = at(["exitcode"]) ?? "";
      name = at(["jobname", "name"]);
      comment = at(["comment"]);
    } else if (parts.length >= 5) {
      [jobId, name, comment, state, exitCode] = parts.map((part) => part.trim());
    } else {
      [jobId, state, exitCode] = parts.map((part) => part.trim());
    }
    if (!/^\d+(?:_\d+)?(?:\.\w+)?$/.test(jobId)) return { ok: false, error: `malformed job id: ${jobId}` };
    rows.push({ jobId, state, exitCode, terminal: TERMINAL.has(state.split(" ")[0]), ...(name ? { name, jobName: name } : {}), ...(comment ? { comment } : {}) });
  }
  if (rows.length === 0) return { ok: false, error: "sacct returned no parsable rows" };
  return { ok: true, rows };
}

export function bridgeSignalPayload(input: {
  jobId: string;
  state: string;
  exitCode: string;
}): { event: "slurm-terminal"; jobId: string; state: string; exitCode: string; terminal: true } {
  const state = String(input.state).split(" ")[0];
  if (!TERMINAL.has(state)) throw new Error(`refusing to signal a non-terminal Slurm state: ${state}`);
  return { event: "slurm-terminal", jobId: input.jobId, state, exitCode: String(input.exitCode), terminal: true };
}

export function signalCommand(input: { runId: string; waitName: string; payload: unknown }): string[] {
  if (!/^[A-Za-z0-9._:/-]+$/.test(input.runId)) throw new Error("run id contains unsafe characters");
  if (!/^[A-Za-z0-9._:/-]+$/.test(input.waitName)) throw new Error("wait name contains unsafe characters");
  return ["t3", "workflow", "signal", JSON.stringify(input.payload), "--run", input.runId, "--wait", input.waitName];
}

export interface SinfoPartition {
  partition: string;
  state: string;
  cpus: number;
  mem: string;
  memMb?: number;
}

export function parseSinfoOutput(stdout: string): { ok: boolean; partitions?: SinfoPartition[]; error?: string } {
  if (typeof stdout !== "string" || stdout.trim() === "") return { ok: false, error: "sinfo returned no rows" };
  const partitions: SinfoPartition[] = [];
  let header: string[] | undefined;
  for (const line of stdout.split("\n")) {
    const trimmed = line.trim();
    if (!trimmed) continue;
    const parts = (trimmed.includes("|") ? trimmed.split("|") : trimmed.split(/\s+/)).map((part) => part.trim());
    const normalized = parts.map((part) => part.toLowerCase().replace(/[^a-z0-9]/g, ""));
    if (normalized.some((part) => part === "partition" || part === "partitionname")) {
      header = normalized;
      continue;
    }
    let partition: string | undefined;
    let state: string | undefined;
    let cpusText: string | undefined;
    let mem: string | undefined;
    if (header) {
      const at = (names: string[]): string | undefined => {
        const index = header!.findIndex((column) => names.includes(column));
        return index < 0 ? undefined : parts[index];
      };
      partition = at(["partition", "partitionname"]);
      state = at(["avail", "availability", "state"]);
      cpusText = at(["cpus", "cpuspernode", "cpu"]);
      mem = at(["memory", "mem", "memmb"]);
    } else {
      [partition, state, cpusText, mem] = parts;
    }
    if (!partition || !state || !cpusText || !mem) return { ok: false, error: `malformed sinfo row: ${trimmed}` };
    partition = partition.replace(/\*$/, "");
    const cpuParts = cpusText.split("/");
    const cpus = Number(cpuParts[cpuParts.length - 1].replace(/\+$/, ""));
    if (!/^[A-Za-z0-9_.-]+$/.test(partition) || !Number.isFinite(cpus) || cpus < 0) return { ok: false, error: `malformed sinfo partition/cpu field: ${trimmed}` };
    const numericMem = Number(mem.replace(/\+$/, "").replace(/(?:mb|m)$/i, ""));
    partitions.push({ partition, state, cpus, mem, ...(Number.isFinite(numericMem) ? { memMb: numericMem } : {}) });
  }
  if (partitions.length === 0) return { ok: false, error: "sinfo returned no parsable partitions" };
  return { ok: true, partitions };
}

export interface SacctmgrRow {
  cluster: string;
  account: string;
  user: string;
  maxJobs?: string;
  maxWall?: string;
  limits: Record<string, string>;
}

export function parseSacctmgrOutput(stdout: string): { ok: boolean; rows?: SacctmgrRow[]; error?: string } {
  if (typeof stdout !== "string" || stdout.trim() === "") return { ok: false, error: "sacctmgr returned no rows" };
  let header: string[] | undefined;
  const rows: SacctmgrRow[] = [];
  for (const line of stdout.split("\n")) {
    const trimmed = line.trim();
    if (!trimmed) continue;
    const parts = (trimmed.includes("|") ? trimmed.split("|") : trimmed.split(/\s+/)).map((part) => part.trim());
    const normalized = parts.map((part) => part.toLowerCase().replace(/[^a-z0-9]/g, ""));
    if (normalized.includes("cluster") && normalized.includes("account")) {
      header = normalized;
      continue;
    }
    let cluster: string | undefined;
    let account: string | undefined;
    let user: string | undefined;
    let maxJobs: string | undefined;
    let maxWall: string | undefined;
    const limits: Record<string, string> = {};
    if (header) {
      const at = (names: string[]): string | undefined => {
        const index = header!.findIndex((column) => names.includes(column));
        return index < 0 ? undefined : parts[index];
      };
      cluster = at(["cluster"]);
      account = at(["account"]);
      user = at(["user", "username"]);
      for (let index = 0; index < header.length; index += 1) {
        const column = header[index];
        if (/(?:maxjobs|maxsubmitjobs|maxjobsperuser|maxjobsperaccount)/.test(column) || /maxwall/.test(column)) limits[column] = parts[index] ?? "";
      }
      maxJobs = at(["maxjobs", "maxsubmitjobs", "maxjobsperuser", "maxjobsperaccount"]);
      maxWall = at(["maxwall", "maxwalldurationperjob", "maxwallduration"]);
    } else {
      [cluster, account, user, maxJobs, maxWall] = parts;
      if (maxJobs !== undefined) limits.maxjobs = maxJobs;
      if (maxWall !== undefined) limits.maxwall = maxWall;
    }
    if (!cluster || !account || user === undefined) return { ok: false, error: `malformed sacctmgr row: ${trimmed}` };
    rows.push({ cluster, account, user, ...(maxJobs !== undefined ? { maxJobs } : {}), ...(maxWall !== undefined ? { maxWall } : {}), limits });
  }
  if (rows.length === 0) return { ok: false, error: "sacctmgr returned no parsable associations" };
  return { ok: true, rows };
}

export interface SqueueJobRow {
  jobId: string;
  name: string;
  state: string;
  partition: string;
  user: string;
  comment?: string;
}

export function parseSqueueOutput(stdout: string): { ok: boolean; rows?: SqueueJobRow[]; error?: string } {
  if (typeof stdout !== "string" || stdout.trim() === "") return { ok: false, error: "squeue returned no rows" };
  let header: string[] | undefined;
  const rows: SqueueJobRow[] = [];
  for (const line of stdout.split("\n")) {
    const trimmed = line.trim();
    if (!trimmed) continue;
    const parts = (trimmed.includes("|") ? trimmed.split("|") : trimmed.split(/\s+/)).map((part) => part.trim());
    const normalized = parts.map((part) => part.toLowerCase().replace(/[^a-z0-9]/g, ""));
    if (normalized.some((part) => part === "jobid" || part === "jobidraw")) {
      header = normalized;
      continue;
    }
    let jobId: string | undefined;
    let name: string | undefined;
    let state: string | undefined;
    let partition: string | undefined;
    let user: string | undefined;
    let comment: string | undefined;
    if (header) {
      const at = (names: string[]): string | undefined => {
        const index = header!.findIndex((column) => names.includes(column));
        return index < 0 ? undefined : parts[index];
      };
      jobId = at(["jobid", "jobidraw"]);
      name = at(["name", "jobname"]);
      state = at(["state", "statecompact"]);
      partition = at(["partition"]);
      user = at(["user", "username"]);
      comment = at(["comment"]);
    } else {
      [jobId, name, state, partition, user, comment] = parts;
    }
    if (!jobId || !/^\d+(?:_(?:\d+|\[[0-9,%:-]+\])|\+\d+)?$/.test(jobId) || !name || !state || !partition || !user) return { ok: false, error: `malformed squeue row: ${trimmed}` };
    rows.push({ jobId, name, state, partition, user, ...(comment !== undefined ? { comment } : {}) });
  }
  if (rows.length === 0) return { ok: false, error: "squeue returned no parsable jobs" };
  return { ok: true, rows };
}

export interface SlurmResourceContract {
  maxJobsPerRound: number;
  maxWallMinutes: number;
  sealedDatasets?: readonly string[];
  sealedCellIds?: readonly number[];
}

export interface SlurmClusterInfo {
  partitions: readonly SinfoPartition[];
}

export interface SlurmSubmissionRequest {
  partition: string;
  nodes: number;
  ntasks: number;
  cpusPerTask: number;
  noRequeue: boolean;
  parsable: boolean;
  memZeroOrOmitted: boolean;
  env: Record<string, string>;
  preregistered: boolean;
  jobName: string;
  comment: string;
  outputPath: string;
  logPath?: string;
  errorPath?: string;
  scriptPath?: string;
  outputPathUnique?: boolean;
  existingOutputPaths?: readonly string[];
  outputExists: boolean;
  atomicStaging: boolean;
  estimatedWallMinutes: number;
  submittedJobsInRound: number;
  inputPaths?: unknown;
  aliases?: unknown;
  resolvedPaths?: unknown;
  datasets?: unknown;
  targets?: unknown;
  dataPaths?: unknown;
  [field: string]: unknown;
}

export function normalizePathSegments(value: string): string {
  const absolute = value.replace(/\\/g, "/").startsWith("/");
  const segments: string[] = [];
  for (const segment of value.replace(/\\/g, "/").split("/")) {
    if (segment === "" || segment === ".") continue;
    if (segment === "..") {
      if (segments.length > 0 && segments[segments.length - 1] !== "..") segments.pop();
      else if (!absolute) segments.push("..");
    } else {
      segments.push(segment);
    }
  }
  return `${absolute ? "/" : ""}${segments.join("/")}`.toLowerCase() || (absolute ? "/" : ".");
}

function collectStringsDeep(value: unknown, output: string[]): void {
  if (typeof value === "string") {
    output.push(value);
    return;
  }
  if (Array.isArray(value)) {
    for (const item of value) collectStringsDeep(item, output);
    return;
  }
  if (value && typeof value === "object") {
    for (const [key, child] of Object.entries(value as Record<string, unknown>)) {
      output.push(key);
      collectStringsDeep(child, output);
    }
  }
}

const SEALED_REFERENCE = /(?:^|[\/. _-])(?:test48|heldout|heldout[_ -]?6|cell[_ -]?(?:9|13|69|80|77|21)|sac)(?=$|[\/. _-])/i;

function sealedReference(value: string, contract: SlurmResourceContract): boolean {
  const normalized = normalizePathSegments(value);
  if (SEALED_REFERENCE.test(normalized)) return true;
  for (const dataset of contract.sealedDatasets ?? []) {
    const sealed = normalizePathSegments(dataset);
    const targetTokens = sealed.split(/[\\/._ -]+/).filter(Boolean);
    const pathTokens = normalized.split(/[\\/._ -]+/).filter(Boolean);
    for (let start = 0; targetTokens.length > 0 && start <= pathTokens.length - targetTokens.length; start += 1) {
      if (targetTokens.every((token, offset) => pathTokens[start + offset] === token)) return true;
    }
  }
  for (const cellId of contract.sealedCellIds ?? []) {
    if (new RegExp(`(?:^|[\\/._ -])cell[_ -]?${cellId}(?=$|[\\/._ -])`, "i").test(normalized)) return true;
  }
  return false;
}

function failSlurmRequest(reason: string): { ok: false; escalateHuman: true; reason: string } {
  return { ok: false, escalateHuman: true, reason };
}

export function validateSlurmSubmissionRequest(
  req: unknown,
  contract: SlurmResourceContract,
  clusterInfo: SlurmClusterInfo | { partitions?: readonly SinfoPartition[] } | readonly SinfoPartition[],
): { ok: true } | { ok: false; escalateHuman: true; reason: string } {
  if (!req || typeof req !== "object" || Array.isArray(req)) return failSlurmRequest("submission request is missing");
  if (!contract || typeof contract !== "object") return failSlurmRequest("Slurm resource contract is missing");
  const value = req as Partial<SlurmSubmissionRequest>;
  if (!Number.isInteger(contract.maxJobsPerRound) || contract.maxJobsPerRound < 1 || !Number.isInteger(contract.maxWallMinutes) || contract.maxWallMinutes < 1) {
    return failSlurmRequest("Slurm resource contract limits are invalid");
  }
  if (value.partition !== "CPUcompute") return failSlurmRequest("partition must be CPUcompute");
  const partitions = Array.isArray(clusterInfo) ? clusterInfo : clusterInfo?.partitions;
  const cpuPartition = partitions?.find((partition) => partition.partition === "CPUcompute");
  if (!cpuPartition || !/^(?:up|idle|available|yes)$/i.test(cpuPartition.state) || !Number.isFinite(cpuPartition.cpus) || cpuPartition.cpus < 1) {
    return failSlurmRequest("CPUcompute is not confirmed available in cluster inspection");
  }
  if (value.nodes !== 1 || value.ntasks !== 1 || value.cpusPerTask !== 1) return failSlurmRequest("Slurm request must use one node, one task, and one CPU per task");
  if (value.noRequeue !== true || value.parsable !== true || value.memZeroOrOmitted !== true) return failSlurmRequest("--no-requeue, --parsable, and memory zero-or-omitted constraints are required");
  if (!value.env || value.env.OMP_NUM_THREADS !== "1" || value.env.OPENBLAS_NUM_THREADS !== "1" || value.env.MKL_NUM_THREADS !== "1") {
    return failSlurmRequest("OMP_NUM_THREADS, OPENBLAS_NUM_THREADS, and MKL_NUM_THREADS must each be 1");
  }
  if (value.preregistered !== true) return failSlurmRequest("submission intent must be preregistered before sbatch");
  if (typeof value.jobName !== "string" || value.jobName.trim() === "" || typeof value.comment !== "string" || value.comment.trim() === "") {
    return failSlurmRequest("jobName and comment are required for recovery");
  }
  if (/[\r\n\0]/.test(value.jobName) || /[\r\n\0]/.test(value.comment)) return failSlurmRequest("jobName and comment must be single-line values");
  if (typeof value.outputPath !== "string" || value.outputPath.trim() === "" || !value.outputPath.startsWith("/")) return failSlurmRequest("outputPath must be an absolute preregistered path");
  if (value.logPath !== undefined && (typeof value.logPath !== "string" || !value.logPath.startsWith("/") || /[\r\n\0]/.test(value.logPath))) {
    return failSlurmRequest("logPath must be an absolute single-line path");
  }
  if (value.scriptPath !== undefined && (typeof value.scriptPath !== "string" || value.scriptPath.trim() === "" || value.scriptPath.startsWith("-") || !value.scriptPath.startsWith("/") || /[\r\n\0]/.test(value.scriptPath))) {
    return failSlurmRequest("scriptPath must be an absolute safe single-line path");
  }
  if (value.errorPath !== undefined && (typeof value.errorPath !== "string" || !value.errorPath.startsWith("/") || /[\r\n\0]/.test(value.errorPath))) {
    return failSlurmRequest("errorPath must be an absolute single-line path");
  }
  if (/[\r\n\0]/.test(value.outputPath) || (value.errorPath !== undefined && normalizePathSegments(value.errorPath) === normalizePathSegments(value.outputPath))) {
    return failSlurmRequest("output and error paths must be safe and distinct");
  }
  const canonicalOutput = normalizePathSegments(value.outputPath);
  const alreadyRegistered = value.existingOutputPaths?.some((path) => normalizePathSegments(path) === canonicalOutput) ?? false;
  if (value.outputPathUnique === false) return failSlurmRequest("outputPath is not unique");
  if (value.outputPathUnique !== true && value.existingOutputPaths === undefined) return failSlurmRequest("outputPath uniqueness is not established");
  if (alreadyRegistered) return failSlurmRequest("outputPath already exists in the preregistration ledger");
  if (value.outputExists !== false) return failSlurmRequest("outputPath must not exist before atomic staging");
  if (value.atomicStaging !== true) return failSlurmRequest("atomic staging is required before Slurm submission");
  if (!Number.isInteger(value.estimatedWallMinutes) || (value.estimatedWallMinutes as number) < 1 || (value.estimatedWallMinutes as number) > contract.maxWallMinutes) {
    return failSlurmRequest("estimated wall time exceeds the frozen contract");
  }
  if (!Number.isInteger(value.submittedJobsInRound) || (value.submittedJobsInRound as number) < 0 || (value.submittedJobsInRound as number) >= contract.maxJobsPerRound) {
    return failSlurmRequest("submitted job count reaches the frozen per-round maximum");
  }
  const references: string[] = [value.outputPath, ...(value.logPath ? [value.logPath] : []), ...(value.errorPath ? [value.errorPath] : []), ...(value.scriptPath ? [value.scriptPath] : [])];
  for (const field of ["inputPaths", "aliases", "resolvedPaths", "datasets", "targets", "dataPaths"] as const) collectStringsDeep(value[field], references);
  for (const reference of references) {
    if (sealedReference(reference, contract)) return failSlurmRequest(`sealed-data target or alias is not authorized: ${reference}`);
  }
  return { ok: true };
}

export interface PreAuthorizedSbatchPlan {
  command: "sbatch";
  argv: string[];
  env: Record<string, string>;
}

export function buildPreAuthorizedSbatchPlan(
  req: SlurmSubmissionRequest,
  contract: SlurmResourceContract,
  clusterInfo: SlurmClusterInfo | { partitions?: readonly SinfoPartition[] } | readonly SinfoPartition[],
): { ok: true; plan: PreAuthorizedSbatchPlan } | { ok: false; escalateHuman: true; reason: string } {
  const checked = validateSlurmSubmissionRequest(req, contract, clusterInfo);
  if (!checked.ok) return checked;
  const errorPath = req.errorPath ?? `${req.outputPath}.err`;
  const wall = `${String(Math.floor(req.estimatedWallMinutes / 60)).padStart(2, "0")}:${String(req.estimatedWallMinutes % 60).padStart(2, "0")}:00`;
  return {
    ok: true,
    plan: {
      command: "sbatch",
      argv: [
        "--partition=CPUcompute",
        "--nodes=1",
        "--ntasks=1",
        "--cpus-per-task=1",
        "--no-requeue",
        "--parsable",
        `--job-name=${req.jobName}`,
        `--comment=${req.comment}`,
        `--output=${req.logPath ?? req.outputPath}`,
        `--error=${errorPath}`,
        `--time=${wall}`,
        ...(req.scriptPath ? [req.scriptPath] : []),
      ],
      env: { ...req.env },
    },
  };
}

export type SlurmSubmissionStatus = "intent" | "submitted" | "pending_reconcile" | "running" | "completed" | "failed";

export interface SlurmSubmissionRecord {
  submissionKey: string;
  subtaskId?: string;
  contractDigest: string;
  runId: string;
  round: number;
  jobName: string;
  comment?: string;
  status: SlurmSubmissionStatus;
  jobId?: string;
  outputPath: string;
  createdAt: string;
  updatedAt: string;
}

export function canSubmitSlurmIntent(
  ledger: readonly SlurmSubmissionRecord[] | Record<string, SlurmSubmissionRecord>,
  submissionKey: string,
): { ok: true; allowSubmission: true; action: "create" } | { ok: true; allowSubmission: false; action: "reuse"; existingRecord: SlurmSubmissionRecord } {
  const records = Array.isArray(ledger) ? ledger : Object.values(ledger);
  const existing = records.find((record) => record.submissionKey === submissionKey);
  if (existing) {
    return { ok: true, allowSubmission: false, action: "reuse", existingRecord: existing };
  }
  return { ok: true, allowSubmission: true, action: "create" };
}

export interface ReconciliationJobRow {
  jobId: string;
  name?: string;
  jobName?: string;
  comment?: string;
}

export function reconcileUncertainSubmission(
  record: SlurmSubmissionRecord,
  squeueRows: readonly ReconciliationJobRow[],
  sacctRows: readonly ReconciliationJobRow[],
): { action: "recovered"; jobId: string } | { action: "pending_reconcile"; allowResubmit: false } {
  const expectedComment = record.comment ?? record.submissionKey;
  const matches = new Set<string>();
  for (const row of [...squeueRows, ...sacctRows]) {
    const jobName = row.name ?? row.jobName;
    if (jobName === record.jobName && row.comment === expectedComment && /^\d+(?:_\d+)?$/.test(row.jobId)) matches.add(row.jobId);
  }
  if (matches.size === 1) return { action: "recovered", jobId: [...matches][0] };
  return { action: "pending_reconcile", allowResubmit: false };
}

export function verifySlurmTerminalWithArtifacts(
  jobId: string,
  sacctStdout: string,
  artifactCheck: { exists: boolean; nonEmpty: boolean; atomicComplete: boolean },
): { ok: boolean; error?: string; row?: SacctRow } {
  const parsedId = parseJobId(jobId);
  if (!parsedId.ok) return { ok: false, error: parsedId.error };
  const parsed = parseSacctOutput(sacctStdout);
  if (!parsed.ok || !parsed.rows) return { ok: false, error: parsed.error ?? "sacct rows unavailable" };
  const row = parsed.rows.find((candidate) => candidate.jobId === parsedId.jobId);
  if (!row) return { ok: false, error: "top-level job row is missing; queue disappearance is not terminal verification" };
  if (row.state.split(" ")[0] !== "COMPLETED" || row.exitCode !== "0:0") return { ok: false, error: "top-level Slurm job did not complete with exit code 0:0", row };
  if (artifactCheck?.exists !== true || artifactCheck.nonEmpty !== true || artifactCheck.atomicComplete !== true) {
    return { ok: false, error: "completed Slurm job lacks a non-empty atomically complete artifact", row };
  }
  return { ok: true, row };
}

export function slurmPollAllowed(
  lastQueriedAtIso: string,
  nowIso: string,
  minIntervalSeconds = 600,
): boolean {
  const last = Date.parse(lastQueriedAtIso);
  const now = Date.parse(nowIso);
  if (!Number.isFinite(last) || !Number.isFinite(now) || !Number.isFinite(minIntervalSeconds) || minIntervalSeconds < 0) return false;
  return now >= last && (now - last) / 1000 >= minIntervalSeconds;
}
