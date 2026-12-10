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
}

export function parseSacctOutput(stdout: string): { ok: boolean; rows?: SacctRow[]; error?: string } {
  if (typeof stdout !== "string" || stdout.trim() === "") return { ok: false, error: "sacct returned no rows" };
  const rows: SacctRow[] = [];
  for (const line of stdout.split("\n")) {
    const trimmed = line.trim();
    if (trimmed === "") continue;
    const parts = trimmed.split("|");
    if (parts.length < 3) return { ok: false, error: `malformed sacct row: ${trimmed}` };
    const [jobId, state, exitCode] = parts;
    if (!/^\d+(?:_\d+)?(?:\.\w+)?$/.test(jobId)) return { ok: false, error: `malformed job id: ${jobId}` };
    rows.push({ jobId, state, exitCode, terminal: TERMINAL.has(state.split(" ")[0]) });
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
