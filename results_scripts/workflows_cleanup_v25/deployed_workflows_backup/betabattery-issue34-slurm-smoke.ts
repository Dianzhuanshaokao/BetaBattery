// Manual-only diagnostic for BetaBattery issue #34 (Slurm workflow smoke).
// Records the Codex/Gemini quota block as a persisted checkpoint, then waits for the
// controller's real Slurm terminal evidence. No agent calls, triggers, shell commands,
// Slurm submission or repository edits. Terminal success is validated before the result.
const { workflow, step, wait, stop, store, title, tags } = T3;

const QuotaCheckpoint = Schema.Struct({
  status: Schema.Literal("BLOCKED_QUOTA"),
  issueKey: Schema.String,
  codexQuotaEvidence: Schema.String,
  geminiQuotaEvidence: Schema.String,
});

const SlurmTerminal = Schema.Struct({
  event: Schema.Literal("slurm-terminal"),
  jobId: Schema.String,
  state: Schema.String,
  exitCode: Schema.String,
});

const TERMINAL_STATES = [
  "COMPLETED", "FAILED", "CANCELLED", "TIMEOUT", "OUT_OF_MEMORY",
  "NODE_FAIL", "PREEMPTED", "BOOT_FAIL", "DEADLINE",
];

workflow(
  "betabattery-issue34-slurm-smoke",
  {
    version: 1,
    payload: Schema.Struct({
      issueKey: Schema.String,
      codexQuotaEvidence: Schema.String,
      geminiQuotaEvidence: Schema.String,
    }),
    concurrency: 1,
    resumeAfter: [],
  },
  Effect.fn(function* (payload, run) {
    yield* title("BetaBattery issue #34: Slurm workflow smoke diagnostic");
    yield* tags(["betabattery", "issue34", "diagnostic", "manual-only"]);

    const checkpointKey = `betabattery/issue34/${run.id}/blocked-quota`;

    // Persisted quota checkpoint: Codex/Gemini are blocked, so this diagnostic waits
    // for external Slurm evidence instead of invoking any model.
    yield* step("blocked-quota-checkpoint", { returns: Schema.String }, Effect.gen(function* () {
      yield* store.entry(checkpointKey, QuotaCheckpoint).set({
        status: "BLOCKED_QUOTA",
        issueKey: payload.issueKey,
        codexQuotaEvidence: payload.codexQuotaEvidence,
        geminiQuotaEvidence: payload.geminiQuotaEvidence,
      });
      return "BLOCKED_QUOTA";
    }));

    const received = yield* wait("slurm-terminal", {
      returns: SlurmTerminal,
      timeout: "2 hours",
    });
    if (Option.isNone(received)) return yield* stop("No slurm-terminal signal before timeout");

    const signal = received.value;

    const result = yield* step("validate-terminal", {
      returns: Schema.Struct({
        issueKey: Schema.String,
        jobId: Schema.String,
        state: Schema.String,
        exitCode: Schema.String,
        terminal: Schema.Boolean,
        success: Schema.Boolean,
        quotaCheckpoint: Schema.String,
        codexQuotaEvidence: Schema.String,
        geminiQuotaEvidence: Schema.String,
      }),
    }, Effect.gen(function* () {
      const stored = yield* store.entry(checkpointKey, QuotaCheckpoint).get;
      if (Option.isNone(stored)) return yield* Effect.fail("BLOCKED_QUOTA checkpoint is missing");
      const state = signal.state.trim().split(" ")[0].toUpperCase();
      const exitCode = signal.exitCode.trim();
      const terminal = TERMINAL_STATES.includes(state);
      const exitCodeZero = /^0([:.]0)?$/.test(exitCode);
      const success = state === "COMPLETED" && exitCodeZero;
      return {
        issueKey: payload.issueKey,
        jobId: signal.jobId,
        state,
        exitCode,
        terminal,
        success,
        quotaCheckpoint: stored.value.status,
        codexQuotaEvidence: stored.value.codexQuotaEvidence,
        geminiQuotaEvidence: stored.value.geminiQuotaEvidence,
      };
    }));

    if (!result.terminal) return yield* stop(`Non-terminal Slurm state signaled: ${result.state}`);
    if (!result.success) return yield* stop(`Slurm job not successful: state=${result.state} exitCode=${result.exitCode}`);
    return result;
  }),
);
