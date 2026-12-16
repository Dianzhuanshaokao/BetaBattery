// Manual-only smoke test for T3 durable workflows with agent turns.
// Two bounded agent turns on one thread; no tools, repo edits, Slurm or network use by design.
import { randomUUID } from "node:crypto";
const { workflow, step, wait, stop, store, agent } = T3;

const WORKSPACE = "/home/zxsun/.t3/workflow-agent-smoke-workspace";
const MODEL = {
  instanceId: "claudeAgent",
  model: "deepseek-v4-flash",
  options: [{ id: "effort", value: "low" }],
};

workflow(
  "betabattery-agent-smoke",
  {
    version: 1,
    payload: Schema.Struct({}),
    concurrency: 1,
    resumeAfter: [],
  },
  Effect.fn(function* (payload, run) {
    const nonce = yield* step("nonce", { returns: Schema.String }, Effect.sync(() => randomUUID()));

    const first = yield* agent.try("first-turn", {
      brief: `Remember this nonce for later: ${nonce}\nDo not use any tools. Do not read or write files and do not run commands. Reply with exactly ACK and nothing else.`,
      project: WORKSPACE,
      model: MODEL,
      timeout: "5 minutes",
    });
    if (first.outcome !== "done") return yield* stop(`First agent turn failed: ${first.reason}`);
    const firstThread = first.thread;
    if (firstThread === undefined) return yield* stop("First agent turn returned no thread reference.");

    yield* step("persist-thread", { returns: Schema.String }, Effect.gen(function* () {
      yield* store.entry(
        `betabattery/agent-smoke/${run.id}/thread`,
        Schema.Struct({ threadId: Schema.String, environment: Schema.optional(Schema.String) }),
      ).set(firstThread);
      return firstThread.threadId;
    }));

    const signal = yield* wait("continue-agent", {
      returns: Schema.Struct({ event: Schema.Literal("continue-agent") }),
      timeout: "15 minutes",
    });
    if (Option.isNone(signal)) return yield* stop("No continue-agent signal before timeout");

    const second = yield* agent.try("second-turn", {
      thread: firstThread,
      brief: "Without using tools or files, reply with only the exact nonce you were asked to remember at the start of this conversation.",
      timeout: "5 minutes",
    });
    if (second.outcome !== "done") return yield* stop(`Second agent turn failed: ${second.reason}`);
    const secondThread = second.thread;

    const comparison = yield* step("compare", {
      returns: Schema.Struct({
        nonce: Schema.String,
        firstReply: Schema.String,
        secondReply: Schema.String,
        match: Schema.Boolean,
        sameThread: Schema.Boolean,
        firstThreadId: Schema.String,
        secondThreadId: Schema.String,
      }),
    }, Effect.succeed({
      nonce,
      firstReply: String(first.value),
      secondReply: String(second.value),
      match: String(second.value).trim() === nonce,
      sameThread: secondThread !== undefined && secondThread.threadId === firstThread.threadId,
      firstThreadId: firstThread.threadId,
      secondThreadId: secondThread?.threadId ?? "",
    }));

    return comparison;
  }),
);
