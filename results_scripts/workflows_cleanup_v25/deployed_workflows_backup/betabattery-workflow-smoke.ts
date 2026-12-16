// Manual-only, model-free smoke test for T3 durable workflows.
// No agent calls, shell commands, repository edits, Slurm jobs or network I/O.
import { randomUUID } from "node:crypto";
const { workflow, step, wait, stop, title, tags, store } = T3;

workflow(
  "betabattery-workflow-smoke",
  {
    version: 1,
    payload: Schema.Struct({ testResume: Schema.Boolean }),
    concurrency: 1,
    resumeAfter: ["1 hour"],
  },
  Effect.fn(function* (payload, run) {
    yield* title("BetaBattery: durable workflow smoke test");
    yield* tags(["betabattery", "smoke-test"]);
    const checkpoint = yield* step(
      "checkpoint",
      { returns: Schema.String },
      Effect.sync(() => randomUUID()),
    );
    const received = yield* wait("worker-complete", {
      returns: Schema.Struct({ event: Schema.Literal("worker-complete"), result: Schema.String }),
      timeout: "1 day",
    });
    if (Option.isNone(received)) return yield* stop("No test signal received before timeout");
    const releaseKey = `betabattery/smoke/${run.id}/release`;
    if (payload.testResume) {
      yield* step("resume-gate", { returns: Schema.String }, Effect.gen(function* () {
        const release = yield* store.entry(releaseKey, Schema.Boolean).get;
        if (Option.isNone(release) || !release.value) {
          return yield* Effect.fail(`Intentional test failure: set ${releaseKey} to true and resume this run.`);
        }
        return "released";
      }));
    }
    return yield* step("finalize", {
      returns: Schema.Struct({ checkpoint: Schema.String, result: Schema.String, testResume: Schema.Boolean }),
    }, Effect.succeed({ checkpoint, result: received.value.result, testResume: payload.testResume }));
  }),
);
