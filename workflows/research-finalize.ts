// Manual-only finalizer for the bounded #34 V2.3 run. No agent/model calls.
// Inherits the exact approved reviewed SHA and closes only #34 after the
// already-completed authorization; falls back to an authorized external closure receipt.
const { workflow, step, wait, sleep, store, stop, issues } = T3;

import { finalPushRequest, validateRepoState } from "./team-loop.ts";
import {
  finalizerCommentBody,
  validateExternalClosureReceipt,
  validateFinalizerClaim,
} from "./finalize-policy.ts";

const VerifyRepo = Schema.Struct({
  branch: Schema.String,
  headSha: Schema.String,
  clean: Schema.Boolean,
  ancestryOk: Schema.Boolean,
  uncommitted: Schema.Number,
});
const PushReceipt = Schema.Struct({
  pushed: Schema.Boolean,
  branch: Schema.String,
  commitSha: Schema.String,
  remoteSha: Schema.String,
  force: Schema.Boolean,
});
const ExternalReceipt = Schema.Struct({
  closed: Schema.Boolean,
  issueKey: Schema.String,
  commitSha: Schema.String,
  closedBy: Schema.String,
  closedAt: Schema.String,
  url: Schema.optional(Schema.String),
  source: Schema.String,
});
const CommentReceipt = Schema.Struct({ posted: Schema.Boolean, marker: Schema.String, commentId: Schema.String, url: Schema.String });

const ISSUE_TIMEOUT = "14 days";
const GATE_TIMEOUT = "30 minutes";

function issueStateOf(detail: unknown): string {
  const value = detail as { state?: { category?: unknown } | unknown };
  if (value && typeof value === "object" && value.state && typeof value.state === "object") {
    const category = (value.state as { category?: unknown }).category;
    if (typeof category === "string") return category;
  }
  if (value && typeof value === "object" && typeof (value as { state?: unknown }).state === "string") return String((value as { state: string }).state);
  return "";
}

workflow(
  "betabattery-issue34-finalize",
  {
    version: 1,
    payload: Schema.Struct({
      taskId: Schema.String,
      claim: Schema.Struct({
        priorRunId: Schema.String,
        reviewedCommit: Schema.String,
        issueProjectId: Schema.String,
        issueTracker: Schema.String,
        issueHost: Schema.String,
        issueScope: Schema.String,
        issueKey: Schema.String,
        branch: Schema.String,
        consumedPaidCalls: Schema.Number,
        priorDecision: Schema.String,
        reviewVerdict: Schema.String,
        reviewCommitSha: Schema.String,
        reviewBlocking: Schema.Boolean,
        closureAuthorized: Schema.Boolean,
        provenanceSource: Schema.String,
        provenanceCheckedAt: Schema.String,
      }),
      dryRun: Schema.Boolean,
    }),
    concurrency: 1,
    resumeAfter: [],
  },
  Effect.fn(function* (p, run) {
    const storeKey = (suffix: string) => `betabattery/team-v23/${run.id}/${suffix}`;
    const claimCheck = validateFinalizerClaim(p.claim);
    if (!claimCheck.ok || claimCheck.value === undefined) return yield* stop(`Finalizer claim rejected: ${claimCheck.error}`);
    const claim = claimCheck.value;
    const address = {
      projectId: claim.issueProjectId,
      tracker: claim.issueTracker,
      host: claim.issueHost,
      scope: claim.issueScope,
      key: claim.issueKey,
    };

    if (p.dryRun) {
      return yield* step("dry/finish", {
        returns: Schema.Struct({ dryRun: Schema.Boolean, priorRunId: Schema.String, reviewedCommit: Schema.String }),
      }, Effect.succeed({ dryRun: true, priorRunId: claim.priorRunId, reviewedCommit: claim.reviewedCommit }));
    }

    const lockKey = `betabattery/team-v23/issue-34/finalize-lock/${claim.priorRunId}/${claim.reviewedCommit}`;
    const lock = yield* step("finalize-lock", {
      returns: Schema.Struct({ ok: Schema.Boolean, owner: Schema.optional(Schema.String) }),
    }, Effect.gen(function* () {
      const current = yield* store.entry(lockKey, Schema.String).get;
      if (!Option.isNone(current)) return { ok: current.value === run.id, owner: current.value };
      const updated = yield* store.entry(lockKey, Schema.String).update((value) => {
        if (value && typeof value === "object" && "_tag" in value) {
          const option = value as { _tag?: string; value?: unknown };
          const text = option._tag === "Some" && typeof option.value === "string" ? option.value : undefined;
          return text ?? run.id;
        }
        return typeof value === "string" ? value : run.id;
      });
      const owner = Option.isNone(updated) ? undefined : updated.value;
      return { ok: owner === run.id, owner };
    }));
    if (!lock.ok) return yield* stop(`Duplicate finalizer already claimed by run ${lock.owner ?? "unknown"}`);

    const readIssue = function* (label: string) {
      return yield* step(`issue-read/${label}`, {
        returns: Schema.Struct({ ok: Schema.Boolean, state: Schema.String, url: Schema.optional(Schema.String), error: Schema.optional(Schema.String) }),
      }, Effect.gen(function* () {
        return yield* Effect.match(issues.read(address), {
          onFailure: (error) => ({ ok: false, state: "", error: String(error) }),
          onSuccess: (detail) => ({ ok: true, state: issueStateOf(detail), url: (detail as { url?: string }).url }),
        });
      }));
    };

    let closeVia = "already closed before finalizer";
    let before = yield* readIssue("before");
    if (!before.ok) return yield* stop(`Issue read failed before finalize: ${before.error}`);
    if (before.state !== "closed") {
      const native = yield* step("issue-close-native", {
        returns: Schema.Struct({ ok: Schema.Boolean, error: Schema.optional(Schema.String) }),
      }, Effect.gen(function* () {
        return yield* Effect.match(issues.setState(address, "closed"), {
          onFailure: (error) => ({ ok: false, error: String(error) }),
          onSuccess: () => ({ ok: true }),
        });
      }));
      if (!native.ok) {
        yield* step("save-native-close-error", { returns: Schema.String }, Effect.gen(function* () {
          yield* store.entry(storeKey("native-close-error"), Schema.String).set(String(native.error ?? "unknown"));
          return "saved";
        }));
        closeVia = `external authorized closure after native error: ${String(native.error ?? "unknown").slice(0, 300)}`;
        const receipt = yield* wait("external-closure-receipt", { returns: ExternalReceipt, timeout: ISSUE_TIMEOUT });
        if (Option.isNone(receipt)) return yield* stop("External closure receipt expired; #34 remains open");
        const valid = validateExternalClosureReceipt(receipt.value);
        if (!valid.ok) return yield* stop(`External closure receipt rejected: ${valid.error}`);
        yield* step("save-external-closure", { returns: Schema.String }, Effect.gen(function* () {
          yield* store.entry(storeKey("external-closure"), Schema.String).set(JSON.stringify(receipt.value));
          return "saved";
        }));
      } else {
        closeVia = "native issue close";
      }
      let after = yield* readIssue("confirm-1");
      if (!after.ok || after.state !== "closed") {
        yield* sleep("finalize/wait-1", "30 seconds");
        after = yield* readIssue("confirm-2");
      }
      if (!after.ok || after.state !== "closed") {
        yield* sleep("finalize/wait-2", "60 seconds");
        after = yield* readIssue("confirm-3");
      }
      if (!after.ok || after.state !== "closed") {
        const ready = yield* wait("closure-readback", {
          returns: Schema.Struct({ ready: Schema.Boolean, state: Schema.String }),
          timeout: ISSUE_TIMEOUT,
        });
        if (Option.isNone(ready) || ready.value.ready !== true || ready.value.state !== "closed") {
          return yield* stop("Native read did not confirm closure; no bypass");
        }
        after = yield* readIssue("confirm-4");
      }
      if (!after.ok || after.state !== "closed") return yield* stop(`Issue did not verify closed: ${after.error ?? after.state}`);
    }

    const marker = "<!-- t3-team-v23:issue-34:final-close:1 -->";
    const commentKey = "betabattery/team-v23/issue-34/final-close/1";
    const existing = yield* store.entry(commentKey, Schema.String).get;
    if (Option.isNone(existing)) {
      const body = finalizerCommentBody(claim, closeVia);
      const posted = yield* step("issue-comment/final-close", {
        returns: Schema.Struct({ ok: Schema.Boolean, error: Schema.optional(Schema.String) }),
      }, Effect.gen(function* () {
        return yield* Effect.match(issues.comment(address, body), {
          onFailure: (error) => ({ ok: false, error: String(error) }),
          onSuccess: () => ({ ok: true }),
        });
      }));
      if (posted.ok) {
        yield* store.entry(commentKey, Schema.String).set(marker);
      } else {
        yield* store.entry(storeKey("pending-final-comment"), Schema.String).set(body);
        const receipt = yield* wait("issue-comment-receipt/final-close", { returns: CommentReceipt, timeout: ISSUE_TIMEOUT });
        if (Option.isNone(receipt)) return yield* stop("Final comment receipt expired; body is stored");
        if (receipt.value.posted !== true || receipt.value.marker !== marker) return yield* stop("Final comment receipt rejected");
        yield* store.entry(commentKey, Schema.String).set(receipt.value.commentId);
      }
    }

    const repo = yield* wait("repo-verified", { returns: VerifyRepo, timeout: GATE_TIMEOUT });
    if (Option.isNone(repo)) return yield* stop("Repo verification expired");
    const repoCheck = validateRepoState(repo.value, { branch: claim.branch, commitSha: claim.reviewedCommit });
    if (!repoCheck.ok) return yield* stop(`Repo verification rejected: ${repoCheck.error}`);
    const request = finalPushRequest({ branch: claim.branch, commitSha: claim.reviewedCommit, taskId: p.taskId });
    yield* store.entry(storeKey("push-key"), Schema.String).set(request.key);
    const push = yield* wait("push-receipt", { returns: PushReceipt, timeout: ISSUE_TIMEOUT });
    if (Option.isNone(push)) return yield* stop("Push receipt expired; request is stored");
    if (push.value.pushed !== true || push.value.force !== false) return yield* stop("Push receipt is not a completed non-force push");
    if (push.value.branch !== claim.branch || push.value.commitSha !== claim.reviewedCommit || push.value.remoteSha !== claim.reviewedCommit) {
      return yield* stop("Push receipt does not verify the exact reviewed commit");
    }

    return yield* step("finish", {
      returns: Schema.Struct({ priorRunId: Schema.String, reviewedCommit: Schema.String, closeVia: Schema.String, pushKey: Schema.String, force: Schema.Boolean }),
    }, Effect.succeed({
      priorRunId: claim.priorRunId,
      reviewedCommit: claim.reviewedCommit,
      closeVia,
      pushKey: request.key,
      force: false,
    }));
  }),
);
