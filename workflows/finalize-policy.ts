// Exact #34 finalizer policy. Pure data/validation; no imports, no I/O.

export const KNOWN_34_FINAL = {
  priorRunId: "f96310395a40a01bf18152d42fd4f42b",
  reviewedCommit: "b03e0750eb20595732faa404fb6765a4aed12176",
  issueKey: "34",
  projectId: "29c182c4-e92e-45d4-b010-6ba96e5d64ed",
  scope: "Dianzhuanshaokao/BetaBattery",
  tracker: "github",
  host: "github.com",
  branch: "feat/t3-team-workflow",
  consumedPaidCalls: 5,
} as const;

export interface FinalizerClaim {
  priorRunId: string;
  reviewedCommit: string;
  issueProjectId: string;
  issueTracker: string;
  issueHost: string;
  issueScope: string;
  issueKey: string;
  branch: string;
  consumedPaidCalls: number;
  priorDecision: string;
  reviewVerdict: string;
  reviewCommitSha: string;
  reviewBlocking: boolean;
  closureAuthorized: boolean;
  provenanceSource: string;
  provenanceCheckedAt: string;
}

export function validateFinalizerClaim(input: unknown): { ok: boolean; error?: string; value?: FinalizerClaim } {
  if (!input || typeof input !== "object") return { ok: false, error: "finalizer claim is missing" };
  const v = input as FinalizerClaim;
  const checks: [boolean, string][] = [
    [v.priorRunId === KNOWN_34_FINAL.priorRunId, "priorRunId is not the known stopped run"],
    [v.reviewedCommit === KNOWN_34_FINAL.reviewedCommit, "reviewed commit is not the exact approved SHA"],
    [v.reviewCommitSha === KNOWN_34_FINAL.reviewedCommit, "review commit does not match reviewedCommit"],
    [v.issueProjectId === KNOWN_34_FINAL.projectId, "project mismatch"],
    [v.issueScope === KNOWN_34_FINAL.scope, "scope mismatch"],
    [v.issueTracker === KNOWN_34_FINAL.tracker, "tracker mismatch"],
    [v.issueHost === KNOWN_34_FINAL.host, "host mismatch"],
    [v.issueKey === KNOWN_34_FINAL.issueKey, "issue key must be 34"],
    [v.branch === KNOWN_34_FINAL.branch, "branch mismatch"],
    [v.consumedPaidCalls === KNOWN_34_FINAL.consumedPaidCalls, "consumed paid calls must be exactly 5"],
    [v.priorDecision === "close", "prior leader decision must be close"],
    [v.reviewVerdict === "approve", "review must be approve"],
    [v.reviewBlocking === false, "P0/P1 findings must be absent"],
    [v.closureAuthorized === true, "closure authorization is required"],
    [typeof v.provenanceSource === "string" && v.provenanceSource.trim() !== "", "provenance source is required"],
    [typeof v.provenanceCheckedAt === "string" && !Number.isNaN(Date.parse(v.provenanceCheckedAt)), "provenance checkedAt is invalid"],
  ];
  for (const [ok, error] of checks) if (!ok) return { ok: false, error };
  return { ok: true, value: v };
}

export interface ExternalClosureReceipt {
  closed: boolean;
  issueKey: string;
  commitSha: string;
  closedBy: string;
  closedAt: string;
  url?: string;
  source: string;
}

export function validateExternalClosureReceipt(input: unknown): { ok: boolean; error?: string } {
  if (!input || typeof input !== "object") return { ok: false, error: "external closure receipt is missing" };
  const v = input as ExternalClosureReceipt;
  if (v.closed !== true) return { ok: false, error: "external receipt does not confirm closed" };
  if (v.issueKey !== KNOWN_34_FINAL.issueKey) return { ok: false, error: "external receipt issue key mismatch" };
  if (v.commitSha !== KNOWN_34_FINAL.reviewedCommit) return { ok: false, error: "external receipt commit mismatch" };
  if (typeof v.closedBy !== "string" || v.closedBy.trim() === "") return { ok: false, error: "external receipt closedBy is missing" };
  if (typeof v.closedAt !== "string" || Number.isNaN(Date.parse(v.closedAt))) return { ok: false, error: "external receipt closedAt is invalid" };
  if (v.source !== "github-connector") return { ok: false, error: "external receipt must come from the authorized GitHub connector" };
  return { ok: true };
}

export function finalizerCommentBody(claim: FinalizerClaim, closeVia: string): string {
  return [
    "<!-- t3-team-v23:issue-34:final-close:1 -->",
    "## Issue #34 bounded workflow test: final closure",
    "",
    `- **Reviewed commit:** \`${claim.reviewedCommit}\` (one added file \`workflows/issue34-api-smoke.md\`, +52).`,
    "- **Tests:** `node --test tests/test_t3_team_workflows.ts` — **24 passed, 0 failed, exit 0** (independently reproduced).",
    "- **Review:** independent read-only DeepSeek High reviewer — **approve**; one non-blocking P3 (allowance 5 is controller readback, not a provider-verified field).",
    "- **Leader decision:** close (bounded API+Slurm test), with explicit closure authorization.",
    "- **Paid API calls:** 5 formal calls total (3 pre-review + post-review advisor + leader decision); route probes are separate; allowance 5 is controller readback, marker `paid-record/worker/0/0=3`. No USD metering.",
    "- **Quota evidence:** Neon `Individual quota reached... Resets in 62h49m0s.` at `2026-12-10T12:42:57.064Z` (historical countdown; absolute reset not re-verified). Subscription Sol raw text `try again at Dec 14th, 2026 1:49 AM`; **timezone absent, absolute reset unknown**. No guessed reset.",
    "- **Slurm:** existing job `61411`, `COMPLETED`, exit `0:0`, 120 s, `CPUcompute`, `c8`; not re-submitted.",
    `- **Close path:** ${closeVia}. V2.3 initially stopped at native issue close; this finalizer is the bounded fallback.`,
    "- **Push:** remains gated on exact reviewed SHA, clean branch/ancestry, and a non-force remote receipt; the workflow does not push.",
    "",
    "This comment records a bounded workflow test, not a scientific result.",
  ].join("\n");
}

export function validateExternalClosureReceiptFor(
  input: unknown,
  expected: { issueKey: string; commitSha: string },
): { ok: boolean; error?: string } {
  if (!input || typeof input !== "object") return { ok: false, error: "external closure receipt is missing" };
  const v = input as ExternalClosureReceipt;
  if (v.closed !== true) return { ok: false, error: "external receipt does not confirm closed" };
  if (v.issueKey !== expected.issueKey) return { ok: false, error: "external receipt issue key mismatch" };
  if (v.commitSha !== expected.commitSha) return { ok: false, error: "external receipt commit mismatch" };
  if (typeof v.closedBy !== "string" || v.closedBy.trim() === "") return { ok: false, error: "external receipt closedBy is missing" };
  if (typeof v.closedAt !== "string" || Number.isNaN(Date.parse(v.closedAt))) return { ok: false, error: "external receipt closedAt is invalid" };
  if (v.source !== "github-connector") return { ok: false, error: "external receipt must come from the authorized GitHub connector" };
  return { ok: true };
}
