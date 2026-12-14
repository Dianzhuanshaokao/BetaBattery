// Pure controller action protocol for operations T3 workflows cannot perform.
// No imports, no I/O, no credentials.

export type ActionKind = "thread-configure" | "unsnooze" | "git-push";

export interface ActionRequest {
  kind: ActionKind;
  requestKey: string;
  issueKey: string;
  threadId?: string;
  payload: Record<string, string | number | boolean>;
  createdAt: string;
}

export interface ActionReceipt {
  requestKey: string;
  kind: ActionKind;
  ok: boolean;
  observedAt: string;
  detail?: string;
}

export function buildActionRequest(input: {
  kind: ActionKind;
  requestKey: string;
  issueKey: string;
  threadId?: string;
  payload: Record<string, string | number | boolean>;
  createdAt: string;
}): { ok: boolean; request?: ActionRequest; error?: string } {
  if (!["thread-configure", "unsnooze", "git-push"].includes(input.kind)) return { ok: false, error: "unknown action kind" };
  if (!/^[A-Za-z0-9._:/-]{1,200}$/.test(input.requestKey)) return { ok: false, error: "unsafe request key" };
  if (input.issueKey.trim() === "") return { ok: false, error: "issue key is required" };
  if (Number.isNaN(Date.parse(input.createdAt))) return { ok: false, error: "createdAt invalid" };
  if (input.kind !== "git-push" && (typeof input.threadId !== "string" || input.threadId.trim() === "")) {
    return { ok: false, error: "threadId is required for thread actions" };
  }
  return {
    ok: true,
    request: {
      kind: input.kind,
      requestKey: input.requestKey,
      issueKey: input.issueKey,
      ...(input.threadId === undefined ? {} : { threadId: input.threadId }),
      payload: { ...input.payload },
      createdAt: input.createdAt,
    },
  };
}

export function validateActionReceipt(input: unknown, request: ActionRequest): { ok: boolean; error?: string } {
  if (!input || typeof input !== "object") return { ok: false, error: "receipt missing" };
  const v = input as ActionReceipt;
  if (v.requestKey !== request.requestKey) return { ok: false, error: "receipt request key mismatch" };
  if (v.kind !== request.kind) return { ok: false, error: "receipt kind mismatch" };
  if (v.ok !== true) return { ok: false, error: "receipt did not confirm success" };
  if (typeof v.observedAt !== "string" || Number.isNaN(Date.parse(v.observedAt))) return { ok: false, error: "receipt time invalid" };
  return { ok: true };
}

export function gitPushPlan(input: {
  branch: string;
  baseSha: string;
  headSha: string;
  clean: boolean;
  ancestryOk: boolean;
  issueClosed: boolean;
  force?: boolean;
}): { ok: boolean; command?: string[]; reason?: string } {
  if (input.force === true) return { ok: false, reason: "force push is forbidden" };
  if (!/^[0-9a-f]{40}$/.test(input.headSha) || !/^[0-9a-f]{40}$/.test(input.baseSha)) return { ok: false, reason: "full SHA required" };
  if (!input.clean) return { ok: false, reason: "working tree is not clean" };
  if (!input.ancestryOk) return { ok: false, reason: "ancestry not verified" };
  if (!input.issueClosed) return { ok: false, reason: "issue is not closed" };
  if (!/^[A-Za-z0-9._/-]+$/.test(input.branch)) return { ok: false, reason: "unsafe branch name" };
  return { ok: true, command: ["git", "push", "origin", `HEAD:refs/heads/${input.branch}`] };
}
