# Issue #34: API route and quota receipts

Date recorded: 2026-12-11  
Scope: existing T3 and Slurm receipts for the bounded #34 smoke round.

## Controller allowance and Luna seat

- Controller readback: paid allowance `5`; marker `paid-record/worker/0/0=3`. The controller assigned the `lunaApiMax` seat at max effort with concurrency 1. These values are recorded verbatim without assigning units or further meaning.
- Fresh Luna route receipt: `API_LUNA_OK` completed on `codex_2 / gpt-6-luna` at `2026-12-11T10:08:27.596Z` (run ordinal 1). Sources: [controller/leader dispatch](t3-thread://v2/cea9093d-8592-4b09-b64f-87eec55a2bab/mcp:launch:573c6122dffbc942a75a9f5cb0ef6083edcfdce34250c471eac8a895fb7bd04b), [Luna worker run and controller readback](t3-thread://v2/cea9093d-8592-4b09-b64f-87eec55a2bab/mcp:launch:6e054d1f18f02e5354a510ee4b387fc6867228058e8859cdda6f191527e5e66f).

## Codex-API route probes

| Probe | T3 run readback | Result receipt |
| --- | --- | --- |
| `API_SOL_OK` | `codex_2 / gpt-6.2-sol`, 2026-12-11T10:07:49.610Z, run ordinal 3 | [Leader probe](t3-thread://v2/cea9093d-8592-4b09-b64f-87eec55a2bab/mcp:launch:573c6122dffbc942a75a9f5cb0ef6083edcfdce34250c471eac8a895fb7bd04b) |
| `API_SOL_ADVISOR_OK` | `codex_2 / gpt-6.2-sol`, 2026-12-11T10:08:27.494Z, run ordinal 1 | [Sol advisor probe](t3-thread://v2/cea9093d-8592-4b09-b64f-87eec55a2bab/mcp:launch:96b14283a9577d5f4802b9c144147d15e6b4cbe1210789e3c8ad57e291ce7b89) |
| `API_LUNA_OK` | `codex_2 / gpt-6-luna`, 2026-12-11T10:08:27.596Z, run ordinal 1 | [Luna worker probe](t3-thread://v2/cea9093d-8592-4b09-b64f-87eec55a2bab/mcp:launch:6e054d1f18f02e5354a510ee4b387fc6867228058e8859cdda6f191527e5e66f) |

These literal responses establish that the listed Codex-API routes answered the bounded probes; they do not evaluate other model behavior.

## Quota errors

### Subscription Sol

At `2026-12-09T16:58:30.242Z`, the original Sol thread recorded:

> You’ve hit your usage limit. ... try again at Dec 14th, 2026 1:49 AM.

The source provides no timezone. Preserve the quoted wall-clock text; the absolute reset instant is unknown. Source: [original Sol thread](t3-thread://v2/cea9093d-8592-4b09-b64f-87eec55a2bab/69381771-4c91-4f7d-a4c3-af63e77b5411).

### Neon

The Neon thread recorded two provider responses:

- `2026-12-10T12:42:48.916Z`: “Individual quota reached. Please upgrade your subscription to increase your limits. Resets in 62h49m8s.”
- `2026-12-10T12:42:57.064Z`: “Individual quota reached. Please upgrade your subscription to increase your limits. Resets in 62h49m0s.”

These are historical countdowns; a current absolute reset was not verified. Source: [Neon quota thread](t3-thread://v2/cea9093d-8592-4b09-b64f-87eec55a2bab/mcp:launch:573c6122dffbc942a75a9f5cb0ef6083edcfdce34250c471eac8a895fb7bd04b).

## Existing Slurm accounting receipt

Job `61411` has the recorded summary `61411|COMPLETED|0:0|120`. The `sacct` row was:

```
61411|issue34-workflow-smoke|COMPLETED|0:0|2026-12-10T20:43:07|2026-12-10T20:45:07|00:02:00|CPUcompute|1|c8
```

The accounting timestamps are cluster local time (UTC+08). Source: [Slurm 120-second smoke receipt](t3-thread://v2/cea9093d-8592-4b09-b64f-87eec55a2bab/mcp:launch:1918f765268f0871374b2701c8a5c43905cd3725969da7b2bd8037f18a261c91).

## Round status

This file assembles the supplied availability and quota evidence. The controller-owned read-only review and any approval for closing test #34 remain outside this worker record.
