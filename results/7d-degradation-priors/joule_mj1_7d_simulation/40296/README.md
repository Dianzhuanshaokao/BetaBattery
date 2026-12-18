# Candidate5 RPT100 batch9 diagnostic — 40296

FAILED/1:0 on c9, 415 seconds (0.4611 allocated core-hours). One batch was entered, zero steps completed and no accepted checkpoint was published. Run allowance used up; no retries.

The progress observer raised `ContractError` before the first native solver step because its event omitted the already-computed `step_index`. This is an interface failure; REST1 and the voltage-precision hypothesis were not tested. State mapping and initial inventory checks completed before that callback.

| Evidence | Purpose |
| --- | --- |
| [summary.json](summary.json) | Original forward record and complete traceback |
| [terminal.json](terminal.json) | Original terminal counters |
| [source_manifest.json](source_manifest.json) | Approved execution snapshot |
| [terminal_audit.json](terminal_audit.json) | Scheduler closeout and failure diagnosis |

Keep these original records; do not overwrite them with a corrected run. A code repair does not renew the used numerical run allowance. Source matching, full-RPT completion, next-M eligibility and posterior qualification remain false/unavailable.

## Callback repair preparation

Commit `e567266` publishes the already-computed step index. The [repair check](callback_repair_audit.json) records RED/GREEN,46 forward checks, corrected CLI fixtures and29 prepared source bindings; it is preparation evidence, not a new solver result. The actual numerical authority remains closed.
