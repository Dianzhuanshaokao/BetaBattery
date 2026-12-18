# Fixed candidate5 corrected full trajectory — 40318

## Result and limits

COMPLETED/0:0 on CPUcompute/c9: **400 M cycles,5 RPT protocols,172 RPT batches and572 accepted artifact records**. All3,050 named phases/component-atol checks passed the original checks. This is one fixed conditional prior candidate, not a trained7D posterior or a parameter-truth verdict.

The run starts again from the RPT100 joint11D draw942 and registered physical-coordinate anchor, reassembling phi-dependent initial inventory. It uses the corrected cutoff formatter throughout; it does not continue from40196/40305 states. RPT100 is a74-step conditional tail with an unmodeled prefix; later RPTs each use144 nominal steps. source_matched=false.

There is an unresolved native IC diagnostic in stderr. The current installed extension has unchecked IDACalcIC return paths, but the specific40318 call/phase and scientific effect are not established. See the [static IC check](native_ic_diagnostic_audit.json). Completion under existing acceptance checks does not establish native-IC-error-free execution or release training eligibility.

## Evidence and entry points

| File | Purpose |
| --- | --- |
| [submission.json](submission.json) | Independent approval, single submission and29 source bindings |
| [source_manifest.json](source_manifest.json) | Unmodified execution rules snapshot |
| [summary.json](summary.json) / [terminal.json](terminal.json) | Original full-scope outcome and counters |
| [candidate_05/summary.json](candidate_05/summary.json) | Prediction, identity, trajectory and accepted-artifact catalog |
| [prefix_audit.json](prefix_audit.json) | Fixed check through M154 |
| [candidate_05_audit.json](candidate_05_audit.json) | Remaining498 records plus bound-prefix reuse; complete artifact checks |
| [terminal_audit.json](terminal_audit.json) | Scheduler, cost, qualification and selected artifact hashes |
| [native_ic_diagnostic_audit.json](native_ic_diagnostic_audit.json) | Raw IC diagnostic, source/binary facts and unresolved call identity |
| [progress_payload_audit.json](progress_payload_audit.json) | Bounded source check of repeated RPT log payloads |
| [logging_patch_audit.json](logging_patch_audit.json) | Pure logging patch prepared in isolation and merged only after terminal |
| [candidate_observations.png](candidate_observations.png) | Descriptive capacity/R/SOC comparison; not posterior intervals |

The post-run `candidate_05_observation.npz` has11 fields, raw506/difference488 and masks, encoded from this job with the approved deterministic operator and checked elementwise after round-trip. The simulation itself had not written this encoding; it was added after terminal with0 new model/IC/integration/training. All506/488 paired predictions are finite. Do not mix this file with legacy40196 predictions as one unqualified generator dataset.

## Verification and cost

The74-record prefix was reused only after matching its JSON/NPZ hashes. The other498 records were checked directly. All15,250 numerical arrays /6,329,420 values are finite; step times and within-record concatenations strictly increase. Maximum absolute Li residual is1.03e−15mol under2e−9mol, and volume residual1.94e−21m³ under1e−11m³. Native files were only stat-checked against writer size/SHA/round-trip declarations; no postrun deserialization or independent native rehash was performed.

Wall time:1:34:00;4 allocated CPUs =6.2667 allocated core-hours. TotalCPU=00:00:00 and missing MaxRSS do not establish actual zero usage. At the accounting observation, result files occupied5.47GB and logs3.77GB (9.24GB combined), before final postprocessing reports/plot. These are one candidate's costs, not a production-scale guarantee.

## Maintenance

The independent run allowance is used up (`9250fc6`); no retries/refills or reuse of remaining run allowance. Keep original scientific records, arrays, states and logs locally. Only selected compact reports and this figure enter Git. Logging patch `9d39ddd` was merged after completion; it does not rewrite this job's manifest or results and had no new DFN/IC/integration. Temporary worktree was removed after byte-equal integration; restore code from Git rather than depending on a temporary path.

Training data scale/split/hyperparameters, native-diagnostic usage policy, posterior/SBC/P2D run allowances and trained posterior remain unapproved or unimplemented. This completed forward run does not close the overall7D goal.
