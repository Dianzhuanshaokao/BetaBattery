# Cell 1 fixed-condition 7D candidate production

## Scope and status

**40196 remains RUNNING onCPUcompute/c9; candidates0–4 have terminal status completed; candidate5 stopped at RPT100 REST1 with a SolverError, and candidate6 is in progress.** Each completed candidate has400 accepted M cycles and172 accepted RPT batches/650 RPT steps. The completed set contains one mode control and four registered IID prior draws. Candidate5 remains a failed registered prior attempt; no retry or replacement occurred. The remaining IDs are covered by the same single approved budget.

The authority is [joule_mj1_7d_simulation.json](../../../configs/joule_mj1_7d_simulation.json), execution commit `f36fe87`; the producer is [joule_mj1_7d_simulate.py](../../../scripts/joule_mj1_7d_simulate.py). See [submission.json](submission.json). Storage fell back from `/data/lab` permission denial to project results. Each candidate starts afresh at the RPT100 draw942/physical-coordinate anchor; no retry/refill or historical budget reuse is permitted. The first candidate failure stops that candidate; global/storage failure stops the job. No M501 or training is authorized.

### Completed verification

The [partial run audit](40196/run_audit.json) now covers completed candidates0–4:2860 accepted records,2000 M cycles,860 RPT batches/3250 RPT steps and15250 atol mappings. It reuses the completed candidate0 audit and validates candidates1–4. It does not audit failed candidate5 or running candidate6 or establish the whole-job terminal state.

- [Candidate0 artifact audit](40196/candidate_00_audit.json):572 accepted records;148 earlier pairs reuse the frozen prefix audit and424 new state/NPZ pairs were newly hashed/read. All3050 step time axes/atol maps and registered gates pass within that combined evidence scope. Per-wrapper positive-current and RPT top-level material metadata gaps remain explicit.
- [Candidate0 observation encoding](40196/candidate_00_observation_audit.json):raw506 and difference488 are finite and paired; five RPT capacity scalars exactly match the four-job mode reference. The claim-to-terminal file timestamp interval is2942s, a wall proxy including I/O, not actual CPU or pure DFN time.
- [Prior candidates1–5 observation/initial-state audit](40196/prior_candidates_observation_audit.json):completed candidates1–4 produce finite paired506/488 views; failed candidate5 preserves missing predictions and masks. The fixed11D/h/reservoir coordinates match candidate0, while phi2 changes the initial planar/crack-SEI Li inventory inversely with its molar volume. This is a saved-output/source-formula check with no new model evaluation. The subsequent [partial run audit](40196/run_audit.json) also verifies all state/NPZ artifacts of candidates1–4.

A [four-candidate response figure](40196/completed_candidates_observations.png) compares the completed mode control and prior draws1–3 with source differences. It shows M/RPT capacity changes and R changes at the nominal60% reference index; actualSOC remains a response. The figure is descriptive and has no posterior bands or calibrated error bars.

Encoded NPZ files remain local with SHA/roundtrip evidence in the reports. Raw native states, trajectories and logs are retained outside Git; only selected small audit/index/manifest files enter Git. The four completed candidates occupy5.03–5.13GiB each, mostly native states; these artifacts remain retained. The complete job budget is still open. Source matching, parameter truth, physical verdict, likelihood and training readiness remain false; these results do not establish a7D posterior.

## Accepted-prefix verification

The [40196 prefix audit](40196/prefix_audit.json) freezes candidate0 at100 accepted M101–200 cycles,20 RPT100 batches and28 RPT200 batches. It verifies148 state/NPZ artifacts,3910 finite arrays and782 strict time axes/atol mappings under the original gates. This is a completed audit of that prefix, not a candidate/job terminal verdict. The report retains the missing explicit positive-current wrapper flag and material top-level RPT flag as provenance gaps; source wiring and180/181 layouts are recorded separately. Its selected baseline scalar comparison references were corrected and independently rechecked; no runtime artifact or physics setting changed.

## First failed candidate

[Candidate5 original failure audit](40196/candidate_05_failure_audit.json) preserves the unique full traceback, last accepted batch8 checkpoint SHA and zero initial solid/liquid alignment residuals. Nine RPT100 batches/34 accepted steps precede batch9:CC completes, REST1 raises `IDA_ERR_FAIL`, then pulse/rest2 remain unattempted. Raw/difference future paired coverage is zero; NaN/mask retains missing predictions. This is a numerical solver error with physical root cause undetermined, not evidence that phi5 is physically impossible. The accepted prefix and failed attempt remain retained; the job continues under the approved per-candidate stop policy.

A separate frozen-code precision finding rounds the declared3.900004V proxy to3.9V through `:g`. Isolated commit `6dc2a9f` preserves float round trips and passes78 component regressions, but is **not merged into the live run** and is not a claimed SolverError fix. New diagnostic solves require an independent budget.
