# Cell 1 fixed-condition 7D candidate production

## Scope and status

**40196 remains RUNNING onCPUcompute/c9; candidates0–3 have terminal status completed, and candidate4 is in progress.** Each completed candidate has400 accepted M cycles and172 accepted RPT batches/650 RPT steps. These are one mode control and three registered IID prior draws, not four independent prior draws. The remaining IDs are covered by the same single approved budget.

The authority is [joule_mj1_7d_simulation.json](../../../configs/joule_mj1_7d_simulation.json), execution commit `f36fe87`; the producer is [joule_mj1_7d_simulate.py](../../../scripts/joule_mj1_7d_simulate.py). See [submission.json](submission.json). Storage fell back from `/data/lab` permission denial to project results. Each candidate starts afresh at the RPT100 draw942/physical-coordinate anchor; no retry/refill or historical budget reuse is permitted. The first candidate failure stops that candidate; global/storage failure stops the job. No M501 or training is authorized.

### Completed verification

The [partial run audit](40196/run_audit.json) now covers candidates0–3:2288 accepted records,1600 M cycles,688 RPT batches/2600 RPT steps and12200 atol mappings. It reuses the completed candidate0 audit and newly validates candidates1–3. It does not include running candidate4 or establish the whole-job terminal state.

- [Candidate0 artifact audit](40196/candidate_00_audit.json):572 accepted records;148 earlier pairs reuse the frozen prefix audit and424 new state/NPZ pairs were newly hashed/read. All3050 step time axes/atol maps and registered gates pass within that combined evidence scope. Per-wrapper positive-current and RPT top-level material metadata gaps remain explicit.
- [Candidate0 observation encoding](40196/candidate_00_observation_audit.json):raw506 and difference488 are finite and paired; five RPT capacity scalars exactly match the four-job mode reference. The claim-to-terminal file timestamp interval is2942s, a wall proxy including I/O, not actual CPU or pure DFN time.
- [Prior candidates1–3 observation/initial-state audit](40196/prior_candidates_observation_audit.json):each produces finite paired506/488 views. The fixed11D/h/reservoir coordinates match candidate0, while phi2 changes the initial planar/crack-SEI Li inventory inversely with its molar volume. This is a saved-output/source-formula check with no new model evaluation. The subsequent [partial run audit](40196/run_audit.json) also verifies all state/NPZ artifacts of candidates1–3.

A [four-candidate response figure](40196/completed_candidates_observations.png) compares the completed mode control and prior draws1–3 with source differences. It shows M/RPT capacity changes and R changes at the nominal60% reference index; actualSOC remains a response. The figure is descriptive and has no posterior bands or calibrated error bars.

Encoded NPZ files remain local with SHA/roundtrip evidence in the reports. Raw native states, trajectories and logs are retained outside Git; only selected small audit/index/manifest files enter Git. The four completed candidates occupy5.03–5.13GiB each, mostly native states; these artifacts remain retained. The complete job budget is still open. Source matching, parameter truth, physical verdict, likelihood and training readiness remain false; these results do not establish a7D posterior.

## Accepted-prefix verification

The [40196 prefix audit](40196/prefix_audit.json) freezes candidate0 at100 accepted M101–200 cycles,20 RPT100 batches and28 RPT200 batches. It verifies148 state/NPZ artifacts,3910 finite arrays and782 strict time axes/atol mappings under the original gates. This is a completed audit of that prefix, not a candidate/job terminal verdict. The report retains the missing explicit positive-current wrapper flag and material top-level RPT flag as provenance gaps; source wiring and180/181 layouts are recorded separately. Its selected baseline scalar comparison references were corrected and independently rechecked; no runtime artifact or physics setting changed.
