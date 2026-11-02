# Cell 1 fixed-condition 7D candidate production

## Terminal state and budget

**40196 is COMPLETED/0:0 on CPUcompute/c9. All eight fixed IDs are terminal: seven complete trajectories and one numerical failure. The single budget is closed.** The producer summary is `completed_with_candidate_failures`; scheduler completion does not mean every candidate passed.

| Candidate IDs | Role | Outcome |
| --- | --- | --- |
| 0 | Registered prior-mode control, not IID | 400 M cycles + 172 RPT batches/650 RPT steps |
| 1–4, 6–7 | Six registered IID prior draws | Each completes 400 M cycles + 172 RPT batches/650 RPT steps |
| 5 | Registered IID prior draw | Nine accepted RPT100 batches/34 steps, then REST1 SolverError; zero M |

The observed completion count is 7/8 overall and 6/7 among IID prior attempts. This small pilot does not establish a general success probability. Failed ID5 was neither retried nor replaced, and no prior range was changed. Accepted totals are 2,800 M cycles and 1,213 RPT batches. The [terminal audit](40196/terminal_audit.json) combines scheduler, producer, artifact and budget evidence. [submission.json](submission.json) records the source, accounting, per-ID publication intervals and storage inventory.

Authority: [joule_mj1_7d_simulation.json](../../../configs/joule_mj1_7d_simulation.json); producer: [joule_mj1_7d_simulate.py](../../../scripts/joule_mj1_7d_simulate.py). Execution commit `f36fe87` and execution configuration SHA `fe125a19680f0eaa58081e5a1179c00fab27d79fa8fd252329f566155a2eac69` remain frozen in [source_manifest.json](40196/source_manifest.json). The canonical contract now has `execution_approved=false`, `budget_consumed=true` and a terminal receipt. A real closed-CLI probe returned exit2 before input/model/output access; unused scope is not reusable.

## Verification and observation coverage

- [Completed-candidate artifact audit](40196/run_audit.json) covers all seven complete trajectories:4,004 state/NPZ pairs,21,350 atol mappings/time axes and106,750 finite numeric arrays, reusing earlier verified candidates0–4 and incrementally auditing6/7. Combined with the failed-prefix audit, all4,013 accepted pairs/21,384 mappings and time axes are covered.
- [Candidate0 artifact audit](40196/candidate_00_audit.json) combines the frozen148-pair prefix and424 newly audited pairs. Per-wrapper positive-current and RPT top-level material metadata gaps remain explicit.
- [Candidate0 observation audit](40196/candidate_00_observation_audit.json) and [prior-candidate observation audit](40196/prior_candidates_observation_audit.json) verify finite paired raw506 and difference488 for all seven complete trajectories. Candidate5 future predictions remain NaN/masked, with no imputation.
- The [candidate5 failure audit](40196/candidate_05_failure_audit.json) additionally verifies its nine accepted wrappers/NPZ,34 mappings/time axes and state-byte SHAs; the previously verified batch8 state SHA is reused without rereading its bytes.

The [four-candidate response figure](40196/completed_candidates_observations.png) retains its original scope: control0 and prior draws1–3. It shows capacity/R differences and nominal60% R indices, with actualSOC retained as a response; it has no posterior intervals or calibrated error bars. It is not a figure of all eight attempts.

The [frozen prefix audit](40196/prefix_audit.json) remains a historical candidate0 prefix:100 M and48 RPT batches,148 artifact pairs. Its corrected baseline references and scope are preserved; no historical numerical artifact was rewritten.

## Cost and retained data

Slurm elapsed time is27,191s (07:33:11), with4 allocated CPUs and108,764 allocated core-seconds (**30.2122 allocated core-hours**). `TotalCPU=00:00:00` and blankMaxRSS provide no valid actual CPU/RSS measurement. These allocated hours are not pure DFN CPU time or a training-cost guarantee.

Successful prior candidates have observed claim-to-terminal file intervals of approximately60–74minutes, including parameter/model setup, solves, prediction and I/O. Candidate5 fails after approximately53seconds and is not a full-trajectory cost sample. All eight candidate directories retain approximately40GB (decimal), mostly native state; the exact per-ID inventory is in the journal. No state, trajectory or log has been deleted. Large NPZ/state/log artifacts remain outside Git; only selected small reports, indices and provenance are versioned.

## Remaining scientific and implementation gaps

All candidates start afresh from the same RPT100 draw942/physical-coordinate anchor, reassembling phi-dependent initial inventories. The RPT100 prefix remains unmodeled and `source_matched=false`; this is not measured-waveform replay, EOL validation or a7D posterior. A failed numerical solve is not proof of a physically impossible parameter. Using only successes would change the inference target and requires an explicit decision; current data are not marked training-ready.

The executed source rounded the declared3.900004V proxy to3.9V via `:g`. Isolated commit `6dc2a9f` has78 passing component regressions and was integrated after terminal closeout as `e5fc3c0`; the four code/test files match the tested patch exactly. See the [precision integration audit](voltage_precision_audit.json). The owned temporary worktree was removed. This is not an integrated-solver verification or a claimed REST1 fix. That closeout itself authorizes no new solve; the later independent single-batch approval is recorded below.

## Candidate5 single-batch diagnostic (40296 submitted)

The existing CLI accepts `--rpt-batch-diagnostic`; its only authority is `configs/joule_mj1_7d_simulation.json::rpt_batch_diagnostic`. User call_5a78b7fd595d420995a4dd04df34e316 approved the method and one independent run; approval snapshot `ad96e33` was submitted exactly once as **40296** (CPUcompute/c9/4CPU/24h/no-requeue), first observed RUNNING. See the [submission receipt](rpt_batch_diagnostic_submission.json). The original eight-candidate budget stays closed and its original parent bytes are preserved when the new child is removed.

The independently authorized attempt reloads only the accepted candidate5 batch8 and calls canonical RPT100 batch9 once (four steps, zero full RPT and zero M), preserving phi5,11D/hidden state, material/positive-current candidates, solver, tolerances and original Li/volume gates. The accepted native state is mapped once by the existing coupled forward. Four canonical named events and four matching jtot audits must pass before an accepted state is saved. Failure preserves its traceback and may write only the existing bounded public-IDAKLU returned y/yp observer (at most512 each), with no additional equation evaluation.

[Preparation evidence](rpt_batch_diagnostic_readiness.json) records105 checkpoint and27 CLI checks, the29 source bindings, real JSON/fixed-input identity and canonical-plan checks under model/solver construction guards, and two real closed-CLI refusals. No real checkpoint was deserialized and no new model/solver,IC,integration or training ran. Those are preparation checks, not integration results. The independently approved 40296 has not yet produced a verified diagnostic result; candidate identities and prior bounds remain unchanged.
