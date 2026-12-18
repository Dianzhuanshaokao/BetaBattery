# Cell 1 fixed-condition 7D candidate production

## Terminal state and run allowance

**40196 is COMPLETED/0:0 on CPUcompute/c9. All eight fixed IDs are terminal: seven complete trajectories and one numerical failure. The single run allowance is used up.** The producer summary is `completed_with_candidate_failures`; scheduler completion does not mean every candidate passed.

| Candidate IDs | Role | Outcome |
| --- | --- | --- |
| 0 | Registered prior-mode control, not IID | 400 M cycles + 172 RPT batches/650 RPT steps |
| 1–4, 6–7 | Six registered IID prior draws | Each completes 400 M cycles + 172 RPT batches/650 RPT steps |
| 5 | Registered IID prior draw | Nine accepted RPT100 batches/34 steps, then REST1 SolverError; zero M |

The observed completion count is 7/8 overall and 6/7 among IID prior attempts. This small pilot does not establish a general success probability. Failed ID5 was neither retried nor replaced, and no prior range was changed. Accepted totals are 2,800 M cycles and 1,213 RPT batches. The [terminal check](40196/terminal_audit.json) combines scheduler, producer, artifact and run allowance evidence. [submission.json](submission.json) records the source, accounting, per-ID publication intervals and storage inventory.

Authority: [joule_mj1_7d_simulation.json](../../../configs/joule_mj1_7d_simulation.json); producer: [joule_mj1_7d_simulate.py](../../../scripts/joule_mj1_7d_simulate.py). Execution commit `f36fe87` and execution configuration SHA `fe125a19680f0eaa58081e5a1179c00fab27d79fa8fd252329f566155a2eac69` remain fixed in [source_manifest.json](40196/source_manifest.json). The canonical rules file now has `execution_approved=false`, `budget_consumed=true` and a final confirmation record. A real closed-CLI probe returned exit2 before input/model/output access; unused scope is not reusable.

## Verification and observation coverage

- [Completed-candidate artifact check](40196/run_audit.json) covers all seven complete trajectories:4,004 state/NPZ pairs,21,350 atol mappings/time axes and106,750 finite numeric arrays, reusing earlier verified candidates0–4 and incrementally auditing6/7. Combined with the failed-prefix check, all4,013 accepted pairs/21,384 mappings and time axes are covered.
- [Candidate0 artifact check](40196/candidate_00_audit.json) combines the frozen148-pair prefix and424 newly checked pairs. Per-wrapper positive-current and RPT top-level material metadata gaps remain explicit.
- [Candidate0 observation check](40196/candidate_00_observation_audit.json) and [prior-candidate observation check](40196/prior_candidates_observation_audit.json) verify finite paired raw506 and difference488 for all seven complete trajectories. Candidate5 future predictions remain NaN/masked, with no imputation.
- The [candidate5 failure check](40196/candidate_05_failure_audit.json) additionally verifies its nine accepted wrappers/NPZ,34 mappings/time axes and state-byte SHAs; the previously verified batch8 state SHA is reused without rereading its bytes.

The [four-candidate response figure](40196/completed_candidates_observations.png) retains its original scope: control0 and prior draws1–3. It shows capacity/R differences and nominal60% R indices, with actualSOC retained as a response; it has no posterior intervals or calibrated error bars. It is not a figure of all eight attempts.

The [fixed prefix check](40196/prefix_audit.json) remains a historical candidate0 prefix:100 M and48 RPT batches,148 artifact pairs. Its corrected baseline references and scope are preserved; no historical numerical artifact was rewritten.

## Cost and retained data

Slurm elapsed time is27,191s (07:33:11), with4 allocated CPUs and108,764 allocated core-seconds (**30.2122 allocated core-hours**). `TotalCPU=00:00:00` and blankMaxRSS provide no valid actual CPU/RSS measurement. These allocated hours are not pure DFN CPU time or a training-cost guarantee.

Successful prior candidates have observed claim-to-terminal file intervals of approximately60–74minutes, including parameter/model setup, solves, prediction and I/O. Candidate5 fails after approximately53seconds and is not a full-trajectory cost sample. All eight candidate directories retain approximately40GB (decimal), mostly native state; the exact per-ID inventory is in the journal. No state, trajectory or log has been deleted. Large NPZ/state/log artifacts remain outside Git; only selected small reports, indices and source records are versioned.

## Remaining scientific and implementation gaps

All candidates start afresh from the same RPT100 draw942/physical-coordinate anchor, reassembling phi-dependent initial inventories. The RPT100 prefix remains unmodeled and `source_matched=false`; this is not measured-waveform replay, EOL validation or a7D posterior. A failed numerical solve is not proof of a physically impossible parameter. Using only successes would change the inference target and requires an explicit decision; current data are not marked training-ready.

The executed source rounded the declared3.900004V proxy to3.9V via `:g`. Isolated commit `6dc2a9f` has78 passing component regressions and was integrated after terminal closeout as `e5fc3c0`; the four code/test files match the tested patch exactly. See the [precision integration check](voltage_precision_audit.json). The owned temporary worktree was removed. This is not an integrated-solver verification or a claimed REST1 fix. That closeout itself approves no new solve; the later independent single-batch approval is recorded below.

## Candidate5 single-batch diagnostic (40296 failed, run allowance used up)

The existing CLI accepts `--rpt-batch-diagnostic`; its only authority is `configs/joule_mj1_7d_simulation.json::rpt_batch_diagnostic`. User call_5a78b7fd595d420995a4dd04df34e316 approved the method and one independent run; approval snapshot `ad96e33` was submitted exactly once as **40296** (CPUcompute/c9/4CPU/24h/no-requeue), first observed RUNNING and terminal FAILED/1:0 after415 seconds. Its run allowance is now closed (`55a242e`), with `execution_approved=false` and `budget_consumed=true`. See the [submission confirmation record](rpt_batch_diagnostic_submission.json) and [terminal check](40296/terminal_audit.json). The original eight-candidate run allowance stays closed and its original parent bytes are preserved when the new child is removed.

The independently approved attempt reloads only the accepted candidate5 batch8 and calls canonical RPT100 batch9 once (four steps, zero full RPT and zero M), preserving phi5,11D/hidden state, material/positive-current candidates, solver, tolerances and original Li/volume checks. The accepted native state is mapped once by the existing coupled forward. Four canonical named events and four matching jtot checks must pass before an accepted state is saved. Failure preserves its traceback and may write only the existing bounded public-IDAKLU returned y/yp observer (at most512 each), with no additional equation evaluation.

[Preparation evidence](rpt_batch_diagnostic_readiness.json) records105 checkpoint and27 CLI checks, the29 source bindings, real JSON/fixed-input identity and canonical-plan checks under model/solver construction guards, and two real closed-CLI refusals. No real checkpoint was deserialized and no new model/solver,IC,integration or training ran. Those are preparation checks, not integration results. The actual run loaded/mapped its accepted source and passed initial inventory alignment, then its first on_step_start callback raised ContractError because the producer omitted its already-computed step_index. Installed PyBaMM calls this callback before solver.step: zero numerical steps completed, no accepted state or native error sidecar, and no REST1/voltage-precision comparison. Candidate identities and prior bounds remain unchanged. Correcting this metadata interface does not approve another numerical attempt.

The callback repair is committed as `e567266`: it publishes the existing step index, with46 forward tests passing. CLI checks gave25 passes plus two fixtures coupled to the former approval state; the two fixtures now explicitly select their synthetic method state and both pass. Three documentation checks pass. The [repair check](40296/callback_repair_audit.json) records29 prepared source hashes and JSON-only preflight on an in-memory updated source list; the on-disk 40296 rules file remains closed with its historical hashes. A corrected numerical attempt requires a new independent run allowance.

The [all-candidate observation inventory](40196/candidate_observation_inventory.json) binds all eight IDs and existing NPZ files (11 fields, raw506/difference488/theta7). Seven complete candidates have fully paired outputs; failed candidate5 has zero paired future outputs. This compact metadata inventory retains the non-IID control and IID failures, without duplicating arrays or designating a training dataset.

## Corrected single-batch verification — 40305

User call_4817c677767744bf8f6cbfe2365bc518 approved a new independent CPUcompute/c9/4CPU/24h/no-requeue attempt, with the same accepted40196 batch8 and four-step batch9 scope. Approval snapshot `1d95425` changes only the diagnostic source hash for metadata repair `e567266`; the original phi/model/solver/tolerances/checks remain fixed. Submitted once as40305, first observed RUNNING at15:53:58 Asia/Shanghai. The [submission confirmation record](40305/submission.json) binds the actual manifest configuration. 40305 subsequently COMPLETED/0:0 in330 seconds; four steps including REST1 and all original checks passed, and its run allowance is used up (`a1b9fed`). See the [single-batch closeout](40305/README.md). Li residual5.27e−16mol and volume residual1.07e−21m³ pass their unchanged checks;20 numerical arrays are finite and saved state SHA matches the writer. This is one batch from the legacy-prefix source, not a corrected complete candidate trajectory;40296 remains failed and no old run allowance is reused. The next code preparation reuses the existing full runner for fixedcandidate5 from the original RPT100 parameter anchor, with no continuation from40305 and no new numerical authority.

## Dataset recipe boundary

A scalar check of all34 registered Fresh cutoff proxies found31 changed by the old six-significant-digit formatter, with a maximum absolute voltage difference of5µV. Round-trip formatting preserves all34 registered floats; see the extended [precision check](voltage_precision_audit.json). This small input change does not bound trajectory, R/capacity or posterior differences, and does not prove why REST1 failed. The seven complete40196 trajectories retain their legacy executed recipe; a corrected single-batch result does not certify them as corrected-recipe training samples or approve silently pooling recipes. This check performed no model construction, IC, integration or training.

## Fixedcandidate5 full-trajectory verification — 40318 completed, run allowance used up

Commit `024343d` adds `--candidate-trajectory-verification` to the same CLI/Slurm and a default-closed child in the same authority JSON. It selects only registeredcandidate5, reassembles its inventory from the original RPT100 draw942/physical anchor and uses the existing400M/5RPT runner. It does not consume40305 or40196 native states. All34 cutoff proxies use the corrected round-trip representation throughout.

The [readiness report](candidate_trajectory_verification_readiness.json) records34 CLI tests,7 focused checks after preserving the old compact-summary default,29 source bindings, three40305 qualification JSONs and guarded real fixed-input/plan preflight. Numerical constructor calls and native-state reads were zero; the actual unapproved CLI exits2 without creating output. Five RPT plans total172 batches/650 steps; completion also requires400 M and572 accepted records. Incomplete runs keep their original failure and return nonzero. The old eight-candidate and40305 authorities remain closed; the later independent approval and submission are recorded below. Even success would certify one corrected conditional candidate, not an inference dataset, source-matched replay or7D posterior.

User call_5dc056be01a34a70ae85529a8703943d approved the exact fixedcandidate5 range. Approval snapshot `3dcef98` was submitted once as40318, first confirmed RUNNING on c9 at17:00:32 Asia/Shanghai (4CPU/24h/no-requeue). The [submission confirmation record](40318/submission.json) matches the actual manifest config SHA. Project fallback space is20,814GiB; lab storage was unavailable and the existing fallback selected this result root. No numerical source changed after approval. 40318 subsequently COMPLETED/0:0 and its400M/5RPT scope was verified; the independent run allowance is used up by9250fc6. See the [complete closeout](40318/README.md). No other candidate/M501/training or production switch was executed. First failure stops without retry, replacement or reuse of old run allowance.

40318 milestone: all20 RPT100 batch records were read and verified completed/accepted with named events and boundary checks; M101 was also accepted, so the new run has entered the M sequence from the original parameter anchor. This was a running-stage milestone; the final closeout above supersedes that observation. Native states were not deserialized for this milestone observation.

The [bounded progress-payload check](40318/progress_payload_audit.json) identifies repeated cumulative RPT records in stdout, using source inspection plus at most4KiB from each log end. The projection was prepared in an isolated worktree and merged only after40318 terminated and its run allowance used up (`9d39ddd`); the executed29-source snapshot and scientific JSON/NPZ/state artifacts were not rewritten.

The [bounded prefix check](40318/prefix_audit.json) verifies only RPT100 batch00–19 plus M101–154:74 accepted records,398 phase/check mappings and1,990 finite numeric arrays. Step clocks and within-record concatenations strictly increase. Maximum observed Li residual is9.71e−16mol and volume residual1.56e−21m³ under the unchanged checks. JSON/NPZ hashes are recorded; native files were only stat-checked against writer metadata, without deserialization or independent native hash verification. This prefix can be reused at terminal closeout if its bound artifacts remain unchanged; it is not full-trajectory or inference acceptance.

40318 next milestone: RPT200 completed its38 registered batches and the accepted M sequence continued beyond200 (latest confirmedM262 at elapsed37:53). RPT300 had not started at that observation. That was a running-stage observation; the final closeout now verifies full execution and uses up its run allowance. Neither milestone nor full forward completion establishes inference-data eligibility.


## 40318 final closeout

[40318](40318/README.md) completed the corrected fixedcandidate5 trajectory:400M,5RPT,172 accepted batches,3,050 phases/checks and572 accepted records. All15,250 arrays are finite. Post-run approved encoding supplies raw506/difference488 with complete paired masks; it is not mixed with40196. Wall time94minutes corresponds to6.2667 allocated core-hours; actual CPU/RSS accounting is unavailable. Native files were not independently rehashed/deserialized in postrun check.

The [IC diagnostic check](40318/native_ic_diagnostic_audit.json) preserves one native linesearch error and verifies unchecked IDACalcIC return paths in the current installed extension. It does not identify the runtime call or prove scientific impact/absence of impact. Training eligibility remains false. [The descriptive figure](40318/candidate_observations.png) shows one fixed prior point, including source/model SOC-response mismatch; it is not inferred parameters or posterior uncertainty.

## IC文本与步骤关联入口（方法/代码准备）

[准备检查](ic_step_context_readiness.json)对应同一权威JSON的`ic_step_context`与既有CLI/Slurm的`--ic-step-context`。拟从40318候选5已接受RPT500 batch17进入batch18一次、两步CC/CV，记录原Python step窗口的stderr追加字节；当前`execution_approved=false`、无新作业。309项相关检查、真实JSON/stat及Fresh计划通过；没有读取真实pickle或运行新DFN/IC/积分。拟议资源为c5/4CPU/24h/no-requeue，须独立确认；共享Slurm头仍为旧模式保留c9，获批的新模式提交命令须显式`--nodelist=c5`。

窗口关联不提供native IC返回码/次数、恢复或因果结论；缺失/截断/写入失败不能作为无错误证据。此次不改旧40318判定、恢复运行额度或授予训练允许。
