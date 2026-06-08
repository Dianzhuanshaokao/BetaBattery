# Conversation Memory Summary (2026-06-05)

This document summarizes the dialogue context, key technical discoveries, modifications, and experimental status from the development session on June 5, 2026.

---

## 🎯 1. Key Objectives & Scope
The focus of this session was resolving the sequential calibration failures at Checkpoint 2 and Checkpoint 3 for the LG M50 Standard Cycle cell (`25T_1C_Expt5_StandardCycle_cell_D`), running on the remote cluster node `c1`.

---

## 🔍 2. Analysis & Technical Discoveries

### A. Cracking Failure & Critical Stress Independence
* **Observation**: All simulations in Iteration 2 (Checkpoint 2) terminated early at cycle 99 (completed 63–66 steps of Checkpoint 2) due to `event: negative particle crack length larger than particle radius`. 
* **Root Cause**: By inspecting PyBaMM's source code, we discovered that `"critical stress"` is only used in the stress-driven loss of active material (LAM) submodel. It is entirely absent from the crack propagation rate equations:
  $$dl_{cr}/dt = k_{cr} (dK_{SIF})^{m_{cr}} / 3600$$
  Therefore, increasing critical stress from 60 MPa to 1 GPa had zero effect on the crack growth rate, and crack length deterministic progression inevitably hit the particle radius limit at cycle 99.
* **Fix**: In `configs/degradation_config.json`, the negative electrode cracking rate factor was reduced 10x to `3.9e-21` (nominal was `3.9e-20`) to allow simulations to survive past 156 cycles (matching the experimental cell's survival).

### B. SBI Pipeline Robustness against Early Termination
* **Root Cause**: The prior code returned `None` in the feature extraction if a simulation did not complete the requested checkpoints. In Iteration 2, since all 1000 simulations terminated early, they all returned `None`, which crashed the SBI pipeline or fell back to non-informative prior midpoints.
* **Fix**: In `src/calibration/sbi_engine.py`, the feature extraction was updated to return penalized boundary features (e.g. SOH = 0%, DCIR = 1.0 Ohm) instead of `None`. This allows the neural density estimator (MAF) to train successfully and learn to avoid parameter regions that cause solver non-convergence or early stopping.

---

## 🛠️ 3. Implementations & Run History

### A. Cracking Rate Override & SBI Code Refinement
* **Code Modification 1**: Updated `"Negative electrode cracking rate factor [m.(Pa.m0.5)-m_cr]"` to `3.9e-21` in `configs/degradation_config.json`.
* **Code Modification 2**: Replaced `return None` on missing checkpoints with penalized dummy values (which clip to extreme boundaries) in `src/calibration/sbi_engine.py`.

### B. Slurm Job 31598 Submission (node `c1`)
* Submitted sequential calibration with 1000 simulations and 32 parallel jobs:
  * **Job ID**: `31598`
  * **Node**: `c1`
  * **Observed Status**: Iteration 1 (Checkpoint 1, Cycle 78) completed successfully and was written to `results/parameter_aging_trajectory.json`. Iteration 2 (Checkpoint 2, Cycle 156) reached the posterior candidate refinement stage in the local Slurm logs, confirming that the cycle 99 cracking failures were bypassed.

### C. Local Skill Installation
* Installed the project-local RecallMax skill from `.agents/skills/recallmax` into the local Codex skills directory at `/home/zxsun/.codex/skills/recallmax`.
* The skill is available for future sessions after restarting Codex.

### D. Repository Cleanup and Commit
* Updated `README.md` to document that the project uses the Conda-created `pp` environment (`conda activate pp`).
* Cleaned stale README project status: replaced the old Job 30867 / Expt2 note with the current Job 31598 / Expt5 cell D calibration status, and corrected the calibration spec description from 5 parameters to 6 parameters.
* Removed the default `--force-fresh` flag from `slurm/run_sequential_calibration.sbatch` so resubmitted sequential calibration jobs use checkpoint-level resume instead of overwriting checkpoint 1.
* Created local commit `0ab65df chore: clean calibration run state` containing README cleanup, cracking stability config, SBI early-termination handling, Slurm resume cleanup, and this memory document.
* Remaining uncommitted item after the commit: ignored runtime artifact `results/sbi_predictive_check.png`.

---

## 📈 4. Posterior Segmented Predictive Check
* **Status**: Pending completion and persistence of checkpoints 2 and 3 from Slurm Job 31598.

---

## 🗜️ 5. High-Density Token Sequence (RecallMax Compression)
```text
[SESSION:2026-06-05][TARGET:CellD_Expt5_StandardCycle][TASK:Sequential_Calibration_CP3]
[RESOLVED:PyBaMM_cracking_rate_factor_scaled_3.9e-21_prevents_cycle_99_crack_limit]
[RESOLVED:SBI_robustness_via_penalized_features_on_failure_instead_of_None]
[SLURM_SUBMIT:Job_31598_node_c1_jobs_32_sims_1000]
[SKILL_INSTALL:RecallMax_project_skill_copied_to_/home/zxsun/.codex/skills/recallmax]
[CLEANUP:README_pp_env_6param_status_job31598;slurm_removed_force_fresh_for_resume]
[COMMIT:0ab65df_chore_clean_calibration_run_state]
[RECORDS:degradation_config.json;sbi_engine.py;run_sequential_calibration.sbatch;README.md;docs/memory/conversation_summary_2026-06-05.md]
[STATUS:Iteration_1_Done_CP2_Refinement_Observed_CP2_CP3_Not_Yet_Persisted]
```

---

## 2026-06-07 RecallMax Update

### Current Calibration Semantics
* The project now uses explicit **cumulative CP0..CPK calibration** semantics.
* CP0 is a real SBI iteration, not just an implicit anchor:
  * CP0 trains on observed CP0 initial-state data and produces `theta_0`.
  * CP1 trains on observed CP0..CP1 and produces `theta_1`.
  * CP2 trains on observed CP0..CP2 and produces `theta_2`.
  * CP3 trains on observed CP0..CP3 and produces `theta_3`.
* `--max-checkpoints 3` now means final checkpoint id CP3, with calibration checkpoints `[0, 1, 2, 3]`.

### Code Changes
* `src/calibration/run_sequential_calibration.py`
  * Added checkpoint discovery that includes CP0.
  * Added cumulative active checkpoint windows anchored at CP0.
  * A fresh run now saves CP0 as the first record in `results/parameter_aging_trajectory.json`.
* `src/calibration/plot_predictive_check.py`
  * Reworked posterior predictive check to require and plot all configs `theta_0..theta_K`.
  * Each config is simulated from checkpoint 0 to the final requested checkpoint, e.g. CP3.
  * Removed nominal/uncalibrated plotting from the check figure.
* `README.md`
  * Updated to document cumulative CP0..CPK semantics and the new multi-config check plot.
* Tests added/updated in `tests/test_sequential_resume.py` and `tests/test_sbi.py`.

### Verification
* `pytest tests/test_sbi.py tests/test_sequential_resume.py -q` passed: `11 passed`.
* `python -m compileall -q src tests` passed.
* `git diff --check` passed.
* Local CP0-only calibration smoke test passed and produced a valid parameter set.

### Current Slurm Run
* Submitted fresh overwrite run:
  * Job ID: `31663`
  * Node: `c1`
  * Job name: `beta-sequential-calibration-cp0`
  * Command: sequential calibration with `--simulations 1000 --jobs 32 --folders 25T_1C_Expt5_StandardCycle_cell_D --force-fresh --max-checkpoints 3`
* Latest observed status:
  * `squeue` shows job `31663` is `RUNNING` on `c1`.
  * CP0 completed successfully and wrote `results/parameter_aging_trajectory.json`.
  * CP0 saved parameters:
    * `sei_lithium_diffusivity`: `5.32582661832251e-19`
    * `plating_rate_constant`: `5.88212312601876e-11`
    * `negative_lam_rate`: `2.5934020976718303e-09`
    * `negative_critical_stress`: `174467858.8396307`
    * `positive_lam_rate`: `1.2476182924246564e-16`
    * `positive_critical_stress`: `231825359.5778768`
  * CP1 is currently running; logs show the CP1 parallel simulation stage has started.
* Persistent warning:
  * Torch CUDA initialization warns that the NVIDIA driver is too old, so SBI training currently runs on CPU. This was present before and is an environment/runtime limitation, not a new code error.

### High-Density RecallMax Compression
```text
[SESSION:2026-06-07][PROJECT:BetaBattery][SEMANTICS:Cumulative_CP0_to_CPK]
[CHANGE:CP0_real_SBI_iteration_theta0;max_checkpoints_is_final_cp_id]
[PLOT:theta0_theta1_theta2_theta3_each_simulated_from_CP0_to_CP3;no_uncalibrated_curve]
[VERIFY:pytest_11_passed;compileall_passed;diff_check_passed;CP0_smoke_passed]
[SLURM:job31663_c1_RUNNING_force_fresh_sims1000_jobs32_CellD_CP0_CP3]
[RESULT:CP0_complete_trajectory_written;CP1_running]
[WARN:torch_cuda_driver_old_CPU_fallback]
```
