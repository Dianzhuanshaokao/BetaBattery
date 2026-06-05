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
[RECORDS:degradation_config.json;sbi_engine.py;run_sequential_calibration.sbatch]
[STATUS:Iteration_1_Done_CP2_Refinement_Observed_CP2_CP3_Not_Yet_Persisted]
```
