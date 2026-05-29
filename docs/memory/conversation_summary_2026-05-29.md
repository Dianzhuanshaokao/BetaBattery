# Conversation Memory Summary (2026-05-29)

This document summarizes the dialogue context, key technical discoveries, modifications, and experimental status from the development session on May 29, 2026.

---

## 🎯 1. Key Objectives & Scope
The focus of this session was resolving the flat SOH simulation predictions and poor $dQ/dV$ curve overlap identified in the posterior predictive checks of the sequential calibration. We also evaluated data cleaning concerns regarding LLI/LAM metrics and EFC vs. physical cycle counts.

---

## 🔍 2. Analysis & Technical Discoveries

### A. Flat SOH & Calibration Collapse Root Cause
* **Observation**: Prior SOH simulations remained completely flat, and calibrated parameters collapsed back to prior midpoints.
* **Root Cause**: The simulator initializes its cycling loop at Checkpoint 1 (Cycle 517) with $100\%$ capacity. However, the target experimental features had Checkpoint 1 capacity at $97.838\%$ of its absolute beginning-of-life (BOL) value. This scale offset caused the neural density estimator (MAF) to fail to find a valid parameter path, defaulting to prior midpoints.
* **Fix**: In `src/calibration/sbi_engine.py`, experimental SOH targets were normalized relative to Checkpoint 1, establishing a unified $100\%$ base.

### B. EFC vs. Physical Cycles Verification
* **Kirkaldy 2024 Protocol**: Cell C runs a 70%–85% SOC cycling window (15% DOD), meaning 1 physical cycle = 0.15 EFC.
* **Simulator Alignment**: The DFN simulator reads the physical cycles (517, 1034...) from `summary.csv` and simulates them using the exact 70%–85% SOC cycle script. The charge throughput and active duration are physically consistent. RPT cycling aging is negligible (< 1.3% throughput) and safely omitted.

---

## 🛠️ 3. Implementations & Run History

### A. SOH Feature Base Realignment
* **Code Modification**: Normalized all experimental SOH values by dividing them by Checkpoint 1 SOH in `sbi_engine.py`.
* **Verification Run**: Configured `slurm/run_sequential_calibration.sbatch` to limit training to 3 checkpoints via `--max-checkpoints 3` and `--force-fresh`.

### B. Slurm Job 31143 Results (node `c11`)
The sequential calibration completed successfully for all 3 checkpoints, showing a realistic parameter drift:
* **Checkpoint 1 (Cycle 517)**:
  * `sei_lithium_diffusivity`: $4.10 \times 10^{-20}$ m²/s
  * `plating_rate_constant`: $3.48 \times 10^{-10}$ m/s
  * `negative_lam_rate`: $6.64 \times 10^{-11}$ 1/s
  * `negative_critical_stress`: $2.92 \times 10^{7}$ Pa
  * `positive_lam_rate`: $1.57 \times 10^{-10}$ 1/s
* **Checkpoint 2 (Cycle 1034)**:
  * `sei_lithium_diffusivity`: $4.57 \times 10^{-20}$ m²/s
  * `plating_rate_constant`: $1.76 \times 10^{-10}$ m/s
  * `negative_lam_rate`: $7.86 \times 10^{-11}$ 1/s
  * `negative_critical_stress`: $3.67 \times 10^{7}$ Pa
  * `positive_lam_rate`: $1.09 \times 10^{-10}$ 1/s
* **Checkpoint 3 (Cycle 1551)**:
  * `sei_lithium_diffusivity`: $3.69 \times 10^{-20}$ m²/s
  * `plating_rate_constant`: $3.93 \times 10^{-11}$ m/s
  * `negative_lam_rate`: $7.00 \times 10^{-11}$ 1/s
  * `negative_critical_stress`: $3.46 \times 10^{7}$ Pa
  * `positive_lam_rate`: $1.47 \times 10^{-10}$ 1/s

---

## 📈 4. Posterior Segmented Predictive Check
Ran `plot_predictive_check.py --max-checkpoints 3` on the remote cluster to validate the parameter outputs:
* **SOH Capacity Fade**: The calibrated segmented model closely follows the experimental SOH values, replacing the incorrect nominal slope.
* **Voltage Discharge Curve (Cycle 1551)**: Strong alignment in the voltage profiles and discharge capacity limits.
* **dQ/dV Peak Shifts (Cycle 1551)**: Calibrated model recovers experimental dQ/dV peak positions and magnitudes, confirming appropriate balancing of LLI/LAM degradation features.
* **Output Plots**: Copied locally to `results/sbi_predictive_check.png` and `results/parameter_drift_curves.png`.

---

## 🗜️ 5. High-Density Token Sequence (RecallMax Compression)
```text
[SESSION:2026-05-29][TARGET:CellC_Expt2][TASK:SOH_dQdV_Fix]
[RESOLVED:MAF_collap_via_SOH_normalization_relative_CP1]
[CALIB_PARAMS_CP3:sei_D=3.69e-20;k_plate=3.93e-11;lam_n=7.00e-11;stress_n=3.46e7;lam_p=1.47e-10]
[VALIDATION:plot_predictive_check_maxCP3][STATUS:Success_SOH_voltage_dqdv_aligned]
[RECORDS:parameter_aging_trajectory.json;sbi_predictive_check.png;parameter_drift_curves.png]
[EFC_vs_PHYSICAL:Option2_physical_cycles_matched_to_15pct_DOD_protocol]
```
