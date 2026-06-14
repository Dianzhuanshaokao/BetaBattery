# Conversation Memory Summary (2026-06-08)

This document summarizes the dialogue context, key technical discoveries, modifications, and experimental status from the development session on June 8, 2026.

---

## 🎯 1. Key Objectives & Scope
The focus of this session was implementing the actual Pulse-Under-Load (PUL / 带载脉冲 / Hybrid CC-Pulse) diagnostic steps in the simulator to align with the experimental protocol used in the paper, updating the DCIR formula for dynamic load profiles, and running/verifying the new simulation test on the remote cluster.

---

## 🔍 2. Analysis & Technical Discoveries

### A. The Experimental Pulse-Under-Load (PUL) Protocol
* **Observation**: In the experimental LG M50T dataset, checkpoints alternate between GITT and PUL diagnostics. A 1C PUL discharge consists of a repeating 240s cycle:
  * Baseline discharge at 1C (5.0 A) for 30s.
  * Pulse 1 (+0.1C / 5.5 A) for 10s.
  * Baseline discharge at 1C (5.0 A) for 30s.
  * Pulse 2 (-0.1C / 4.5 A) for 10s.
  * Baseline discharge at 1C (5.0 A) for 30s.
  * Pulse 3 (+0.25C / 6.25 A) for 10s.
  * Baseline discharge at 1C (5.0 A) for 30s.
  * Pulse 4 (-0.25C / 3.75 A) for 10s.
  * Baseline discharge at 1C (5.0 A) for 30s.
  * Pulse 5 (+0.5C / 7.5 A) for 10s.
  * Baseline discharge at 1C (5.0 A) for 30s.
  * Pulse 6 (-0.5C / 2.5 A) for 10s.
* **Simulation Optimization**: Running this repeating sequence until 2.5 V cutoff involves hundreds of steps, leading to massive solver overhead and early-termination errors if a step cuts off prematurely. To solve this efficiently and robustly:
  * The cell is discharged to 50% SOC under nominal 1C load.
  * A single sequence of 3 PUL dynamic pulse pairs (0.1C, 0.25C, 0.5C) is applied at 50% SOC.
  * This captures the identical voltage dynamics while maintaining a fast, deterministic, and convergent solver execution.

### B. Current-Difference Based DCIR Calculation
* **Root Cause**: The previous DCIR formula used absolute pulse current in the denominator:
  $$\text{DCIR} = \frac{|V_{\text{before}} - V_{\text{after}}|}{I_{\text{pulse}}}$$
  While correct for standard rest-based RPTs (where baseline current is 0 A, making $\Delta I = I_{\text{pulse}}$), it scales down the resistance incorrectly under continuous loading where the baseline load is non-zero (e.g. dividing by 5.5 A instead of the actual pulse offset $\Delta I = 0.5\text{ A}$).
* **Fix**: Generalize the calculation to use the current difference ($\Delta I$) between the rest/baseline step and the pulse step:
  $$\text{DCIR} = \frac{|V_{\text{before}} - V_{\text{after}}|}{|I_{\text{before}} - I_{\text{after}}|}$$
  This is physically correct and applies universally to both standard rest-pulse (HPPC) and active-load pulse (PUL) diagnostic sequences.

---

## 🛠️ 3. Implementations & Run History

### A. Simulator & Test Script Modifications
* **Code Modification 1 (`src/degradation/simulator.py`)**:
  * Added `_pul_rpt_steps()` defining the low-rate capacity validation combined with the 50% SOC PUL sequence.
  * Added `_pul_extractors()` to extract low-rate SOH features along with specific pulse-pair resistances (`dcir_0.1C_ohm`, `dcir_0.25C_ohm`, `dcir_0.5C_ohm`).
  * Updated `ProtocolConfig` to include the `use_pul_rpt` flag for backward-compatible configuration.
  * Modified `compute_dcir_from_steps` to implement the current-difference based resistance calculation.
* **Code Modification 2 (`tests/test_simulator.py`)**:
  * Added `test_pul_rpt_config` to verify dataclass default overrides under `use_pul_rpt=True`.
  * Added `test_pul_rpt_run` to execute a mock PUL sequence and assert successful feature extraction. Added print statements for physical degradation loss metrics.

### B. Remote Cluster Execution
* Successfully executed the new unit tests on the remote server:
  * **Command**: `PYTHONPATH=src /home/zxsun/miniconda3/envs/pp/bin/python -m pytest tests/test_simulator.py -k test_pul_rpt_run -s`
  * **Result**: `1 passed` (along with all other 9 simulator tests passing).
  * **Outputted Degradation Loss Metrics (CP1)**:
    * `lli_pct` (Loss of lithium inventory): $1.302388 \times 10^{-7}\%$
    * `lam_ne_pct` (Loss of negative active material): $9.170463 \times 10^{-9}\%$
    * `lam_pe_pct` (Loss of positive active material): $1.312000 \times 10^{-7}\%$
    * `loss_of_capacity_to_negative_sei_ah`: $-6.938894 \times 10^{-18}\text{ Ah}$
    * `loss_of_capacity_to_negative_sei_on_cracks_ah`: $-6.938894 \times 10^{-18}\text{ Ah}$
    * `loss_of_capacity_to_negative_lithium_plating_ah`: $-7.290731 \times 10^{-15}\text{ Ah}$

---

## 🗜️ 4. High-Density Token Sequence (RecallMax Compression)
```text
[SESSION:2026-06-08][PROJECT:BetaBattery][TASK:PUL_RPT_Integration]
[DISCOVERY:PUL_repeating_4min_pulse_under_load_pattern_superimposed_on_1C_baseline]
[SIMULATION_FIX:PUL_diagnostic_at_50SOC_3pairs_prevents_early_cutoff_runtime_errors]
[PHYSICS_FIX:DCIR_formula_based_on_di_for_correct_load_pulse_scaling]
[CHANGE:use_pul_rpt_parameter_in_ProtocolConfig_for_switching]
[TESTS:added_test_pul_rpt_config_and_run_to_test_simulator.py]
[VERIFY:remote_test_pul_rpt_run_passed_outputted_lli_1.3e-7_lam_ne_9.2e-9_lam_pe_1.3e-7]
[COMMIT:uncommitted]
```

---

## 2026-06-08 Follow-Up: Confirmed RPT Simplification Semantics

### Confirmed User Requirements
The accepted simplified RPT protocol should contain:

1. One complete 0.1C charge/discharge diagnostic:
   * `Charge at 0.1C until 4.2 V`
   * optional CV hold consistent with existing simulator convention
   * `Discharge at 0.1C until 2.5 V`
2. One additional 0.1C charge:
   * `Charge at 0.1C until 4.2 V`
   * optional CV hold consistent with existing simulator convention
3. Fifteen repeated PUL tests.

Each single PUL test uses the following 12-step discharge-only template:

```text
Discharge at 1C for 30 seconds
Discharge at 1.1C for 10 seconds
Discharge at 1C for 30 seconds
Discharge at 0.9C for 10 seconds
Discharge at 1C for 30 seconds
Discharge at 1.25C for 10 seconds
Discharge at 1C for 30 seconds
Discharge at 0.75C for 10 seconds
Discharge at 1C for 30 seconds
Discharge at 1.5C for 10 seconds
Discharge at 1C for 30 seconds
Discharge at 0.5C for 10 seconds
```

### Confirmed PUL Sampling and DCIR Semantics
* PUL simulation record time resolution should be `10 seconds`.
* For each variable-rate PUL step, compute an average internal resistance against its immediately preceding 1C baseline step:
  * `R_i = mean(abs(V_baseline - V_pulse)) / max(mean(abs(I_baseline - I_pulse)), eps)`
* `dcir_ohm` must not be the first pulse resistance only.
* `dcir_ohm` should aggregate all valid PUL pulse resistances, so the existing resistance MAE term retains information from the full 15-test PUL sequence.
* The expected aggregate is the mean of all valid PUL pulse resistances across 15 tests x 6 variable-rate pulses.

### Failure Handling Requirement
PUL feature extraction must fail hard if any individual PUL pulse is invalid:

* If a baseline step or pulse step is missing, empty, has invalid voltage/current samples, or has an average current difference too small for a meaningful resistance calculation, output the concrete reason and terminate that simulation/checkpoint.
* Do not silently skip invalid PUL pulses.
* Do not record partial PUL features and continue.
* This is required so calibration does not train on partially corrupted resistance features.

### Implementation Caution
As of the last check, Slurm job `31663` was still running on node `c1`. Because the running job can continue launching worker subprocesses that import files from the current workspace, modifying `src/degradation/simulator.py` during that job could mix old and new RPT semantics inside one calibration run.

Recommended next step: wait for job `31663` to finish, or intentionally cancel/discard it before implementing the RPT protocol change.

### High-Density RecallMax Compression
```text
[SESSION:2026-06-08][RPT_SEMANTICS_CONFIRMED]
[RPT:complete_0.1C_charge_discharge_plus_extra_0.1C_charge_plus_15x_PUL]
[PUL_TEMPLATE:12_steps_discharge_only_1C_baseline_30s_then_1.1/0.9/1.25/0.75/1.5/0.5C_10s]
[SAMPLING:PUL_period_10s]
[DCIR:per_pulse_average_against_previous_1C_baseline;dcir_ohm_mean_all_15x6_pulses]
[FAILURE:any_invalid_PUL_pulse_outputs_reason_and_terminates_no_partial_features]
[CAUTION:do_not_edit_simulator_py_while_slurm_31663_running_unless_discarding_job]
```

---

## 2026-06-08 Implementation Update: RPT, BOL, and SBI Loss

### Slurm State
* Slurm job `31663` was cancelled before editing simulator/calibration code.
* `sacct` showed the job as `CANCELLED+`; it had completed CP0, CP1, CP2 and was in CP3 when cancelled.

### Implemented Semantics
* `ProtocolConfig(use_pul_rpt=True)` now uses `period = "10 seconds"` unless the caller explicitly overrides the period.
* The PUL RPT protocol now contains:
  * complete 0.1C charge/discharge diagnostic,
  * one extra 0.1C charge,
  * fifteen repetitions of the confirmed 12-step PUL discharge-only template.
* The generated PUL RPT contains 187 steps and 90 pulse records.
* Each PUL resistance is computed as the average voltage difference between the immediate 1C baseline step and variable-rate pulse step divided by the average current difference.
* `dcir_ohm` is the mean over all valid PUL pulse resistances, not the first pulse.
* Invalid PUL pulse data is a hard failure with a concrete error reason.

### BOL and Loss Semantics
* Experimental SOH is treated as CP0/BOL-relative and is no longer renormalized to CP1 in SBI feature extraction.
* The primary SBI refinement loss now uses only directly observable RPT features: SOH and DCIR/PUL resistance.
* PyBaMM internal `LLI`, `LAM_NE`, and `LAM_PE` remain in summary outputs and plots as model diagnostic states, but are not used as hard supervision in the primary SBI loss.

### Verification
* Targeted tests added for:
  * PUL RPT step count, period, and pulse indices.
  * average PUL DCIR computation.
  * invalid PUL pulse hard failure.
  * BOL-relative experimental SOH extraction.
  * SBI weighted loss ignoring model-internal LLI/LAM.
* `pytest tests/test_simulator.py tests/test_sbi.py tests/test_sequential_resume.py -q` passed: `25 passed`.

### High-Density RecallMax Compression
```text
[IMPLEMENTED:RPT_187steps_15xPUL_period10s_90pulse_records]
[IMPLEMENTED:dcir_ohm_mean_all_valid_PUL_average_resistances]
[IMPLEMENTED:any_invalid_PUL_pulse_hard_failure_with_reason]
[IMPLEMENTED:experimental_soh_raw_BOL_CP0_relative_no_CP1_renorm]
[IMPLEMENTED:SBI_primary_loss_uses_SOH_and_DCIR_only;LLI_LAM_diagnostic_not_hard_supervision]
[VERIFY:pytest_simulator_sbi_sequential_25_passed]
```

---

## 2026-06-10 Update: Throughput-Aligned Checkpoints

### Decision
* Sequential SBI checkpoint alignment should use experimental cumulative throughput capacity as the aging-progress coordinate, not nominal cycle number.
* Cycle number remains a schedule/debug field, but each checkpoint simulation should target the experimental accumulated throughput for that checkpoint before extracting RPT features.
* SBI loss should still supervise observable RPT features such as SOH and DCIR/PUL resistance; throughput is an alignment coordinate rather than a fitted feature.

### Implementation Semantics
* `ProtocolConfig` now supports `checkpoint_throughput_targets_ah` and `estimated_throughput_per_ageing_cycle_ah`.
* The calibration and predictive-check scripts build checkpoint throughput targets from `summary.csv`.
* Total-throughput columns such as `throughput_ah`, `cumulative_throughput_ah`, and `Cumulative Throughput [A h]` are used directly.
* LG-style charge-throughput columns such as `Charge Throughput [A h]` and `Cumulative Charge Throughput [A h]` are used directly as the experimental cumulative throughput coordinate.
* If no throughput column is present, the pipeline falls back to protocol-estimated total throughput from cycle count and nominal cell capacity.
* The current `25T_1C_Expt5_StandardCycle_cell_D/summary.csv` cleaned summary now carries a `throughput_ah` column copied from raw Performance Summary charge throughput.

### High-Density RecallMax Compression
```text
[CHANGE:checkpoint_alignment_uses_experimental_cumulative_throughput_not_cycle_number]
[SEMANTIC:throughput_is_alignment_coordinate_not_loss_feature]
[IMPLEMENTED:ProtocolConfig_checkpoint_throughput_targets_ah_and_estimated_throughput_per_ageing_cycle_ah]
[IMPLEMENTED:summary_total_throughput_columns_direct;LG_charge_throughput_columns_direct_as_experimental_throughput_coordinate]
[DATA:cleaned_25T_1C_Expt5_cell_D_summary_has_throughput_ah_from_raw_charge_throughput]
```
