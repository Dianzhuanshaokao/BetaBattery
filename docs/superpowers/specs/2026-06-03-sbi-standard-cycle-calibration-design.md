# Design: SBI Calibration Improvements for Standard Cycle Aging (Expt 5)

## Goal
Resolve plotting misalignments and simulator crashes when calibrating standard cycle aging (`Expt 5`) cells, by introducing protocol mapping, dynamic cycle calculations, and tightening physical prior bounds.

## Approaches & Decisions

### 1. Tighten Prior Bounds (Anode/Cathode LAM limits)
- **File**: `configs/calibration_spec.json`
- **Change**: Under standard full-range SOC cycling (`0-100%`), high active material loss rates lead to rapid cell capacity collapse and solver crashes. We will tighten the upper prior bounds of `positive_lam_rate` to filter out these physically infeasible parameters.
  - `positive_lam_rate`: bounds from `[-9.0, -4.0]` to `[-9.0, -6.5]`.

### 2. Map `Expt5` Protocol Steps
- **Files**: `src/calibration/run_sequential_calibration.py`, `src/calibration/plot_predictive_check.py`
- **Change**: Define standard `1C` aging cycle steps for `Expt5` instead of falling back to the multi-step fast charge protocol:
  - `pre_ageing_steps`: `[]`
  - `ageing_cycle_steps`:
    - `"Charge at 1C until 4.2V"`
    - `"Hold at 4.2V until C/100"`
    - `"Discharge at 1C until 2.5V"`

### 3. Dynamic Cycles in Plotting
- **File**: `src/calibration/plot_predictive_check.py`
- **Change**: Replace hardcoded `517` multiplier with `dyn_cycles` dynamically extracted from experimental summary data to correctly align the calibrated curves on the x-axis of the validation plot dashboard.
