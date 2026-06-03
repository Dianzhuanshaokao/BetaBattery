# SBI Standard Cycle Calibration Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Correct plotting cycle misalignments and prevent calibration crashes under aggressive standard cycling (Expt 5) by tightening prior bounds and defining the correct 1C Charge/Discharge protocol.

**Architecture:** Update `configs/calibration_spec.json` bounds, add the `Expt5` protocol handling to calibration and plot generation, and replace hardcoded cycle multipliers in plotting with the dynamic cycle lengths.

**Tech Stack:** Python, PyBaMM, SBI (Simulation-Based Inference)

---

### Task 1: Tighten prior bounds in calibration spec
**Files:**
- Modify: `configs/calibration_spec.json`

- [ ] **Step 1: Modify `configs/calibration_spec.json`**
  Modify lines 34-36 of `configs/calibration_spec.json` to change bounds of `positive_lam_rate` from `[-9.0, -4.0]` to `[-9.0, -6.5]`:
  ```json
    {
      "name": "positive_lam_rate",
      "kind": "parameter",
      "targets": ["Positive electrode LAM constant proportional term [s-1]"],
      "transform": "log10",
      "bounds": [-9.0, -6.5]
    }
  ```

- [ ] **Step 2: Run verification tests**
  Run `pytest tests/test_sbi.py -v` using the `rtk` command wrapper to verify that the spec change does not break basic calibrator initialization and runs.
  Expected: PASS

- [ ] **Step 3: Commit changes**
  ```bash
  git add configs/calibration_spec.json
  git commit -m "refactor: tighten positive_lam_rate prior bounds to [-9.0, -6.5] to prevent solver crashes"
  ```

---

### Task 2: Define `Expt5` standard aging protocol in sequential calibration
**Files:**
- Modify: `src/calibration/run_sequential_calibration.py:171-174`

- [ ] **Step 1: Modify `src/calibration/run_sequential_calibration.py`**
  Add the standard 1C cycling protocol mapping for folders containing `expt5` in `run_multi_condition_simulation`:
  ```python
          elif "expt3" in name_lower:
              # Expt 3: 85-100% SOC
              protocol_kwargs["pre_ageing_steps"] = [
                  "Charge at 1C for 0.85 hours or until 4.2V"
              ]
              protocol_kwargs["ageing_cycle_steps"] = [
                  "Charge at 1C until 4.2V",
                  "Hold at 4.2V until C/100",
                  "Discharge at 0.3C for 0.5 hours or until 2.5V"
              ]
          elif "expt5" in name_lower:
              # Expt 5: 0-100% SOC Standard Cycle (Control)
              protocol_kwargs["pre_ageing_steps"] = []
              protocol_kwargs["ageing_cycle_steps"] = [
                  "Charge at 1C until 4.2V",
                  "Hold at 4.2V until C/100",
                  "Discharge at 1C until 2.5V"
              ]
  ```

- [ ] **Step 2: Run test suite**
  Run `pytest tests/test_simulator.py -v` to ensure the core simulator logic is still fully functional.
  Expected: PASS

- [ ] **Step 3: Commit changes**
  ```bash
  git add src/calibration/run_sequential_calibration.py
  git commit -m "feat: add Expt5 standard cycling protocol to run_sequential_calibration.py"
  ```

---

### Task 3: Support `Expt5` and fix hardcoded cycles in validation plotting
**Files:**
- Modify: `src/calibration/plot_predictive_check.py`

- [ ] **Step 1: Modify protocol mapping in `plot_predictive_check.py`**
  Add `expt5` protocol mapping to the setup protocol section (around lines 96-98):
  ```python
      elif "expt3" in name_lower:
          protocol_kwargs["pre_ageing_steps"] = [
              "Charge at 1C for 0.85 hours or until 4.2V"
          ]
          protocol_kwargs["ageing_cycle_steps"] = [
              "Charge at 1C until 4.2V",
              "Hold at 4.2V until C/100",
              "Discharge at 0.3C for 0.5 hours or until 2.5V"
          ]
      elif "expt5" in name_lower:
          protocol_kwargs["pre_ageing_steps"] = []
          protocol_kwargs["ageing_cycle_steps"] = [
              "Charge at 1C until 4.2V",
              "Hold at 4.2V until C/100",
              "Discharge at 1C until 2.5V"
          ]
  ```

- [ ] **Step 2: Fix hardcoded multipliers in `plot_predictive_check.py`**
  - Line 175: Replace `summary_row["cycle"] = cp * 517` with `summary_row["cycle"] = cp * dyn_cycles`
  - Line 233: Replace `final_cycle = args.max_checkpoints * 517` with `final_cycle = args.max_checkpoints * dyn_cycles`

- [ ] **Step 3: Commit changes**
  ```bash
  git add src/calibration/plot_predictive_check.py
  git commit -m "fix: resolve hardcoded cycle multipliers and map Expt 5 protocol in plot_predictive_check.py"
  ```
