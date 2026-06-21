# Two-Rate RPT Resistance Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the active no-PUL single-rate RPT with paired 0.1C and 0.3C diagnostic cycles and report 50% SOC differential resistance.

**Architecture:** The simulator defaults and both RPT JSON files contain the same ten-step schedule. A dedicated helper interpolates each discharge curve to 50% SOC and calculates resistance from the voltage and actual-current differences. `extract_cycle_artifacts` uses that helper only when the active extractor supplies a 0.1C reference index, preserving explicit legacy PUL behavior.

**Tech Stack:** Python 3.11, NumPy, PyBaMM, pytest, JSON.

---

## File Structure

- Modify: `src/degradation/simulator.py` — two-rate defaults, 50% SOC helper, and active extraction branch.
- Modify: `configs/rpt_short.json`, `configs/rpt_long.json` — ten-step active schedule and extractor indices.
- Modify: `configs/degradation_config.json`, `configs/rl_config.json`, `README.md` — schedule metadata and public behavior.
- Modify: `tests/test_simulator.py`, `tests/test_single_comparison.py` — helper and protocol regression coverage.

### Task 1: Define 50% SOC differential-resistance behavior

**Files:**
- Modify: `tests/test_simulator.py`

- [ ] **Step 1: Extend the test fake and import the planned helper**

```python
import degradation.simulator as simulator


class FakeStep:
    def __init__(self, voltage, current, discharge_capacity=None):
        self.values = {
            "Terminal voltage [V]": np.asarray(voltage, dtype=float),
            "Current [A]": np.asarray(current, dtype=float),
            "Discharge capacity [A.h]": np.asarray(
                discharge_capacity if discharge_capacity is not None else np.arange(len(voltage)),
                dtype=float,
            ),
        }
```

- [ ] **Step 2: Add a failing interpolation test**

```python
def test_two_rate_dcir_interpolates_50_percent_soc_voltage_and_current_difference():
    reference = FakeStep([4.0, 3.8, 3.6], [-0.5, -0.5, -0.5], [0.0, 2.5, 5.0])
    measurement = FakeStep([3.9, 3.65, 3.4], [-1.5, -1.5, -1.5], [0.0, 2.5, 5.0])

    assert simulator.compute_two_rate_dcir_at_soc(reference, measurement) == pytest.approx(0.15)
```

- [ ] **Step 3: Add a failing current-difference validation test**

```python
def test_two_rate_dcir_rejects_near_zero_current_difference():
    reference = FakeStep([4.0, 3.8, 3.6], [-0.5, -0.5, -0.5], [0.0, 2.5, 5.0])
    measurement = FakeStep([3.9, 3.65, 3.4], [-0.5, -0.5, -0.5], [0.0, 2.5, 5.0])

    with pytest.raises(RuntimeError, match="current difference"):
        simulator.compute_two_rate_dcir_at_soc(reference, measurement)
```

- [ ] **Step 4: Verify RED**

Run:

```bash
rtk proxy conda run -n pp env PYTHONPATH=src python -m pytest -q \
  tests/test_simulator.py::test_two_rate_dcir_interpolates_50_percent_soc_voltage_and_current_difference \
  tests/test_simulator.py::test_two_rate_dcir_rejects_near_zero_current_difference
```

Expected: both tests report `FAILED` with an `AttributeError` because the helper
does not yet exist on the imported simulator module.

### Task 2: Implement and validate the resistance helper

**Files:**
- Modify: `src/degradation/simulator.py`
- Test: `tests/test_simulator.py`

- [ ] **Step 1: Add `compute_two_rate_dcir_at_soc` below `compute_dcir_from_steps`**

```python
def compute_two_rate_dcir_at_soc(
    reference_step: pybamm.Solution,
    measurement_step: pybamm.Solution,
    target_soc: float = 0.5,
    eps: float = 1e-9,
) -> float:
    def voltage_at_soc(step: pybamm.Solution, label: str) -> tuple[float, float]:
        if isinstance(step, pybamm.EmptySolution) or type(step).__name__ == "EmptySolution":
            raise RuntimeError(f"Two-rate DCIR {label} step is empty.")
        voltage = np.asarray(step["Terminal voltage [V]"].entries, dtype=float)
        current = np.asarray(step["Current [A]"].entries, dtype=float)
        discharge_capacity = np.asarray(step["Discharge capacity [A.h]"].entries, dtype=float)
        if voltage.size < 2 or current.size != voltage.size or discharge_capacity.size != voltage.size:
            raise RuntimeError(f"Two-rate DCIR {label} step has incompatible samples.")
        if not all(np.all(np.isfinite(values)) for values in (voltage, current, discharge_capacity)):
            raise RuntimeError(f"Two-rate DCIR {label} step contains non-finite samples.")
        delivered_capacity = discharge_capacity - discharge_capacity[0]
        total_capacity = float(delivered_capacity[-1])
        if total_capacity <= eps:
            raise RuntimeError(f"Two-rate DCIR {label} step has no delivered capacity.")
        soc = 1.0 - delivered_capacity / total_capacity
        order = np.argsort(soc)
        unique_soc, unique_indices = np.unique(soc[order], return_index=True)
        if unique_soc.size < 2 or target_soc < unique_soc[0] or target_soc > unique_soc[-1]:
            raise RuntimeError(f"Two-rate DCIR {label} step does not span target SOC {target_soc:.3f}.")
        return float(np.interp(target_soc, unique_soc, voltage[order][unique_indices])), float(np.mean(current))

    reference_voltage, reference_current = voltage_at_soc(reference_step, "reference")
    measurement_voltage, measurement_current = voltage_at_soc(measurement_step, "measurement")
    current_difference = abs(measurement_current - reference_current)
    if current_difference <= eps:
        raise RuntimeError("Two-rate DCIR current difference is too small.")
    return abs(measurement_voltage - reference_voltage) / current_difference
```

- [ ] **Step 2: Verify GREEN**

Run the Task 1 command. Expected: `2 passed`.

- [ ] **Step 3: Commit the helper**

```bash
git add src/degradation/simulator.py tests/test_simulator.py
git commit -m "feat: compute two-rate RPT resistance at 50 SOC"
```

### Task 3: Convert active RPT protocol and extraction

**Files:**
- Modify: `src/degradation/simulator.py`
- Modify: `configs/rpt_short.json`
- Modify: `configs/rpt_long.json`
- Modify: `tests/test_simulator.py`
- Modify: `tests/test_single_comparison.py`

- [ ] **Step 1: Replace protocol assertions with this ten-step schedule and new indices**

```python
expected_steps = [
    "Rest for 30 minutes", "Charge at 0.1C until 4.2 V", "Hold at 4.2 V until C/100",
    "Rest for 30 minutes", "Discharge at 0.1C until 2.5 V", "Rest for 30 minutes",
    "Charge at 0.3C until 4.2 V", "Hold at 4.2 V until C/100",
    "Rest for 30 minutes", "Discharge at 0.3C until 2.5 V",
]
assert protocol.rpt_steps == expected_steps
assert protocol.rpt_extractors["capacity_step_index"] == 4
assert protocol.rpt_extractors["low_rate_discharge_step_index"] == 4
assert protocol.rpt_extractors["low_rate_charge_step_index"] == 1
assert protocol.rpt_extractors["dcir_reference_discharge_step_index"] == 4
assert protocol.rpt_extractors["dcir_measure_step_index"] == 9
assert protocol.rpt_extractors["power_step_index"] == 9
assert protocol.rpt_extractors["dcir_strategy"] == "two_rate_50pct_soc"
```

- [ ] **Step 2: Verify RED**

Run:

```bash
rtk proxy conda run -n pp env PYTHONPATH=src python -m pytest -q \
  tests/test_simulator.py::test_rpt_config_files_load_short_and_long_protocols \
  tests/test_single_comparison.py::test_build_protocol_for_comparison_uses_low_rate_full_cycle_rpt_without_pul \
  tests/test_single_comparison.py::test_rpt_config_uses_low_rate_full_cycle_without_pul
```

Expected: fail because the current active RPT has one 0.1C cycle.

- [ ] **Step 3: Set defaults and both JSON configs to active two-rate values**

```python
{
    "capacity_step_index": 4,
    "dcir_reference_discharge_step_index": 4,
    "dcir_measure_step_index": 9,
    "power_step_index": 9,
    "low_rate_discharge_step_index": 4,
    "low_rate_charge_step_index": 1,
    "dcir_strategy": "two_rate_50pct_soc",
}
```

- [ ] **Step 4: Branch only active extraction onto the new helper**

```python
dcir_reference_step_index = extractors.get("dcir_reference_discharge_step_index")
if dcir_reference_step_index is None:
    dcir_ohm = compute_dcir_from_steps(dcir_rest_step, dcir_measure_step)
else:
    dcir_reference_step = steps[rpt_offset + int(dcir_reference_step_index)]
    dcir_ohm = compute_two_rate_dcir_at_soc(dcir_reference_step, dcir_measure_step)
```

Keep the existing rest-step lookup and legacy `pulse_pairs` path unchanged.

- [ ] **Step 5: Verify GREEN and commit**

Run the Task 3, Step 2 command. Expected: `3 passed`.

```bash
git add src/degradation/simulator.py configs/rpt_short.json configs/rpt_long.json \
  tests/test_simulator.py tests/test_single_comparison.py
git commit -m "feat: use two-rate low-rate RPT diagnostics"
```

### Task 4: Align metadata and README

**Files:**
- Modify: `configs/degradation_config.json`
- Modify: `configs/rl_config.json`
- Modify: `README.md`

- [ ] **Step 1: Replace each active schedule definition with**

```text
Two complete low-rate diagnostic cycles: 0.1C charge/discharge for capacity and dQ/dV, followed by 0.3C charge/discharge for 50% SOC differential resistance. PUL pulse trains are excluded from calibration.
```

- [ ] **Step 2: Replace README one-cycle text**

State that the 0.1C cycle supplies capacity and dQ/dV, the 0.3C cycle supplies the paired discharge curve, and `dcir_ohm` is the 50% SOC voltage difference divided by the actual mean-current difference. Retain that DCIR is diagnostic-only and excluded from active loss.

- [ ] **Step 3: Validate JSON and whitespace**

```bash
rtk proxy conda run -n pp python -m json.tool configs/rpt_short.json >/dev/null
rtk proxy conda run -n pp python -m json.tool configs/rpt_long.json >/dev/null
rtk proxy conda run -n pp python -m json.tool configs/degradation_config.json >/dev/null
rtk proxy conda run -n pp python -m json.tool configs/rl_config.json >/dev/null
rtk git diff --check
```

Expected: all commands exit 0.

- [ ] **Step 4: Commit documentation**

```bash
git add README.md configs/degradation_config.json configs/rl_config.json
git commit -m "docs: describe two-rate RPT diagnostics"
```

### Task 5: Run affected regression tests

**Files:**
- Test: `tests/test_simulator.py`
- Test: `tests/test_single_comparison.py`
- Test: `tests/test_sbi.py`
- Test: `tests/test_surrogate_calibration.py`
- Test: `tests/test_surrogate_result_index.py`

- [ ] **Step 1: Run the suite**

```bash
rtk proxy conda run -n pp env PYTHONPATH=src python -m pytest -q \
  tests/test_simulator.py tests/test_single_comparison.py tests/test_sbi.py \
  tests/test_surrogate_calibration.py tests/test_surrogate_result_index.py
```

Expected: all tests pass; existing PyBaMM deprecation warnings may remain.

- [ ] **Step 2: Confirm old active wording and strategy are gone**

```bash
rtk git diff --check
rtk rg -n "one low-rate diagnostic cycle|low_rate_rest_to_discharge" README.md configs src/degradation/simulator.py
```

Expected: no matches.

- [ ] **Step 3: Review final commits without touching unrelated worktree changes**

```bash
rtk git log --oneline -4
rtk git status --short
```

Expected: the new commits are present and pre-existing unrelated changes remain untouched.
