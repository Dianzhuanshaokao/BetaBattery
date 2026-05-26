# dQ/dV Smoothing and Long-Term Aging Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implement moving window smoothing for the Incremental Capacity (dQ/dV) curve computation and configure a 50-cycle long-term aging protocol with 10-cycle Short RPT checkpoints.

**Architecture:** We use pandas centered rolling mean filtering (`pd.Series.rolling(..., center=True)`) on the calculated dQ/dV array to suppress high-frequency noise from differentiation. We update simulator defaults in `ProtocolConfig` to reflect the 30-second time resolution and 50-cycle scheduling.

**Tech Stack:** PyBaMM, Pandas, NumPy, Scikit-learn, Pytest.

---

### Task 1: Implement dQ/dV Moving Window Smoothing

**Files:**
- Modify: `src/degradation/rpt_features.py`
- Test: `tests/test_simulator.py`

- [ ] **Step 1: Write the failing test for smoothing**

Add `test_dqdv_smoothing` to `tests/test_simulator.py`:
```python
def test_dqdv_smoothing():
    import pandas as pd
    from degradation.rpt_features import compute_dqdv_curve
    # Create mock trace data with added noise
    np.random.seed(42)
    volts = np.linspace(2.5, 4.2, 256)
    caps = np.linspace(0.0, 5.0, 256) + np.random.normal(0, 0.05, 256)
    trace_df = pd.DataFrame({
        "checkpoint": 1,
        "trace_role": "low_rate_discharge",
        "time_s": np.arange(256) * 30.0,
        "current_a": -0.5 * np.ones(256),
        "voltage_v": volts,
        "capacity_ah": caps,
    })
    features_raw = compute_dqdv_curve(trace_df, voltage_points=256, window_size=1)
    features_smooth = compute_dqdv_curve(trace_df, voltage_points=256, window_size=5)
    # Check that smoothing preserves shape but reduces the point-to-point variance (roughness)
    assert len(features_smooth.dq_dv) == len(features_raw.dq_dv)
    assert np.var(np.diff(features_smooth.dq_dv)) < np.var(np.diff(features_raw.dq_dv))
```

- [ ] **Step 2: Run the test to verify failure**

Run on remote cluster via SSH:
`rtk ssh zxsun "cd /home/zxsun/BetaBattery && PYTHONPATH=src /home/zxsun/miniconda3/envs/pp/bin/pytest tests/test_simulator.py -k test_dqdv_smoothing"`
Expected: FAIL due to `compute_dqdv_curve()` not accepting `window_size` parameter.

- [ ] **Step 3: Modify `compute_dqdv_curve` to apply centered rolling mean**

Update `src/degradation/rpt_features.py:65-100` to:
```python
def compute_dqdv_curve(trace_df: pd.DataFrame, voltage_points: int = 256, window_size: int = 5) -> CurveFeatures:
    validate_trace_columns(trace_df)
    trace = normalize_trace(trace_df)
    # Capacity must be monotonic for incremental capacity analysis.
    q = trace["capacity_ah"].to_numpy(dtype=float)
    v = trace["voltage_v"].to_numpy(dtype=float)

    # Remove flat and duplicated voltage segments to stabilize differentiation.
    order = np.argsort(v)
    v_sorted = v[order]
    q_sorted = q[order]
    keep = np.concatenate([[True], np.diff(v_sorted) > 1e-6])
    v_unique = v_sorted[keep]
    q_unique = q_sorted[keep]
    if len(v_unique) < 2:
        raise ValueError("Trace does not contain enough unique voltage points for dQ/dV analysis.")

    effective_points = max(16, min(voltage_points, len(v_unique) * 16))
    voltage_grid = np.linspace(float(v_unique.min()), float(v_unique.max()), effective_points)
    q_interp = np.interp(voltage_grid, v_unique, q_unique)
    dq_dv = np.gradient(q_interp, voltage_grid)
    
    if window_size > 1:
        dq_dv = pd.Series(dq_dv).rolling(window=window_size, center=True, min_periods=1).mean().to_numpy()
        
    ica = dq_dv.copy()

    peak_idx = int(np.nanargmax(np.abs(ica)))
    peak_voltage = float(voltage_grid[peak_idx])
    peak_height = float(ica[peak_idx])
    area_abs = float(np.trapz(np.abs(ica), voltage_grid))
    return CurveFeatures(
        voltage_grid_v=voltage_grid,
        dq_dv=dq_dv,
        ica=ica,
        peak_voltage_v=peak_voltage,
        peak_height=peak_height,
        area_abs=area_abs,
    )
```

- [ ] **Step 4: Run the test to verify it passes**

Run on remote cluster via SSH:
`rtk ssh zxsun "cd /home/zxsun/BetaBattery && PYTHONPATH=src /home/zxsun/miniconda3/envs/pp/bin/pytest tests/test_simulator.py -k test_dqdv_smoothing -v"`
Expected: PASS.

- [ ] **Step 5: Commit changes**

```bash
git add src/degradation/rpt_features.py tests/test_simulator.py
git commit -m "feat: add 5-point moving window smoothing to dQ/dV curve computation"
```

---

### Task 2: Configure 50-Cycle Protocol Defaults

**Files:**
- Modify: `src/degradation/simulator.py`
- Test: `tests/test_simulator.py`

- [ ] **Step 1: Write the failing test for updated protocol configuration**

Add `test_protocol_config_50_cycles` to `tests/test_simulator.py`:
```python
def test_protocol_config_50_cycles():
    protocol = ProtocolConfig()
    assert protocol.period == "30 seconds"
    assert protocol.cycles_per_checkpoint == 10
    assert protocol.n_checkpoints == 5
```

- [ ] **Step 2: Run the test to verify failure**

Run on remote cluster via SSH:
`rtk ssh zxsun "cd /home/zxsun/BetaBattery && PYTHONPATH=src /home/zxsun/miniconda3/envs/pp/bin/pytest tests/test_simulator.py -k test_protocol_config_50_cycles"`
Expected: FAIL due to default settings still being 1 minute period, 5 cycles per checkpoint, and 4 checkpoints.

- [ ] **Step 3: Modify `ProtocolConfig` defaults in `simulator.py`**

Update `src/degradation/simulator.py:101-108` to:
```python
@dataclass
class ProtocolConfig:
    period: str = "30 seconds"
    cycles_per_checkpoint: int = 10
    n_checkpoints: int = 5
    ageing_cycle_steps: List[str] | Dict[str, Any] = field(default_factory=_default_ageing_steps)
    rpt_steps: List[str] = field(default_factory=_default_rpt_steps)
    rpt_extractors: Dict[str, Any] = field(default_factory=_default_extractors)
```

- [ ] **Step 4: Run the test to verify it passes**

Run on remote cluster via SSH:
`rtk ssh zxsun "cd /home/zxsun/BetaBattery && PYTHONPATH=src /home/zxsun/miniconda3/envs/pp/bin/pytest tests/test_simulator.py -k test_protocol_config_50_cycles -v"`
Expected: PASS.

- [ ] **Step 5: Run all unit tests to ensure no regressions**

Run on remote cluster via SSH:
`rtk ssh zxsun "cd /home/zxsun/BetaBattery && PYTHONPATH=src /home/zxsun/miniconda3/envs/pp/bin/pytest -v"`
Expected: All tests pass.

- [ ] **Step 6: Commit changes**

```bash
git add src/degradation/simulator.py tests/test_simulator.py
git commit -m "chore: update ProtocolConfig defaults to 30s period and 50-cycle schedule (10 cycles per checkpoint)"
```

---

### Task 3: Verify Integration with Batch Simulation Runner

**Files:**
- Modify: `src/calibration/run_batch_simulation.py`

- [ ] **Step 1: Update batch simulation script to use 10-cycle checkpoints**

Update the simulator instantiation in `src/calibration/run_batch_simulation.py:33-35`:
```python
        model_config = DegradationModelConfig(parameter_set="OKane2023")
        protocol = ProtocolConfig(cycles_per_checkpoint=10, n_checkpoints=5)
        
        simulator = CoupledDegradationSimulator(model_config, protocol)
```

- [ ] **Step 2: Run a quick local dry run check of the batch simulation**

Test that the runner loads properly with the new configuration:
`rtk ssh zxsun "cd /home/zxsun/BetaBattery && PYTHONPATH=src /home/zxsun/miniconda3/envs/pp/bin/python -c 'import src.calibration.run_batch_simulation as rbs; print(\"Import success\")'"`
Expected: "Import success".

- [ ] **Step 3: Commit changes**

```bash
git add src/calibration/run_batch_simulation.py
git commit -m "chore: update run_batch_simulation to use 10-cycle checkpoints and 5 checkpoints"
```
