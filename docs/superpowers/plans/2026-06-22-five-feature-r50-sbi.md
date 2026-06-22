# Five-Feature R50 SBI Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Repair CP0/BOL extraction and train SBI only on SOH, R_50, LLI, LAM_NE, and LAM_PE.

**Architecture:** Active two-rate RPT extraction reads its 0.1C reference and 0.3C measurement steps directly, then writes `r50_ohm`. A shared five-feature contract controls SBI extraction, clipping, loss, optimizer offsets, and shard labels. Raw experimental `dcir_ohm` maps to `r50_ohm` only while loading CSV data.

**Tech Stack:** Python 3.11, NumPy, pandas, PyBaMM, pytest, Slurm.

---

### Task 1: Lock the CP0 and SBI feature contract with RED tests

**Files:**
- Modify: `tests/test_simulator.py`
- Modify: `tests/test_sbi.py`

- [ ] **Step 1: Add the active BOL extractor test**

```python
def test_active_bol_extractors_use_two_rate_fields_without_legacy_pulse_keys():
    protocol = ProtocolConfig(include_bol_rpt=True)
    assert protocol.bol_extractors == protocol.rpt_extractors
    assert protocol.bol_extractors["dcir_reference_discharge_step_index"] == 4
    assert protocol.bol_extractors["dcir_measure_step_index"] == 9
    assert "dcir_pulse_step_index" not in protocol.bol_extractors
    assert "hppc_pulse_step_index" not in protocol.bol_extractors
```

- [ ] **Step 2: Change SBI test data to the new five fields**

```python
summary = pd.DataFrame([{
    "checkpoint": 1, "soh_pct": 95.0, "r50_ohm": 0.03,
    "lli_pct": 2.0, "lam_ne_pct": 3.0, "lam_pe_pct": 1.0,
}])
features = extract_simulation_features(summary, pd.DataFrame(), [1], False)
assert features.tolist() == [95.0, 0.03, 2.0, 3.0, 1.0]
```

For a missing second checkpoint assert shape `(10,)` and suffix
`[0.0, 1.0, 100.0, 100.0, 100.0]`.

- [ ] **Step 3: Change the loss test to R_50**

```python
x_obs = np.array([100.0, 0.02, 10.0, 20.0, 30.0])
x_sim = np.array([90.0, 0.022, 11.0, 22.0, 33.0])
assert compute_weighted_loss(x_sim, x_obs, [1], use_mpe=True) == pytest.approx(0.1)
```

- [ ] **Step 4: Verify RED**

```bash
rtk proxy conda run -n pp env PYTHONPATH=src python -m pytest -q tests/test_sbi.py::test_extract_simulation_features_filters_missing_checkpoint_for_training tests/test_sbi.py::test_weighted_loss_uses_low_rate_curve_feature_contract
```

Expected: FAIL because current vectors have 8 fields and active loss uses dQ/dV peak voltage.

### Task 2: Remove legacy field access from the active R_50 path

**Files:**
- Modify: `src/degradation/simulator.py`
- Modify: `src/calibration/run_single_comparison.py`
- Modify: `src/calibration/plot_predictive_check.py`
- Test: `tests/test_simulator.py`
- Test: `tests/test_single_comparison.py`

- [ ] **Step 1: Branch before legacy-key lookup**

```python
dcir_reference_step_index = extractors.get("dcir_reference_discharge_step_index")
if dcir_reference_step_index is not None:
    reference_step = steps[rpt_offset + int(dcir_reference_step_index)]
    measurement_step = steps[rpt_offset + int(extractors["dcir_measure_step_index"])]
    r50_ohm = compute_two_rate_dcir_at_soc(reference_step, measurement_step)
else:
    rest_step = steps[rpt_offset + int(extractors["dcir_rest_step_index"])]
    pulse_step = steps[rpt_offset + int(extractors["dcir_pulse_step_index"])]
    r50_ohm = compute_dcir_from_steps(rest_step, pulse_step)
```

Active summary rows use `"r50_ohm": r50_ohm`; active plots use the same name. Before plotting an experimental summary, rename `dcir_ohm` to `r50_ohm` in memory.

- [ ] **Step 2: Verify GREEN**

```bash
rtk proxy conda run -n pp env PYTHONPATH=src python -m pytest -q tests/test_simulator.py::test_active_bol_extractors_use_two_rate_fields_without_legacy_pulse_keys tests/test_single_comparison.py
```

Expected: PASS with no active access to retired keys.

- [ ] **Step 3: Commit the extraction change**

```bash
git add src/degradation/simulator.py src/calibration/run_single_comparison.py src/calibration/plot_predictive_check.py tests/test_simulator.py tests/test_single_comparison.py
git commit -m "fix: extract CP0 R50 without legacy pulse fields"
```

### Task 3: Implement the shared five-feature SBI contract

**Files:**
- Modify: `src/calibration/sbi_engine.py`
- Modify: `src/calibration/run_sequential_calibration.py`
- Modify: `src/calibration/run_surrogate_calibration.py`
- Test: `tests/test_sbi.py`

- [ ] **Step 1: Define the shared constants**

```python
SBI_FEATURE_NAMES = ("soh_pct", "r50_ohm", "lli_pct", "lam_ne_pct", "lam_pe_pct")
SBI_FEATURES_PER_CHECKPOINT = len(SBI_FEATURE_NAMES)
SBI_FEATURE_CLIP_BOUNDS = ((40.0, 105.0), (0.0, 0.2), (0.0, 30.0), (0.0, 30.0), (0.0, 30.0))
```

- [ ] **Step 2: Emit only five simulation/experimental fields**

```python
features.extend([float(sum_row.get("soh_pct", 100.0)), float(sum_row.get("r50_ohm", 0.015)), float(sum_row.get("lli_pct", 0.0)), float(sum_row.get("lam_ne_pct", 0.0)), float(sum_row.get("lam_pe_pct", 0.0))])
```

Use this loader adapter before experimental extraction:

```python
if "r50_ohm" not in summary_df and "dcir_ohm" in summary_df:
    summary_df = summary_df.rename(columns={"dcir_ohm": "r50_ohm"})
```

Remove dQ/dV calculations from both SBI feature functions.

- [ ] **Step 3: Replace clipping, loss, and offsets**

Use `SBI_FEATURES_PER_CHECKPOINT` in all offsets. Set:

```python
feature_weights = {"soh": 0.5, "r50": 0.125, "lli": 0.125, "lam_ne": 0.125, "lam_pe": 0.125}
weighted_features = [("soh", 0), ("r50", 1), ("lli", 2), ("lam_ne", 3), ("lam_pe", 4)]
```

In surrogate optimization use `[(0, 0.5), (1, 0.125), (2, 0.125), (3, 0.125), (4, 0.125)]` and the shared feature count.

- [ ] **Step 4: Verify GREEN and commit**

```bash
rtk proxy conda run -n pp env PYTHONPATH=src python -m pytest -q tests/test_sbi.py
git add src/calibration/sbi_engine.py src/calibration/run_sequential_calibration.py src/calibration/run_surrogate_calibration.py tests/test_sbi.py
git commit -m "feat: train SBI on five R50 degradation features"
```

### Task 4: Update index, documentation, migrate data, and resample

**Files:**
- Modify: `src/calibration/surrogate_result_index.py`
- Modify: `tests/test_surrogate_result_index.py`
- Modify: `README.md`
- Move: `results/surrogate_calibration/sample_shards/shard_000.npz`

- [ ] **Step 1: Label five-feature shard columns**

For widths divisible by five, emit `cp000_soh_pct`, `cp000_r50_ohm`, `cp000_lli_pct`, `cp000_lam_ne_pct`, `cp000_lam_pe_pct` and repeat by checkpoint. Add a `(2, 10)` shard test.

- [ ] **Step 2: Update README and archive the incompatible shard**

Document `1/2 MPE_SOH + 1/8 MPE_R50 + 1/8 MPE_LLI + 1/8 MPE_LAM_NE + 1/8 MPE_LAM_PE`. Then run:

```bash
archive=results/surrogate_calibration/archive_five_feature_contract_$(date +%Y%m%d_%H%M%S)
mkdir -p "$archive/sample_shards"
mv results/surrogate_calibration/sample_shards/shard_000.npz "$archive/sample_shards/"
python src/calibration/surrogate_result_index.py --result-dir results/surrogate_calibration
```

- [ ] **Step 3: Run final tests and submit replacement sampling**

```bash
rtk proxy conda run -n pp env PYTHONPATH=src python -m pytest -q tests/test_simulator.py tests/test_single_comparison.py tests/test_sbi.py tests/test_surrogate_calibration.py tests/test_surrogate_result_index.py
sbatch --parsable --export=ALL,SIMULATIONS=200,JOBS=8,FOLDERS=25T_1C_Expt5_StandardCycle_cell_D,MAX_CHECKPOINTS=all,SOLVER=idaklu,SHARD_INDEX=0,SHARD_COUNT=1,PROPOSAL_FROM_EXISTING=0 slurm/sampling_cpu.sbatch
```

Expected: all tests pass; new `shard_000.npz` contains `5 * 16 = 80` features and no CP0 legacy-key failures.
