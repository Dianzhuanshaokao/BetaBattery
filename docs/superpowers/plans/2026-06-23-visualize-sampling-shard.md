# Sampling Shard Visualization Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Re-run each valid theta in the active sampling shard as an independent Slurm array task and persist its PyBaMM comparison plot and provenance metadata.

**Architecture:** A small Python entry point loads one row from `theta_train` in a named `.npz` shard, validates the index, decodes the existing calibration parameters, and delegates to the established single-comparison simulation and plotting functions. A Slurm array wrapper supplies the row index and output location, then a dependent index-refresh job rebuilds the static visualization gallery.

**Tech Stack:** Python, NumPy, PyBaMM, Matplotlib, Slurm, pytest.

---

### Task 1: Add shard-row visualization entry point

**Files:**
- Create: `src/calibration/visualize_sampling_shard.py`
- Test: `tests/test_visualize_sampling_shard.py`

- [ ] **Step 1: Write the failing tests**

```python
def test_load_shard_theta_returns_requested_row(tmp_path):
    np.savez(tmp_path / "shard_000.npz", theta_train=np.array([[1.0, 2.0], [3.0, 4.0]]))
    assert load_shard_theta(tmp_path / "shard_000.npz", 1).tolist() == [3.0, 4.0]


def test_load_shard_theta_rejects_missing_or_out_of_range_rows(tmp_path):
    path = tmp_path / "shard_000.npz"
    np.savez(path, theta_train=np.array([[1.0, 2.0]]))
    with pytest.raises(IndexError, match="outside"):
        load_shard_theta(path, 1)
```

- [ ] **Step 2: Verify the tests fail**

Run: `rtk pytest -q tests/test_visualize_sampling_shard.py`

Expected: import failure because `visualize_sampling_shard` does not exist.

- [ ] **Step 3: Implement the loader and CLI**

```python
def load_shard_theta(shard_path: Path, sample_index: int) -> np.ndarray:
    with np.load(shard_path) as shard:
        theta = np.asarray(shard["theta_train"], dtype=float)
    if theta.ndim != 2 or not 0 <= sample_index < theta.shape[0]:
        raise IndexError(f"sample index {sample_index} is outside [0, {theta.shape[0]})")
    return theta[sample_index]
```

The CLI shall accept `--shard`, `--sample-index`, `--output-dir`, `--cell-folder`, and `--n-checkpoints`; use the existing `theta_to_parameter_dict`, `run_simulation_with_overrides`, and `compare_and_plot` functions. It shall write `successful_sample_{shard.stem-without-underscores}_idx{index:03d}.png` and a JSON file containing the raw theta, decoded parameter values, source shard, and output path.

- [ ] **Step 4: Verify the focused tests pass**

Run: `rtk pytest -q tests/test_visualize_sampling_shard.py`

Expected: `2 passed`.

### Task 2: Add a fixed-node Slurm array launcher

**Files:**
- Create: `slurm/visualize_sampling_shard.sbatch`

- [ ] **Step 1: Add an array task wrapper**

```bash
#SBATCH --job-name=visualize-shard
#SBATCH --partition=CPUcompute
#SBATCH -w c10

python -u src/calibration/visualize_sampling_shard.py \
  --shard "${SHARD_PATH}" \
  --sample-index "${SLURM_ARRAY_TASK_ID}" \
  --output-dir "${RESULT_DIR}/visualizations"
```

Default `SHARD_PATH` shall be the active `results/surrogate_calibration/sample_shards/shard_000.npz`; retain environment overrides. The submit command shall use `--array=1-42%42`; the wrapper shall pass `SLURM_ARRAY_TASK_ID - 1` to the zero-based shard row index, producing one Slurm sub-job per valid row on `c10`.

- [ ] **Step 2: Validate the script syntax and expected command expansion**

Run: `rtk bash -n slurm/visualize_sampling_shard.sbatch`

Expected: exit code 0.

### Task 3: Submit and refresh the visualization index

**Files:**
- Modify: `results/surrogate_calibration/visualizations/` (generated PNG/JSON outputs)
- Modify: `results/surrogate_calibration/sample_index.json` (generated)
- Modify: `results/surrogate_calibration/index.html` (generated)

- [ ] **Step 1: Submit the array**

Run:

```bash
rtk sbatch --parsable --array=1-42%42 slurm/visualize_sampling_shard.sbatch
```

Expected: one parent job ID whose array children are named `<job>_1` through `<job>_42` and run on `c10`.

- [ ] **Step 2: Submit an afterok index refresh job**

Run:

```bash
rtk sbatch --parsable --dependency=afterok:<array-job-id> \
  --wrap='source /home/zxsun/miniconda3/etc/profile.d/conda.sh && conda activate pp && cd /home/zxsun/BetaBattery && PYTHONPATH=src python -m calibration.surrogate_result_index --result-dir results/surrogate_calibration'
```

Expected: the gallery lists only files associated with the active `shard_000.npz`.

- [ ] **Step 3: Verify generated artifacts after the jobs finish**

Run:

```bash
rtk find results/surrogate_calibration/visualizations -maxdepth 1 -name 'successful_sample_shard000_idx*.png' | rtk wc -l
rtk python -c 'import json; d=json.load(open("results/surrogate_calibration/sample_index.json")); print(len(d["visualizations"]["png"]))'
```

Expected: both commands print `42`.

### Task 4: Verify and commit source changes

**Files:**
- Create: `src/calibration/visualize_sampling_shard.py`
- Create: `slurm/visualize_sampling_shard.sbatch`
- Create: `tests/test_visualize_sampling_shard.py`

- [ ] **Step 1: Run the focused test suite and whitespace check**

Run:

```bash
rtk pytest -q tests/test_visualize_sampling_shard.py tests/test_surrogate_result_index.py tests/test_single_comparison.py
rtk git diff --check
```

Expected: all selected tests pass and the whitespace check exits 0.

- [ ] **Step 2: Commit only source, test, Slurm, and plan changes**

```bash
rtk git add src/calibration/visualize_sampling_shard.py slurm/visualize_sampling_shard.sbatch tests/test_visualize_sampling_shard.py docs/superpowers/plans/2026-06-23-visualize-sampling-shard.md
rtk git commit -m "feat: visualize valid sampling shard rows"
```
