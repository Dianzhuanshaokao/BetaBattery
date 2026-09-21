# VITO LG MJ1 Data Ingestion Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Download, verify, clean, and organize the ten VITO/4TU LG MJ1 25°C cells into a reproducible schema-v2 dataset without modifying the existing legacy 81-cell data.

**Architecture:** A source-manifest-driven downloader retrieves only explicitly selected VITO files and verifies published MD5 plus local SHA-256. A deterministic cleaner converts each source CSV into a per-cell schema-v2 directory, while a separate observation builder selects the first two qualified complete constant-current discharge curves across the real available rates and emits the 100-point SBI input artifacts. Dynamic driving curves remain gated by an explicit SBI training-domain support audit. Raw/legacy data remain immutable and all generated artifacts are tracked through manifests rather than Git.

**Tech Stack:** Python 3.11, `pathlib`, `json`, `hashlib`, `urllib`/`requests` if already available, `numpy`, `pandas`, `pytest`, and the existing project CLI conventions.

**Spec:** GitHub Issue #5, [VITO LG MJ1 Stage 0–F scope](https://github.com/Dianzhuanshaokao/BetaBattery/issues/5), especially Workstreams 1–3 and the directory/manifest contract.

## Global Constraints

- Process only the ten 25°C VITO cells `78,79,82,83,85,86,87,88,89,91` in this plan.
- Do not download or process VITO 45°C or Joule 81-cell data in this plan.
- Preserve existing `data/LG_MJ1/raw/` and `data/LG_MJ1/cleaned/` without overwriting or reclassifying them.
- Raw downloaded files are not committed to Git; small manifests and schemas may be committed.
- Source records must preserve DOI, repository record identifier, file name, URL, license metadata, published MD5, local SHA-256, byte size, and processing version.
- Current sign convention is charge positive and discharge negative; no artificial noise is added to SBI curves.
- The extraction candidate set is C/20, C/3, 0.5C, and 1C; this is not verified training coverage. The local pickle's training protocols remain unverified. A small normalized RMS distance is not a model applicability gate. Dynamic driving episodes remain prohibited.
- All scripts expose `--data-root`, `--output-dir`, and verification/dry-run controls where applicable.
- Heavy downloads/decompression are explicit user actions and must not run during unit-test collection.
- No Stage C/D proxy, RL, reward, or P2D contract changes are included in this plan.

---

### Task 1: Commit source and schema manifest contract

**Files:**
- Modify: `.gitignore`
- Create: `data/LG_MJ1/manifests/schema_v2.json`
- Create: `data/LG_MJ1/manifests/vito_4tu_2021_source.json`
- Test: `tests/test_vito_schema_v2.py`

**Interfaces:**
- `schema_v2.json` defines required artifact names, canonical columns, dtypes, units, and version `2`.
- `vito_4tu_2021_source.json` contains a `record_doi`, `record_id`, `license`, and a `files` array with `cell_id`, `temperature_k`, `protocol_family`, `name`, `url`, `size_bytes`, and `md5`.
- The Git ignore contract ignores raw and per-cell cleaned data while allowing the small `manifests/` files to be versioned.

- [ ] **Step 1: Write failing schema tests**

```python
def test_vito_schema_declares_required_artifacts_and_columns():
    schema = json.loads(Path("data/LG_MJ1/manifests/schema_v2.json").read_text())
    assert schema["schema_version"] == "2"
    assert schema["artifacts"]["observation_100"]["shape"] == [1, 100]
    assert "current_a" in schema["columns"]["traces.csv"]
    assert "temperature_k" in schema["columns"]["summary.csv"]
```

- [ ] **Step 2: Run the tests and verify RED**

Run: `conda run -n pp pytest -q tests/test_vito_schema_v2.py`

Expected: FAIL because the schema and loader contract do not yet exist.

- [ ] **Step 3: Add the versioned schema and source manifest**

Define the exact canonical columns for `summary.csv`, `cycle_summary.csv`, `traces.csv`, `protocol.json`, `inference_curve.csv`, `blind_check_curve.csv`, `observation_100.npy`, and `preprocessing_manifest.json`. Add only the ten approved 25°C files and their published MD5 values. Keep 45°C and Joule entries out of the active file list.

- [ ] **Step 4: Add Git ignore exceptions and minimal manifest loader**

Allow `data/LG_MJ1/manifests/*.json` and `*.sha256` to be tracked while continuing to ignore raw and generated per-cell data. Expose a small loader that validates schema version, selected cell IDs, and required manifest keys.

- [ ] **Step 5: Run the tests and verify GREEN**

Run: `conda run -n pp pytest -q tests/test_vito_schema_v2.py`

- [ ] **Step 6: Commit**

```bash
git add .gitignore data/LG_MJ1/manifests tests/test_vito_schema_v2.py
git commit -m "feat(data): define VITO MJ1 schema v2 and source manifest"
```

### Task 2: Implement resumable VITO source downloader and checksum verifier

**Files:**
- Create: `scripts/data_processing/download_vito_mj1.py`
- Test: `tests/test_vito_download_manifest.py`
- Modify: `data/LG_MJ1/manifests/vito_4tu_2021_source.json`

**Interfaces:**
- `load_source_manifest(path: Path) -> dict`
- `verify_file(path: Path, expected_md5: str, expected_size: int | None) -> dict[str, object]`
- `download_file(url: str, destination: Path, expected_md5: str, expected_size: int | None, resume: bool) -> dict[str, object]`
- CLI: `python scripts/data_processing/download_vito_mj1.py --data-root data/LG_MJ1 --output-dir data/LG_MJ1/sources/vito_4tu_2021/raw --manifest data/LG_MJ1/manifests/vito_4tu_2021_source.json --dry-run|--verify-only|--resume`

- [ ] **Step 1: Write failing downloader tests with a local HTTP fixture**

Test a valid file, checksum mismatch, byte-size mismatch, interrupted/resumed transfer, existing valid file reuse, and refusal to overwrite an existing invalid file without `--force`.

- [ ] **Step 2: Run the tests and verify RED**

Run: `conda run -n pp pytest -q tests/test_vito_download_manifest.py`

Expected: FAIL because downloader functions are absent.

- [ ] **Step 3: Implement manifest-driven download**

Use temporary `.part` files, stream chunks, support HTTP range resume, compute MD5 and SHA-256 in one pass, atomically rename only after verification, and emit a machine-readable verification report. `--dry-run` performs no network writes; `--verify-only` performs no downloads.

- [ ] **Step 4: Verify GREEN and run shell help smoke test**

Run:

```bash
conda run -n pp pytest -q tests/test_vito_download_manifest.py
python scripts/data_processing/download_vito_mj1.py --help
```

- [ ] **Step 5: Commit**

```bash
git add scripts/data_processing/download_vito_mj1.py tests/test_vito_download_manifest.py data/LG_MJ1/manifests/vito_4tu_2021_source.json
git commit -m "feat(data): add resumable VITO MJ1 downloader"
```

### Task 3: Implement raw CSV normalization and per-cell schema-v2 cleaning

**Files:**
- Create: `data/LG_MJ1/process_vito_4tu.py`
- Test: `tests/test_vito_preprocessing.py`
- Test fixture: `tests/fixtures/vito_mini/`

**Interfaces:**
- `normalize_vito_columns(frame: pandas.DataFrame) -> pandas.DataFrame`
- `class VitoCellCleaner`
- `VitoCellCleaner.clean(source_file: Path, cell_id: int, temperature_k: float, output_cell_dir: Path) -> dict[str, object]`
- CLI: `python data/LG_MJ1/process_vito_4tu.py --data-root data/LG_MJ1 --source-dir data/LG_MJ1/sources/vito_4tu_2021/raw --output-dir data/LG_MJ1/cleaned/schema_v2/vito_4tu_2021 --manifest data/LG_MJ1/manifests/vito_4tu_2021_source.json --temperature-k 298.15`

- [ ] **Step 1: Create minimal raw CSV fixtures and failing normalization tests**

Fixtures include mixed capitalization/spacing in source column names, charge-positive/discharge-negative current, repeated timestamps, one RPT-like interruption, and one malformed row. Tests assert canonical columns, finite numeric data, monotonic repaired time, and rejection of unrecoverable rows.

- [ ] **Step 2: Run the tests and verify RED**

Run: `conda run -n pp pytest -q tests/test_vito_preprocessing.py`

- [ ] **Step 3: Implement deterministic normalization**

Normalize names into `time_s`, `current_a`, `voltage_v`, `temperature_k`, retain source row indices, convert temperature to Kelvin, preserve charge-positive sign, sort/reject timestamps according to explicit quality rules, and never fabricate LLI/LAM values. Emit quality flags when a diagnostic is unavailable.

- [ ] **Step 4: Emit cycle and diagnostic artifacts**

Write `summary.csv`, `cycle_summary.csv`, `traces.csv`, `protocol.json`, and `preprocessing_manifest.json` into `cleaned/schema_v2/vito_4tu_2021/cells/cell_<id>/`. All paths are created with `pathlib` and are safe to rebuild into a staging directory.

- [ ] **Step 5: Verify GREEN and rerun fixture audit**

Run: `conda run -n pp pytest -q tests/test_vito_preprocessing.py tests/test_vito_schema_v2.py tests/test_vito_layout_audit.py`

- [ ] **Step 6: Commit**

```bash
git add data/LG_MJ1/process_vito_4tu.py tests/test_vito_preprocessing.py tests/fixtures/vito_mini
git commit -m "feat(data): normalize VITO MJ1 traces into schema v2"
```

### Task 4: Implement qualified-curve selection and 100-point SBI observation export

**Files:**
- Create: `src/calibration/vito_observation.py`
- Create: `scripts/data_processing/export_vito_observations.py`
- Test: `tests/test_vito_observation_100.py`
- Test: `tests/test_vito_curve_selection.py`

**Interfaces:**
- `select_qualified_constant_current_curves(traces: pandas.DataFrame, tolerance: float = 0.05) -> tuple[pandas.DataFrame, pandas.DataFrame]`
- `resample_observation_100(curve: pandas.DataFrame, voltage_min_v: float = 2.5, voltage_max_v: float = 4.2) -> numpy.ndarray`
- `write_observation_pair(cell_dir: Path, inference_curve: pandas.DataFrame, blind_curve: pandas.DataFrame) -> dict[str, object]`

- [ ] **Step 1: Write failing curve-selection and preprocessing tests**

Assert that the first eligible complete constant-current curve is inference, the next independent curve is blind, non-constant or wrong-sign segments are rejected, no nearest-rate substitution occurs, output is `(1, 100)` `float32`, and voltage/time normalization follows the Issue #5 formula.

- [ ] **Step 2: Run the tests and verify RED**

Run: `conda run -n pp pytest -q tests/test_vito_curve_selection.py tests/test_vito_observation_100.py`

- [ ] **Step 3: Implement exact selection and interpolation**

Use source cycle/step ordering, require a complete constant-current discharge segment at C/20, C/3, 0.5C, or 1C, preserve source provenance and rate metadata, and linearly interpolate to a 100-point uniform time axis. Compute `t_typ=3600*Q_rated*DOD/abs(I)`, `t_norm=t/t_typ`, and `y_obs=sqrt(t_norm**2+V_norm**2)`. Fail with a named quality error if fewer than two qualified curves exist; dynamic driving episodes are excluded.

- [ ] **Step 4: Write CSV/NPY/manifest outputs**

Write `inference_curve.csv`, `blind_check_curve.csv`, and `observation_100.npy` under each cell directory. Record selected source rows, current mean/std, voltage endpoints, and preprocessing version in `preprocessing_manifest.json`.

- [ ] **Step 5: Verify GREEN**

Run: `conda run -n pp pytest -q tests/test_vito_curve_selection.py tests/test_vito_observation_100.py`

- [ ] **Step 6: Commit**

```bash
git add src/calibration/vito_observation.py scripts/data_processing/export_vito_observations.py tests/test_vito_curve_selection.py tests/test_vito_observation_100.py
git commit -m "feat(calibration): export VITO MJ1 SBI observation pairs"
```

### Task 5: Add dataset-wide audit, dry-run path report, and documentation synchronization

**Files:**
- Create: `scripts/data_processing/audit_vito_mj1_layout.py`
- Test: `tests/test_vito_layout_audit.py`
- Modify: `AGENTS.md`
- Modify: `README.md`

**Interfaces:**
- `audit_vito_layout(data_root: Path, expected_cells: Sequence[int], temperature_k: float) -> dict[str, object]`
- CLI: `python scripts/data_processing/audit_vito_mj1_layout.py --data-root data/LG_MJ1 --clean-root data/LG_MJ1/cleaned/schema_v2/vito_4tu_2021 --json-out data/LG_MJ1/manifests/vito_4tu_2021_audit.json`

- [ ] **Step 1: Write failing audit tests**

Test exact 10-cell membership, no duplicate Cell91, required artifact presence, raw checksum matching, legacy-path non-interference, and failure reporting for missing cells or stale manifests.

- [ ] **Step 2: Run the tests and verify RED**

Run: `conda run -n pp pytest -q tests/test_vito_layout_audit.py`

- [ ] **Step 3: Implement audit and staging report**

Return pass/fail counts, missing/extra cells, checksum failures, artifact failures, quality warnings, and a deterministic JSON report. The audit must not modify source or cleaned files.

- [ ] **Step 4: Synchronize AGENTS.md and README.md**

Document the VITO source DOI, schema-v2 paths, 10-cell 25°C scope, deferred 45°C/Joule paths, raw immutability, and explicit download/clean/audit commands. Do not change Stage C/D contracts in this data-only plan.

- [ ] **Step 5: Verify the complete data-engineering test set**

Run:

```bash
conda run -n pp pytest -q \
  tests/test_vito_schema_v2.py \
  tests/test_vito_download_manifest.py \
  tests/test_vito_preprocessing.py \
  tests/test_vito_curve_selection.py \
  tests/test_vito_observation_100.py \
  tests/test_vito_layout_audit.py
```

- [ ] **Step 6: Commit**

```bash
git add scripts/data_processing/audit_vito_mj1_layout.py tests/test_vito_layout_audit.py AGENTS.md README.md
git commit -m "feat(data): add VITO MJ1 layout audit and documentation"
```

## Final Verification

- [ ] Run the complete existing regression suite with the `pp` environment.
- [ ] Run the data-engineering tests from a clean checkout without VITO raw files; only fixture tests may execute.
- [ ] Run `python scripts/data_processing/download_vito_mj1.py --dry-run` and confirm it proposes exactly the ten 25°C cells.
- [ ] Run `python scripts/data_processing/audit_vito_mj1_layout.py --help` and `bash -n` is not applicable because all new tools are Python.
- [ ] Confirm `git status --short` contains no generated raw/cleaned data.
- [ ] Confirm no Stage C/D production files were changed.
