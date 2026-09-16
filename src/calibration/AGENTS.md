# Calibration Module Agent Guidelines (`src/calibration/`)

## 1. Module Role & Pipeline Stage
- **Pipeline Stage**: Stage A (Digital Twin Calibration & Parameter Identification)
- **Core Objective**: Invert 9 physical degradation parameters (SEI lithium diffusivity, molar volumes, activation energy, dead lithium decay, plating reaction rate, cathode/anode LAM rates, crack rate factor, negative electrode diffusion activation energy) from empirical battery cycling data using Simulation-Based Inference (SBI) and surrogate-assisted Bayesian calibration.

---

## 2. Path Conventions & Data Ingestion

### 2.1 Input Data Sources (`data/`)
This module strictly reads empirical diagnostic checkpoints and timeseries profiles from `data/`:
- **Oxford Kokam**: `data/Oxford_Kokam/cleaned/<cell_id>/summary.csv` and `traces.csv`
  - Default benchmark: `data/Oxford_Kokam/cleaned/40T_DriveCycle_Oxford_Kokam_cell_1`
- **LG M50T**: `data/LG_M50T/cleaned/<cell_id>/summary.csv` and `traces.csv`
- **XJTU**: `data/XJTU/clean/<cell_id>/summary.csv` and `traces.csv`
- **Pouches**: `data/Pouches/clean/<batch>/manifest.json`

### 2.2 Configuration Specs (`configs/`)
- `configs/calibration_spec.json`: Prior distributions, nominal parameters, bounds, and RPT target weights.
- `configs/posterior_sampling_config.json`: Sampling strategy, Latin Hypercube / Sobol sampling sizes, noise tolerances.

### 2.3 Output Artifacts (`results/`)
All generated outputs must be directed to `results/` or dedicated subfolders:
- `results/sbi_<dataset>/`: Posterior samples, neural density estimator weights (`.pt`), summary loss tables.
- `results/surrogate_calibration/`: Forward surrogate calibration outputs, candidate parameter rankings, `index.json`.
- `results/simulation_<dataset>/`: Raw PyBaMM simulation runs generated during calibration evaluations.
- `scratch/`: Ephemeral inter-process communication files (e.g. `scratch/sim_in_<uuid>.pkl`) executed by `run_single_simulation_subproc.py`.

---

## 3. Path Resolution Standards
- **Never Hardcode Home Paths**: Use dynamic path resolution relative to `PROJECT_ROOT`:
  ```python
  from pathlib import Path
  import os

  PROJECT_ROOT = Path(__file__).resolve().parents[2]
  DEFAULT_DATA_ROOT = PROJECT_ROOT / "data" / "Oxford_Kokam" / "cleaned"
  DEFAULT_RESULTS_ROOT = PROJECT_ROOT / "results" / "surrogate_calibration"
  DEFAULT_SPEC_PATH = PROJECT_ROOT / "configs" / "calibration_spec.json"
  ```
- **CLI Standard Arguments**:
  Expose `--data-root`, `--spec-path`, `--output-dir`, and `--cell-id` in all executable calibration scripts.

---

## 4. Key Components & Architecture
- `sbi_engine.py`: Core Bayesian inference engine via `sbi`, training neural density estimators $q_\phi(\theta \mid x)$ over simulated RPT signatures.
- `run_surrogate_calibration.py`: High-throughput surrogate-first calibration workflow that fits a fast surrogate over simulation shards and inverts optimal parameter sets.
- `surrogate_result_index.py`: Indexing, query, and deduplication engine for parameter-simulation pairs.
- `run_sequential_calibration.py`: Multi-checkpoint sequential Bayesian updater with checkpointing and resume capability.
- `run_single_simulation_subproc.py`: Isolated worker executing individual PyBaMM simulations with hard subprocess timeout protection.
- `plot_predictive_check.py` & `plot_sbi_posterior.py`: Visual posterior verification and predictive check plotting.

---

## 5. Submodule Dependencies
- **Upstream**: Reads raw/cleaned data from `data/`, configuration schemas from `configs/`.
- **Downstream**: Supplies posterior parameter distributions and covariance matrices to `src/twin/posterior.py` and `src/transition_model/`.
- **Sibling Interaction**: Invokes `src/degradation/simulator.py` and `src/degradation/rpt_features.py` for physical simulations and feature extractions.

---

## 6. Verification & Test Commands
Run calibration-specific tests with `PYTHONPATH=src`:

```bash
PYTHONPATH=src pytest tests/test_sbi.py \
                     tests/test_single_comparison.py \
                     tests/test_surrogate_calibration.py \
                     tests/test_surrogate_result_index.py \
                     tests/test_sequential_resume.py \
                     tests/test_subprocess_timeout.py \
                     tests/test_hybrid_priors.py \
                     tests/test_oxford_cp_window_comparison.py -v
```
