# Degradation Module Agent Guidelines (`src/degradation/`)

## 1. Module Role & Pipeline Stage
- **Pipeline Stage**: Stage B (P2D Electrochemical Degradation Simulation & Data Factory)
- **Core Objective**: Implement high-fidelity physics-based battery aging simulation using PyBaMM's Doyle-Fuller-Newman (DFN) model coupled with `OKane2023` degradation submodels (SEI growth, lithium plating/stripping, loss of active material, particle cracking), extract physical RPT diagnostic signatures, and compile offline transition datasets for surrogate and RL training.

---

## 2. Key Components & Architecture

### 2.1 `simulator.py`
- Core wrapper for PyBaMM simulation pipelines with chemistry approximations for Kokam SLPB pouch cells and LG M50T cylindrical cells.
- Solvers: Utilizes `pybamm.CasadiSolver` or `pybamm.IDAKLUSolver` for stiff differential-algebraic equations (DAE).
- Degradation Mechanisms:
  - Solvent-diffusion-limited SEI growth (inner and outer SEI layers).
  - Partially reversible lithium plating and dead lithium isolation.
  - Mechanical stress-induced particle cracking and active material loss ($\text{LAM}_{\text{NE}}$, $\text{LAM}_{\text{PE}}$).

### 2.2 `protocol.py`
- Formulates multi-step cycle protocols including Multi-Stage Constant Current (MSCC), Constant Voltage (CV), Artemis/UDDS drive cycle discharges, and periodic Reference Performance Tests (RPT).

### 2.3 `rpt_features.py`
- Computes diagnostic health metrics from simulated RPT checkpoints:
  - $\text{SOH}$: Ratio of 1C discharge capacity to nominal capacity ($Q / Q_0 \times 100\%$).
  - $\text{LLI}$: Loss of Lithium Inventory via electrode stoichiometry shift.
  - $\text{LAM}_{\text{PE}}, \text{LAM}_{\text{NE}}$: Active material degradation ratios.
  - $R_{\text{int}}$: Internal resistance computed from pulse steps.

### 2.4 `data_factory.py`
- Orchestrates batched PyBaMM aging rollouts across diverse parameter sets and MSCC charging actions.
- Packages lifecycle trajectories into standardized transition datasets saved as `.npz` files for downstream Stage C and Stage D consumption.
- The canonical action is exactly `[C1, C2, C3, C4]`; the first three stages cover fixed 20% SOC intervals, C4 continues to 4.2 V, and CV terminates at fixed `I_cut=0.15 A`.
- `ambient_temperature_k` is an explicit PyBaMM boundary parameter with a backward-compatible default of `298.15 K`; low-temperature boundary studies must pass it explicitly and must not clip a valid `283.15 K` initial state.
- Plating overpotential is a required PyBaMM signal. Missing or non-finite variables raise an error; empirical safety constants are not valid labels.

### 2.5 Route A Gate 1 audit
- Before surrogate fitting or RL retraining, run a local pilot and fail-closed audit:
  `PYTHONPATH=src python scripts/generate_physics_transitions.py --n-samples 3 --jobs 1 --audit-output /tmp/transition_audit.json`.
- The audit rejects non-finite arrays, out-of-bound actions, shape drift, and constant plating/temperature/time channels. No large Slurm generation or retraining is permitted until it passes.

### 2.6 Route A Gate 2B full-lifecycle factory

- Generate 6000 independent BOL-to-80%-SOH trajectories across `283.15/298.15/313.15 K` and the `CCCV/MSCCCV` protocol families. Discharge is fixed at 1C to 2.7 V.
- Keep `LifecycleState` at 10 dimensions and store ambient temperature separately as `LifecycleContext` / `contexts [N,1]`.
- At SOH `97.5/95/90/85/82%`, fork two CCCV and three MSCCCV one-step counterfactuals from the exact same PyBaMM state without changing the backbone.
- Store one compressed cycle-resolution NPZ shard per complete trajectory. Checkpoint every 25 cycles and retain failed attempts separately.
- Formal actions use stratified Latin hypercube sampling. Failed primary combinations may use same-stratum scrambled Sobol replacements only after checkpoint recovery and conservative solver retry have failed.
- Aggregate and atomically replace the canonical transition NPZ only after all 6000 backbones reach EOL and the fail-closed audit passes.
- Treat the Kokam pouch dimensions as external-envelope constraints, not internal coated-electrode dimensions. Use the single frozen effective width `0.02409375 m`, calibrated at `298.15 K` under 1C CCCV to `0.739997 Ah` (0.000371% from the 0.740 Ah target), for every Gate 2B run.

### 2.7 `ocv_fitting.py`
- Fits Open Circuit Voltage (OCV) curves and performs differential capacity ($dQ/dV$) peak tracking.

---

## 3. Path Conventions & Dataset Integration

### 3.1 Input Datasets (`data/`)
- References empirical baseline data from `data/` to configure initial capacities, geometry, and validation targets:
  - `data/Oxford_Kokam/cleaned/<cell_id>/`
  - `data/LG_M50T/cleaned/<cell_id>/`

### 3.2 Configuration Files (`configs/`)
- `configs/degradation_config.json`: Physical degradation parameters, thermal boundary conditions, and PyBaMM solver configurations.
- `configs/rpt_short.json` & `configs/rpt_long.json`: RPT diagnostic step timing and current thresholds.

### 3.3 Output Artifacts (`results/`)
- `results/transition_data/`: Canonical storage location for compiled transition tensors (e.g. `results/transition_data/oxford_transitions.npz`, `samples.npz`).
- `results/simulation_<dataset>/`: Checkpoint caches and timeseries traces of full simulations.
- `scratch/`: Temporary serialization buffers for parallel worker processes.

### 3.4 Path Resolution Hygiene
```python
from pathlib import Path
import os

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.getenv("BETABATTERY_DATA_DIR", PROJECT_ROOT / "data"))
TRANSITION_DATA_DIR = Path(os.getenv("BETABATTERY_RESULTS_DIR", PROJECT_ROOT / "results")) / "transition_data"
CONFIG_DIR = PROJECT_ROOT / "configs"
```

---

## 4. Submodule Dependencies
- **Upstream**: Ingests baseline parameters from `configs/` and experimental summaries from `data/`.
- **Downstream**:
  - Delivers transition datasets (`.npz`) to `src/transition_model/` for surrogate training.
  - Delivers offline warmup transitions to `src/rl/replay_buffer.py`.
  - Provides ground-truth simulation trajectory comparisons to `src/evaluation/replay.py`.

---

## 5. Verification & Test Commands
Run degradation module tests with `PYTHONPATH=src`:

```bash
PYTHONPATH=src pytest tests/test_simulator.py \
                     tests/test_p2d_data_factory.py \
                     tests/test_idaklu_solver.py \
                     tests/test_ocv_fitting.py \
                     tests/test_process_oxford_kokam.py -v
```
