# Evaluation Module Agent Guidelines (`src/evaluation/`)

## 1. Module Role & Pipeline Stage
- **Pipeline Stage**: Stage F (P2D Replay Referee & Strategy Ranking Evaluation)
- **Core Objective**: Verify policy validity and digital twin fidelity by comparing surrogate-predicted state trajectories and policy rankings against ground-truth PyBaMM P2D simulations and empirical cell test records.

---

## 2. Key Components & Functions (`replay.py`)

### 2.1 `compute_replay_consistency(predicted, observed) -> dict[str, float]`
- Calculates quantitative trajectory alignment metrics:
  - **RMSE** (Root Mean Square Error): Penalizes large trajectory deviations in SOH, temperature, or internal resistance.
  - **MAE** (Mean Absolute Error): Average absolute tracking discrepancy.
  - **Bias**: Directional drift metric ($\text{mean}(\hat{y} - y)$) to detect systematic over- or under-estimation of battery degradation.

### 2.2 `compare_strategy_rankings(twin_scores, real_scores) -> dict[str, float | bool]`
- Evaluates candidate charging strategies evaluated under the digital twin against true battery life outcomes:
  - **Spearman Rank Correlation Coefficient** ($\rho$): Assesses monotonic preservation of policy quality ($[-1, 1]$).
  - **`same_top1`**: Boolean flag indicating whether the top-ranked policy identified in the twin is also optimal under true physics.

---

## 3. Path Conventions & Data Sources

### 3.1 Input Sources
- **Empirical Diagnostics (`data/`)**: Checkpoints from `data/Oxford_Kokam/cleaned/<cell_id>/summary.csv` or `data/LG_M50T/cleaned/`.
- **Offline Results (`results/`)**:
  - Trajectory logs in `results/rl_training/` and rollout evaluations from `scripts/run_end_to_end_rollout.py`.
  - P2D simulation benchmarks in `results/simulation_*/`.
- **Configuration (`configs/`)**:
  - `configs/experiment_plan_config.json`: Protocol definition for candidate strategy testing.

### 3.2 Path Resolution
```python
from pathlib import Path
import os

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.getenv("BETABATTERY_DATA_DIR", PROJECT_ROOT / "data"))
RESULTS_DIR = Path(os.getenv("BETABATTERY_RESULTS_DIR", PROJECT_ROOT / "results"))
```

---

## 4. Submodule Dependencies
- **Upstream**: Consumes rollout states from `src/rl/` and ground-truth simulations from `src/degradation/simulator.py`.
- **Downstream**: Informs twin updates and uncertainty bounds in `src/twin/posterior.py`.

---

## 5. Verification & Test Commands
Run evaluation tests with `PYTHONPATH=src`:

```bash
PYTHONPATH=src pytest tests/test_evaluation_replay.py -v
```
