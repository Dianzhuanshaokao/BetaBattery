# RUL Prediction Module Agent Guidelines (`src/rul_prediction/`)

## 1. Module Role & Pipeline Stage
- **Pipeline Stage**: Stage E (Action-Conditioned Remaining Useful Life Prediction)
- **Core Objective**: Predict battery cycle lifetime and remaining useful life (RUL) conditioned on both early-life physical degradation features and prospective repeated charging protocol actions ($a_{\text{repeat}}$), providing mean lifetime estimates and predictive uncertainty.

---

## 2. Key Components & Models

### 2.1 Feature Engineering (`features.py`)
- Extracts degradation trend features from early cycling checkpoints:
  - Capacity decay slope ($\Delta \text{SOH} / \Delta k$)
  - Internal resistance growth rate ($\Delta R / \Delta k$)
  - Relative capacity fade and impedance escalation from initial cycle baseline.

### 2.2 Prediction Models (`models.py`)
- **`ActionConditionedRULPredictor`**:
  - Takes composite input: $[ \text{State features}, \text{Twin posterior parameters}, \text{Action } a ]$.
  - Predicts $RUL_{\text{repeat}}$ (cycles to EOL if action $a$ is persistently applied).
  - Outputs prediction mean $\mu$ and epistemic uncertainty $\sigma$.
- **`GPRRULPredictor`**: Gaussian Process Regression baseline with RBF/Matern kernels providing closed-form analytical uncertainty.
- **`RFRULPredictor`**: Random Forest ensemble baseline for non-parametric comparison.

---

## 3. Path Conventions & Data Sources

### 3.1 Input Datasets (`data/`)
- Ingests empirical cycle histories and checkpoint tables:
  - `data/Oxford_Kokam/cleaned/<cell_id>/summary.csv`
  - `data/LG_M50T/cleaned/<cell_id>/summary.csv`
  - `data/XJTU/clean/<cell_id>/summary.csv`
  - `data/Pouches/clean/<batch>/`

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
- **Upstream**: Consumes physical parameters from `src/calibration/` and `src/twin/`, and diagnostic summaries from `data/`.
- **Downstream**: Auxiliary critic reward shaping and policy candidate pre-screening for `src/rl/`.

---

## 5. Verification & Test Commands
Run RUL prediction tests with `PYTHONPATH=src`:

```bash
PYTHONPATH=src pytest tests/test_rul.py \
                     tests/test_action_conditioned_rul.py -v
```
