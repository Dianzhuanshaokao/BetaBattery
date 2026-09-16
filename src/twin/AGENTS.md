# Digital Twin Module Agent Guidelines (`src/twin/`)

## 1. Module Role & Pipeline Stage
- **Pipeline Stage**: Stage A (Digital Twin Posterior Representation & Belief State Tracking)
- **Core Objective**: Maintain the probabilistic digital twin belief state $p(\theta \mid D)$ representing 9 physical degradation parameters, manage epistemic parameter uncertainty, provide residual calibration corrections between P2D simulation and physical observations, and support posterior sampling for domain randomization.

---

## 2. Key Components & Architecture (`posterior.py`)

### 2.1 `TwinPosterior`
- **Parameter Representation**: Maintains Gaussian approximation $(\boldsymbol{\mu}_\theta, \boldsymbol{\Sigma}_\theta)$ over 9 physical degradation parameters bounded by physical limits from `configs/calibration_spec.json`.
- **Posterior Sampling (`sample_parameters(n)`)**: Generates randomized parameter vectors for robust domain randomization in RL training (`src/rl/env.py`) and simulation sweeps.
- **Belief State Update**: Incorporates newly observed diagnostic features (e.g. at periodic RPT checkpoints) via Bayesian updating or Kalman-like filter recursions.
- **Uncertainty Quantification**: Computes an epistemic uncertainty score ($\text{Trace}(\boldsymbol{\Sigma}_\theta)$ or normalized determinant) injected directly into `LifecycleState.uncertainty_score`.
- **Residual Correction**: Fits and applies additive or multiplicative residual correction terms $\Delta y(t) = y_{\text{empirical}}(t) - y_{\text{P2D}}(t, \hat{\theta})$ to account for unmodeled side reactions.

---

## 3. Path Conventions & Configurations

### 3.1 Input Resources
- **Configuration Specs (`configs/`)**:
  - `configs/calibration_spec.json`: Nominal parameter values, standard deviations, and physical bounds.
  - `configs/posterior_sampling_config.json`: Prior definitions and sampling hyperparameters.
- **Calibration Outputs (`results/`)**:
  - Checkpoint and sample matrices from `results/surrogate_calibration/` or `results/sbi_Pouches/`.

### 3.2 Path Resolution Hygiene
```python
from pathlib import Path
import os

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CALIBRATION_SPEC = PROJECT_ROOT / "configs" / "calibration_spec.json"
SAMPLING_CONFIG = PROJECT_ROOT / "configs" / "posterior_sampling_config.json"
CALIBRATION_RESULTS = Path(os.getenv("BETABATTERY_RESULTS_DIR", PROJECT_ROOT / "results")) / "surrogate_calibration"
```

---

## 4. Submodule Dependencies
- **Upstream**: Ingests posterior samples and covariance estimates from `src/calibration/`.
- **Downstream**:
  - Injects parameter samples into `src/degradation/simulator.py` for Monte Carlo sweeps.
  - Provides belief state distributions and uncertainty scores to `src/rl/env.py` and `src/transition_model/`.

---

## 5. Verification & Test Commands
Run digital twin posterior tests with `PYTHONPATH=src`:

```bash
PYTHONPATH=src pytest tests/test_twin_posterior.py -v
```
