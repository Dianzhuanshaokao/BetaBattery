# Control Module Agent Guidelines (`src/control/`)

## 1. Module Role & Pipeline Stage
- **Pipeline Stage**: Stage D (Safety Shield & Action Constraint Enforcement)
- **Core Objective**: Implement real-time action projection, boundary clipping, and iterative safety filtering for battery charging protocols to guarantee adherence to charging time deadlines and electrochemical safety envelopes.

---

## 2. Key Components & Contracts

### 2.1 `SafetyShield` (`safety.py`)
- **Action Space**: Multi-Stage Constant Current + Constant Voltage (MSCC+CV) protocol $a = [C_1, C_2, C_3, I_{\text{cut}}]$ (4-dimensional continuous action).
- **Action Projection**: Enforces physical bounding box constraints directly on charging current rates and cutoff current:
  - $C_1, C_2, C_3 \in [C_{\text{min}}, C_{\text{max}}]$
  - $I_{\text{cut}} \in [I_{\text{cut,min}}, I_{\text{cut,max}}]$
- **Iterative Safety Barrier (`enforce`)**:
  - Iteratively evaluates candidate actions through `transition_model` (up to 12 iterations).
  - Evaluates constraints via `ConstraintReport`:
    - **Time Deadline**: $|t_{\text{charge}} - \tau_{\text{ref}}| \le \tau_{\epsilon}$
    - **Thermal Envelope**: $T_{\text{max}} \le T_{\text{limit}}$ (e.g. 318.15 K / 45°C)
    - **Voltage Proxy**: $V_{\text{proxy}} \le V_{\text{limit}}$ (e.g. 4.25 V)
    - **Lithium Plating Risk**: $P_{\text{plating}} \le P_{\text{limit}}$
  - Systematically throttles C-rates and adjusts cutoff current if violations occur until a feasible action is attained.

### 2.2 `ConstraintReport` Dataclass
Encapsulates constraint diagnostic violations:
```python
@dataclass
class ConstraintReport:
    time_violation: float
    temperature_violation: float
    voltage_violation: float
    plating_violation: float
    feasible: bool
```

---

## 3. Path Conventions & Configurations

- **Configuration Specs (`configs/`)**:
  - `configs/constraints_config.json`: Constraint boundaries ($T_{\text{limit}}, V_{\text{limit}}, P_{\text{limit}}, \tau_{\text{ref}}, \tau_{\epsilon}, C_{\text{bounds}}$).
  - `configs/rl_lifecycle_config.json`: Integrated RL and safety shield hyperparameter block.
- **Path Resolution**:
  ```python
  from pathlib import Path
  PROJECT_ROOT = Path(__file__).resolve().parents[2]
  DEFAULT_CONSTRAINTS_CONFIG = PROJECT_ROOT / "configs" / "constraints_config.json"
  ```

---

## 4. Submodule Dependencies
- **Upstream**: Consumes state transition predictions from `src/transition_model/model.py`.
- **Downstream**: Embedded directly in `src/rl/env.py` (`LifecycleBatteryChargingEnv`) during each `env.step()`.
- **Contracts**: Uses `src/lifecycle/contracts.py` types (`LifecycleState`, `LifecycleAction`).

---

## 5. Verification & Test Commands
Run safety shield verification tests with `PYTHONPATH=src`:

```bash
PYTHONPATH=src pytest tests/test_lifecycle_env.py tests/test_rl.py -k "shield or constraint or safe" -v
```
