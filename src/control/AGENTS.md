# Control Module Agent Guidelines (`src/control/`)

## 1. Module Role & Pipeline Stage
- **Pipeline Stage**: Stage D (Safety Shield & Action Constraint Enforcement)
- **Core Objective**: Implement real-time action projection, boundary clipping, and iterative safety filtering for battery charging protocols to guarantee adherence to charging time deadlines and electrochemical safety envelopes.

---

## 2. Key Components & Contracts

### 2.1 `SafetyShield` (`safety.py`)
- **Action Space**: Multi-Stage Constant Current (MSCC) protocol $a = [C_1, C_2, C_3, C_4]$ (严格 4 维连续控制量，区间 [0.2, 0.2, 0.2, 0.2] 对齐 Attia 2020，截止电流 $I_{\text{cut}} = 0.15\,\text{A}$ 为固定物理门限).
- **Stage 0: 物理边界裁剪 (`project_action`)**:
  - $a \in [C_{\text{min}}, C_{\text{max}}]^4$ (其中 $C_{\text{min}} = [0.5, 0.5, 0.5, 0.4]$, $C_{\text{max}} = [3.0, 2.5, 2.0, 1.5]$)
- **Stage 1: 时间死线梯度对齐 (`_align_time_deadline_gradient`)**:
  - 利用灵敏度梯度 $g_i = \frac{\partial t}{\partial C_i} \approx -\frac{\Delta \text{SOC}_i}{C_i^2}$，根据时间误差 $e_t = t_{\text{curr}} - \tau_{\text{ref}}$ 整体平移充放电倍率中枢，将充电时长拉回目标容差窗口 $[\tau_{\text{ref}} - \tau_{\epsilon}, \tau_{\text{ref}} + \tau_{\epsilon}]$。
- **Stage 2: 热与析锂安全二分收缩 (`_contract_safety_bisection`)**:
  - 若候选动作导致最高温升 $T_{\text{max}} > T_{\text{limit}}$、极化电压 $V_{\text{proxy}} > V_{\text{limit}}$ 或析锂风险 $P_{\text{plating}} > P_{\text{limit}}$，在安全基准 $C_{\text{min}}$ 与候选动作之间进行 6 轮二分搜索：
    $$a(\lambda) = (1 - \lambda) C_{\text{min}} + \lambda a, \quad \lambda \in [0, 1]$$
    收缩至满足硬物理约束的安全凸集。
- **延迟硬指标**: 必须严格低于 **$5\,\text{ms}$**（实测约 $0.45\,\text{ms}$）。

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
