# Lifecycle Module Agent Guidelines (`src/lifecycle/`)

## 1. Module Role & Pipeline Stage
- **Pipeline Stage**: Cross-Stage Type Contract & Schema Foundation (Stage C & Stage D)
- **Core Objective**: Define strongly-typed dataclasses and serialization contracts governing state representations, charging protocol actions, transition tuples, and physical damage breakdowns across the digital twin and reinforcement learning boundary.

---

## 2. Key Data Contracts (`contracts.py`)

### 2.1 `LifecycleState`
Canonical 10-dimensional belief state representation:
```python
@dataclass
class LifecycleState:
    soh: float                  # State of Health (%) [0, 100]
    resistance_ohm: float       # Internal resistance (Ohms)
    temperature_k: float        # Cell bulk/surface temperature (Kelvin)
    throughput_ah: float        # Cumulative charge throughput (Ah)
    lli_pct: float = 0.0        # Loss of Lithium Inventory (%)
    lam_ne_pct: float = 0.0     # Negative electrode active material loss (%)
    lam_pe_pct: float = 0.0     # Positive electrode active material loss (%)
    soh_trend: float = 0.0      # Local derivative / slope of capacity fade
    resistance_trend: float = 0.0 # Local slope of resistance increase
    uncertainty_score: float = 0.0 # Posterior epistemic uncertainty score
```
Includes `to_dict()`, `from_dict()`, and `to_array()` methods for seamless tensor interoperability.

### 2.2 `LifecycleAction`
参考经典快充协议优化方法（**Attia, P. M. et al. Closed-loop optimization of fast-charging protocols for batteries with machine learning. *Nature* 578, 397–402 (2020)**），充电协议采用**多阶段恒流快充方式（Multi-Stage Constant Current, MSCC）**。

动作空间为 **4 维连续控制量** $a_t = [C_1, C_2, C_3, C_4]$，优化各分段恒流倍率（各段 $\Delta\text{SOC}_i = 0.20$ 覆盖 0%~80% 核心快充窗口）。恒压阶段的截止电流 $I_{\text{cut}}$（默认为 0.15 A，对应 0.20C）作为实验协议的固有固定物理门限，严禁并入动作空间：
```python
@dataclass
class LifecycleAction:
    c_rate_1: float             # 恒流阶段 1 充电倍率 (SOC 0% ~ 20%)
    c_rate_2: float             # 恒流阶段 2 充电倍率 (SOC 20% ~ 40%)
    c_rate_3: float             # 恒流阶段 3 充电倍率 (SOC 40% ~ 60%)
    c_rate_4: float             # 恒流阶段 4 充电倍率 (SOC 60% ~ 80%)
```

### 2.3 `DamageBreakdown` & 多目标损失分解
奖励与损失设计综合考虑多项物理与操作惩罚（寿命衰减、充电时间偏差、过温、析锂风险等）：
```python
@dataclass
class DamageBreakdown:
    damage_total: float         # 综合步惩罚
    damage_soh: float           # 容量衰减损失 (Capacity fade loss)
    damage_resistance: float    # 内阻增长损失 (Resistance increase loss)
    damage_plating: float       # 析锂损伤惩罚 (Plating risk penalty)
    time_penalty: float = 0.0   # 充电时间偏离惩罚 (Time deviation loss)
    thermal_penalty: float = 0.0 # 过温风险惩罚 (Thermal violation penalty)
```

### 2.4 `TransitionStep`
Standardized lifecycle transition tuple containing `state`, `action`, `next_state`, `reward`, `terminated`, `truncated`, `diagnostics`, and `risks`.

---

## 3. Path Conventions & Configuration Specs

- **Schema Configuration (`configs/`)**:
  - `configs/state_schema.json`: Formal JSON schema specifying field names, bounds, default values, and dimensionality for `LifecycleState` (10-dim) and `LifecycleAction` (4-dim).
- **Path Resolution**:
  ```python
  from pathlib import Path
  PROJECT_ROOT = Path(__file__).resolve().parents[2]
  SCHEMA_FILE = PROJECT_ROOT / "configs" / "state_schema.json"
  ```

---

## 4. Submodule Dependencies
- **Universal Boundary Provider**: This module provides the central data contracts consumed by:
  - `src/transition_model/model.py` (predicts `LifecycleState` given 4-dim `LifecycleAction`)
  - `src/control/safety.py` (constrains 4-dim `LifecycleAction`)
  - `src/rl/env.py` (implements Gym step transitions using `TransitionStep` and multi-item reward)
  - `src/rl/replay_buffer.py` (stores serialized contracts)
  - `src/twin/posterior.py` (maps posterior samples to `uncertainty_score`)

---

## 5. Verification & Test Commands
Run contracts test suite with `PYTHONPATH=src`:

```bash
PYTHONPATH=src pytest tests/test_lifecycle_contracts.py -v
```
