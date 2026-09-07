# Reinforcement Learning Module Agent Guidelines (`src/rl/`)

## 1. Module Role & Pipeline Stage
- **Pipeline Stage**: Stage D (Constrained Reinforcement Learning Closed-Loop MVP)
- **Core Objective**: Train a constrained reinforcement learning agent (Asymmetric Soft Actor-Critic) on a full lifecycle battery environment (`LifecycleBatteryChargingEnv`), learning optimal MSCC charging protocols that maximize remaining battery life while satisfying charging time deadlines, thermal envelopes, and electrochemical safety constraints.

---

## 2. Key Components & Architecture

### 2.1 `LifecycleBatteryChargingEnv` (`env.py`)
- Gymnasium-compatible Constrained Markov Decision Process (CMDP) environment.
- **Episode Lifecycle**: Runs from Beginning of Life (BOL, SOH = 100%) to End of Life (EOL, e.g. SOH $\le$ 80%).
- **Observation Space**: 10-dimensional vector matching `LifecycleState` (`[SOH, R, T, Throughput, LLI, LAM_NE, LAM_PE, SOH_trend, R_trend, Uncertainty]`).
- **Action Space**: **4 维连续控制量** $a = [C_1, C_2, C_3, I_{\text{cut}}]$，基于多阶段恒流恒压（MSCC+CV）快充协议架构，控制三段恒流充电倍率及恒压截止电流门限。
- **Reward Function（奖励与综合损失设计）**:
  > **重要说明**：奖励函数的设计需进一步讨论并纳入多项损失，而非单纯依赖单一即时寿命衰减。综合奖励可由寿命衰减、充电耗时偏离、温度过温与析锂风险损失等项联合构成：
  $$r_t = - \left( w_{\text{life}} \cdot d_{\text{life}}(t) + w_{\text{time}} \cdot L_{\text{time}}(t) + w_{\text{temp}} \cdot L_{\text{temp}}(t) + w_{\text{plate}} \cdot L_{\text{plate}}(t) \right)$$
  - $d_{\text{life}}(t)$: 增量退化损失（容量损失 $\Delta\text{SOH}$ 与内阻增长 $\Delta R$）
  - $L_{\text{time}}(t)$: 充电时间偏离目标死线的惩罚（$|t_{\text{charge}} - \tau_{\text{ref}}| > \tau_{\epsilon}$）
  - $L_{\text{temp}}(t)$: 最高温度越界惩罚（$\max(0, T_{\text{max}} - T_{\text{limit}})$）
  - $L_{\text{plate}}(t)$: 负极析锂过电位风险惩罚
- **Integrated Safety**: Embedded `SafetyShield` from `src/control/safety.py` projects and enforces boundaries during each step.

### 2.2 `AsymmetricSAC` (`agent.py`)
- Off-policy Actor-Critic architecture tailored for partially observable battery states:
  - **Actor**: Policies conditioned on standard 10-dimensional operational observation.
  - **Critic**: Evaluates value conditioned on privileged information (e.g. underlying digital twin parameter beliefs and complete degradation vectors).

### 2.3 `ReplayBuffer` (`replay_buffer.py`)
- Cyclic memory buffer with native support for pre-loading offline transition datasets (e.g. `results/transition_data/oxford_transitions.npz`) for warm-starting policy training.

### 2.4 `train_agent.py`
- Command-line entry point orchestrating training loops, offline-to-online transitions, periodic evaluation, and model checkpointing.

---

## 3. Path Conventions & Dataset Locations

### 3.1 Input Resources
- **Offline Transition Datasets (`results/transition_data/`)**:
  - `results/transition_data/oxford_transitions.npz` (compiled from `data/Oxford_Kokam/cleaned/` via `data_factory.py`).
- **Surrogate Weights (`results/transition_data/`)**:
  - `results/transition_data/surrogate_model.npz` (transition model checkpoint).
- **Configuration Specs (`configs/`)**:
  - `configs/rl_lifecycle_config.json`
  - `configs/constraints_config.json`
  - `configs/rl_config.json`

### 3.2 Output Artifacts (`results/rl_training/`)
- Checkpoints saved to `results/rl_training/checkpoints/best_policy.pt` and `checkpoint_epoch_*.pt`.
- Training curves and evaluation logs saved to `results/rl_training/metrics.json` and TensorBoard directories.

### 3.3 Path Resolution Hygiene
```python
from pathlib import Path
import os

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TRANSITIONS = PROJECT_ROOT / "results" / "transition_data" / "oxford_transitions.npz"
DEFAULT_SURROGATE = PROJECT_ROOT / "results" / "transition_data" / "surrogate_model.npz"
DEFAULT_OUTPUT = PROJECT_ROOT / "results" / "rl_training"
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "rl_lifecycle_config.json"
```

---

## 4. Submodule Dependencies
- **Upstream**:
  - Consumes transition predictions from `src/transition_model/model.py`.
  - Uses `src/control/safety.py` to enforce action constraints.
  - Ingests data schemas from `src/lifecycle/contracts.py`.
- **Downstream**: Delivers trained policies to `src/evaluation/replay.py` for physical validation and rank testing.

---

## 5. Verification & Test Commands
Run RL test suite with `PYTHONPATH=src`:

```bash
PYTHONPATH=src pytest tests/test_lifecycle_env.py \
                     tests/test_asymmetric_sac.py \
                     tests/test_rl_training_smoke.py \
                     tests/test_rl.py -v
```
