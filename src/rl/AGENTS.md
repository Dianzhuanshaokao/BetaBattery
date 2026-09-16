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
- **Privileged Observation Space (`privileged_observation_space`)**: 6 维微观物理特权观测向量，专用于非对称 Critic：
  `[eta_plating, delta_l_sei, cs_surf_ne, cs_surf_pe, delta_phi_e, delta_temp_core_surf]`，在 `reset()` 和 `step()` 的 `info["priv_obs"]` 及 `info["privileged_observations"]` 中实时返回，并通过 `env.get_privileged_observation()` 导出。
- **Action Space**: **严格 4 维连续控制量** $a = [C_1, C_2, C_3, C_4]$，基于 MSCC 4 阶段恒流充电架构（[0.2, 0.2, 0.2, 0.2] 对齐 Attia 2020）。截止电流 $I_{\text{cut}} = 0.15\,\text{A}$ 为固定物理门限，严禁并入动作空间。
- **Integrated Safety**: Embedded `SafetyShield` from `src/control/safety.py` executing Stage 1 time gradient alignment and Stage 2 thermal/plating bisection contraction during each step.

### 2.2 `AsymmetricSAC` (`agent.py`)
- Off-policy Actor-Critic architecture tailored for partially observable battery states:
  - **Actor**: Policies conditioned solely on standard 10-dimensional operational observation.
  - **Critic**: Conditioned on concatenated state + 6-dimensional privileged physical observation vector + action $(10 + 6 + 4 = 20\text{-dim})$ to dramatically reduce value estimation variance.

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
