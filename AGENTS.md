# AlphaLIB (BetaBattery) 规范与开发守则 (Engineering Standards & Specifications)

本文档定义 **AlphaLIB (BetaBattery)** 项目的工程开发规范、强类型数据契约、动作与状态空间标准、存储与路径卫生守则、子模块规则体系以及 HPC 集群运行准则。所有开发者与智能体（Agent）必须严格遵守。

---

## 1. 最高优先准则与双文档同步维护规范 (Mandatory Maintenance Protocol)

> [!CRITICAL]
> **双文档同步更新铁律 (Dual-Document Synchronous Maintenance Rule)**:
> 1. **文档分工边界**：
>    - **`AGENTS.md` 作规范**：专职规定系统强类型契约、接口规范、软硬件标准、路径层级、测试准则与开发守则。
>    - **`README.md` 作项目设计**：专职阐述科研使命、电化学机理、算法原理、6-Stage 架构演进、快速上手与端到端运行指南。
> 2. **同步变更执行准则**：
>    - 后续如果项目发生任何架构调整或接口演进（例如：动作空间增删、状态向量扩展、安全屏障判据调整、约束条件变更、子模块新增或重构），**必须首先在 `AGENTS.md` 中以规范条款明确技术规格与契约要求，并同时同步修改 `README.md` 中的设计原理、流程图、公式和示例代码**。
>    - 严禁仅修改代码而不更新规范，严禁只改动单边文档导致规范与设计产生脱节。

---

## 2. 强类型数据契约与接口规范 (`src/lifecycle/contracts.py`)

系统全链路跨阶段（Stage A ~ Stage F）通信必须基于强类型数据契约，严禁传递松散字典或未校验的多维数组。

```mermaid
classDiagram
    direction TB
    class LifecycleState {
        +float soh
        +float resistance_ohm
        +float temperature_k
        +float throughput_ah
        +float lli_pct
        +float lam_ne_pct
        +float lam_pe_pct
        +float soh_trend
        +float resistance_trend
        +float uncertainty_score
        +to_dict() dict
        +to_array() list
        +from_dict(dict) LifecycleState
    }

    class LifecycleAction {
        +float c_rate_1
        +float c_rate_2
        +float c_rate_3
        +to_dict() dict
        +to_array() list
        +from_array(list) LifecycleAction
    }

    class ConstraintCosts {
        +float time_violation
        +float temperature_violation
        +float voltage_violation
        +float plating_violation
    }

    class TransitionRisks {
        +float life_damage
        +float plating_risk
        +float thermal_risk
    }

    class UncertaintyBundle {
        +dict next_state_std
        +dict risk_std
    }

    class SingleChargeOutcome {
        +LifecycleState state
        +LifecycleAction action
        +LifecycleState next_state
        +dict diagnostics
        +TransitionRisks risks
        +ConstraintCosts constraints
    }

    class EpisodeStepSample {
        +LifecycleState state
        +LifecycleAction action
        +LifecycleState next_state
        +ConstraintCosts constraints
        +TransitionRisks risks
        +UncertaintyBundle uncertainty
        +dict labels
    }

    SingleChargeOutcome *-- LifecycleState
    SingleChargeOutcome *-- LifecycleAction
    SingleChargeOutcome *-- ConstraintCosts
    SingleChargeOutcome *-- TransitionRisks

    EpisodeStepSample *-- LifecycleState
    EpisodeStepSample *-- LifecycleAction
    EpisodeStepSample *-- ConstraintCosts
    EpisodeStepSample *-- TransitionRisks
    EpisodeStepSample *-- UncertaintyBundle
```

### 2.1 状态空间规范 (`LifecycleState`, 10-dim)

状态向量必须包含宏观退化量、热工况、累计通量、微观电化学损失量、变化率特征及认知不确定度：
- `soh` (float, %): 标称可用容量比例（1C 放电标定）；
- `resistance_ohm` (float, $\Omega$): 电芯等效内阻；
- `temperature_k` (float, K): 表面/核心平均开尔文温度；
- `throughput_ah` (float, Ah): 累计充放电安时通量；
- `lli_pct` (float, %): 活性锂损失率（Loss of Lithium Inventory）；
- `lam_ne_pct` (float, %): 负极活性材料损失率（Loss of Active Material at Negative Electrode）；
- `lam_pe_pct` (float, %): 正极活性材料损失率（Loss of Active Material at Positive Electrode）；
- `soh_trend` (float): 近期 SOH 变化斜率局部阶差；
- `resistance_trend` (float): 近期内阻增长变化斜率；
- `uncertainty_score` (float): 数字孪生贝叶斯后验认知不确定度评分。

### 2.2 动作空间规范 (`LifecycleAction`, 3-dim)

> [!IMPORTANT]
> **动作空间严格规范**：
> - 充电协议遵循 MSCC 3 阶段恒流充电方式，**动作空间严格为 3 维连续控制量**：
>   $$a_t = [C_1, C_2, C_3]$$
>   - `c_rate_1` (float): 阶段 1 充电倍率（SOC 0% ~ 40%）；
>   - `c_rate_2` (float): 阶段 2 充电倍率（SOC 40% ~ 70%）；
>   - `c_rate_3` (float): 阶段 3 充电倍率（SOC 70% ~ 100% 恒压前）。
> - **截止电流门限不属于动作变量**：恒压截止电流 $I_{\text{cut}}$ 默认为 $0.05\,\text{A}$（由 `configs/constraints_config.json` 的 `i_cut_fixed_a` 指定），为充电协议的固定物理终止门限，严禁并入动作空间向量。

### 2.3 约束与安全屏障指标规范 (`ConstraintCosts`)

全生命周期充放电控制必须实时评估并惩罚四通道物理约束：
1. **时间死线约束 (Time Violation)**：$|t_{\text{charge}} - \tau_{\text{ref}}| \le \tau_{\epsilon}$（例如目标 0.9h，容差 0.08h）；
2. **最高温升极限 (Temperature Violation)**：$T_{\text{max}} \le T_{\text{limit}}$（例如 318.15 K）；
3. **极化端电压安全裕度 (Voltage Violation)**：$V_{\text{proxy}} \le V_{\text{limit}}$（例如 4.20 V）；
4. **析锂过电位安全边界 (Plating Violation)**：$P_{\text{plating}} \le P_{\text{limit}}$（例如 0.20）。

---

## 3. 存储体系、路径规范与代码卫生 (Storage Hierarchy & Path Standards)

项目采用两级存储架构，严格隔离基准输入数据与高通量仿真产物：

```mermaid
flowchart LR
    subgraph Tier1 ["Tier 1: 本地工程数据 (<project_root>/data/)"]
        D_raw["原始数据: data/<dataset>/raw/"]
        D_clean["标准化数据: data/<dataset>/cleaned/<br>• summary.csv<br>• traces.csv"]
        D_raw --> D_clean
    end

    subgraph Tier2 ["Tier 2: 集群高性能共享存储 (/data/lab/simulation/)"]
        S_raw["高通量原始仿真分片:<br>/data/lab/simulation/BetaBattery/<br>• 参数扫描分片<br>• 多节点 ODE/DAE 轨迹 (>5GB)"]
    end

    subgraph LocalRes ["本地结果与临时缓存 (<project_root>/results/ & scratch/)"]
        R_sbi["results/sbi_*/"]
        R_surr["results/surrogate_calibration/"]
        R_trans["results/transition_data/<br>• samples.npz"]
        R_rl["results/rl_training/<br>• checkpoints/<br>• training_history.json"]
        Scratch["scratch/<br>• 进程间通信与探针临时文件"]
    end

    Tier1 -->|"标定与特征读取"| LocalRes
    Tier2 -.->|"探针健康检查通过后写入"| LocalRes
```

### 3.1 路径解析与代码卫生守则

1. **严禁硬编码绝对路径**：
   禁止在 `src/` 代码中硬编码 `/home/zxsun/...` 等环境特异性绝对路径。统一使用 `pathlib.Path` 相对路径动态解析：
   ```python
   from pathlib import Path
   import os

   PROJECT_ROOT = Path(__file__).resolve().parents[2]
   DATA_DIR = Path(os.getenv("BETABATTERY_DATA_DIR", PROJECT_ROOT / "data"))
   RESULTS_DIR = Path(os.getenv("BETABATTERY_RESULTS_DIR", PROJECT_ROOT / "results"))
   CONFIGS_DIR = PROJECT_ROOT / "configs"
   ```
2. **CLI 命令行参数规范**：
   所有可独立运行的 Python 脚本必须提供 `--data-root`、`--config`、`--output-dir` 命令行参数并附带标准默认值。
3. **数据输入与结果输出职责隔离**：
   - `data/` 目录严格为只读基准数据源；
   - `results/` 存放生成的模型权重、标定产物与评估指标；
   - `scratch/` 存放进程间临时文件、IPC 管道文件与探针探测临时文件，严禁污染项目根目录。

### 3.2 规范目录树

```
BetaBattery/
├── AGENTS.md                 # 全局工程与智能体规范文档（本文档）
├── README.md                 # 项目科学背景、设计原理与快速上手指南
├── configs/                  # 状态空间、标定、物理约束及强化学习超参数
├── data/                     # Tier 1 标准化输入数据集
│   ├── Oxford_Kokam/         # Oxford Kokam SLPB 软包电芯数据
│   ├── LG_M50T/              # LG 21700 NMC811/Si-Gr 电芯数据
│   ├── XJTU/                 # 西安交通大学电池衰减数据
│   └── Pouches/              # 高通量软包电芯循环数据
├── docs/                     # 架构建议书、路线图与归档报告
├── logs/                     # 本地脚本运行时日志
├── results/                  # 标定后验、转移模型权重与策略检查点
├── scratch/                  # 临时缓存与预检探针文件
├── scripts/                  # 批处理工具、绘图与离线评估脚本
├── slurm/                    # Slurm 集群批处理脚本 (.sbatch)
├── slurm_logs/               # 集群标准输出与错误日志 (%x-%j.out)
├── src/                      # 核心源码包 (9 个子模块)
└── tests/                    # 自动化单元测试与集成测试套件
```

---

## 4. 子模块规范与子规则索引 (Submodule Specifications)

每个子模块均具备独立的子规则手册，开发时需遵从该模块的局部规范：

| 子模块目录 | 阶段 | 核心职责 | 局部规范文档 |
| :--- | :--- | :--- | :--- |
| **`src/calibration/`** | Stage A | 基于模拟推理 (SBI) 与代理模型反演 9 个电化学退化参数 | [`src/calibration/AGENTS.md`](src/calibration/AGENTS.md) |
| **`src/twin/`** | Stage A | 数字孪生置信状态追踪、后验分布参数化与残差补偿 | [`src/twin/AGENTS.md`](src/twin/AGENTS.md) |
| **`src/degradation/`** | Stage B | PyBaMM DFN 仿真核、OKane2022/2023 求解、RPT 物理特征提取与离线数据工厂 | [`src/degradation/AGENTS.md`](src/degradation/AGENTS.md) |
| **`src/transition_model/`** | Stage C | 概率状态转移代理模型构建、拟合、步进与权重保存加载 | [`src/transition_model/AGENTS.md`](src/transition_model/AGENTS.md) |
| **`src/lifecycle/`** | Stage C/D | 强类型数据契约定义 (`contracts.py`)、模式转换与序列化 | [`src/lifecycle/AGENTS.md`](src/lifecycle/AGENTS.md) |
| **`src/control/`** | Stage D | 物理安全屏障 (`SafetyShield`)、动作投影修正与硬约束探测 | [`src/control/AGENTS.md`](src/control/AGENTS.md) |
| **`src/rl/`** | Stage D | 全生命周期 Gymnasium 环境 (`LifecycleBatteryChargingEnv`) 与非对称 SAC 算法 | [`src/rl/AGENTS.md`](src/rl/AGENTS.md) |
| **`src/rul_prediction/`** | Stage E | 动作条件化重复充电寿命预测头 (`ActionConditionedRULPredictor`) | [`src/rul_prediction/AGENTS.md`](src/rul_prediction/AGENTS.md) |
| **`src/evaluation/`** | Stage F | P2D 物理回放裁判 (`replay.py`)、轨迹误差统计与策略排序检验 | [`src/evaluation/AGENTS.md`](src/evaluation/AGENTS.md) |

---

## 5. HPC 集群运行规范 (`yanli.cluster`)

在 **Yanli HPC Cluster** 上运行作业时，必须严格遵守以下软硬件调度规范：

### 5.1 环境与模块加载标准
- **编译器规范**：必须使用 **`module load gnu9`**（GCC 9.3.0），严禁执行 `module load gcc`；
- **CUDA 规范**：GPU 训练必须加载 **`module load cuda/11.5`**；
- **Python 运行时**：加载 **`module load Miniforge/3`** 并激活环境 `conda activate pp`；
- **PYTHONPATH**：所有批处理作业必须显式指定 `export PYTHONPATH=src`。

### 5.2 共享存储写入前预检与降级协议
在向 Tier 2 存储 `/data/lab/simulation/BetaBattery/` 写入前，代码必须执行三级安全预检：
1. 目录可创建性检测 (`os.makedirs(..., exist_ok=True)`)；
2. 权限探测：写入探针文件 `.write_probe_<pid>.tmp` 并立即删除；
3. 剩余空间检查：剩余容量必须大于 5.0 GB；
4. 任何一项检查不通过，必须自动降级输出至本地 `./results/` 并打印警示日志。

### 5.3 Slurm 标准作业模板

**CPU 批处理数组作业 (`CPUcompute` 分区)**：
```bash
#!/usr/bin/env bash
#SBATCH --job-name=p2d_sim_array
#SBATCH --partition=CPUcompute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --array=0-19%10
#SBATCH --output=slurm_logs/%x-%A_%a.out
#SBATCH --error=slurm_logs/%x-%A_%a.err

mkdir -p slurm_logs
set -euo pipefail

if command -v module &>/dev/null; then
    module purge 2>/dev/null || true
    module load gnu9
    module load Miniforge/3
fi

cd /home/zxsun/BetaBattery
conda activate pp
export PYTHONPATH=src

python src/calibration/run_single_simulation_subproc.py --task-id "${SLURM_ARRAY_TASK_ID}"
```

**GPU 强化学习训练作业 (`GPUcompute` 分区)**：
```bash
#!/usr/bin/env bash
#SBATCH --job-name=rl_sac_train
#SBATCH --partition=GPUcompute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --output=slurm_logs/%x-%j.out
#SBATCH --error=slurm_logs/%x-%j.err

mkdir -p slurm_logs
set -euo pipefail

if command -v module &>/dev/null; then
    module purge 2>/dev/null || true
    module load gnu9
    module load cuda/11.5
    module load Miniforge/3
fi

cd /home/zxsun/BetaBattery
conda activate pp
export PYTHONPATH=src

python src/rl/train_agent.py --config configs/rl_lifecycle_config.json
```

---

## 6. 测试驱动开发 (TDD) 与质量保证规范

1. **测试驱动开发流程**：
   - 严格遵守 **RED -> GREEN -> REFACTOR** 循环；
   - 在为模块添加新特性或修改契约前，先编写或修改自动化测试使其报错（RED），再编写最小可行实现使其通过（GREEN），最后重构消除重复代码并保障代码规范（REFACTOR）。
2. **实证调试原则**：
   - 严禁猜测错误原因或静默吞咽异常；
   - 必须通过完整的堆栈回溯（Traceback）分析根本原因，并在提出修复假设后通过运行测试获得实证验证。
3. **核心验证命令**：
   ```bash
   conda activate pp
   PYTHONPATH=src pytest tests/test_lifecycle_contracts.py \
                        tests/test_lifecycle_env.py \
                        tests/test_transition_model.py \
                        tests/test_surrogate_transition_model.py \
                        tests/test_p2d_data_factory.py \
                        tests/test_twin_posterior.py \
                        tests/test_action_conditioned_rul.py \
                        tests/test_asymmetric_sac.py \
                        tests/test_evaluation_replay.py \
                        tests/test_rl.py tests/test_rul.py -v
   ```
