# AlphaLIB (BetaBattery)

**数字孪生校准与约束强化学习全生命周期快充系统（Digital Twin & Constrained RL Closed-Loop Fast Charging）**

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyBaMM](https://img.shields.io/badge/PyBaMM-DFN-green.svg)](https://pybamm.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

AlphaLIB（原 BetaBattery）旨在解决电化学储能领域的核心科学命题：**能否借助经真实电芯循环老化数据标定的 P2D（Doyle-Fuller-Newman）物理数字孪生，驱动强化学习策略在严格充电时间死线与多重电化学安全边界下实现全生命周期无损快充。**

> [!NOTE]
> **规范与标准查阅指南**：
> 本文档聚焦于**科学原理、系统架构设计、算法设计与交互使用**。关于强类型契约、路径层级、开发标准与 HPC 集群规范，请查阅权威工程守则：[`AGENTS.md`](AGENTS.md)。
> 项目严格遵守**双文档同步维护规范**：后续任何接口或架构改动均在 `AGENTS.md` 中以规范条款描述，并同步更新本文档。

---

## 1. 科学背景与系统闭环设计

### 1.1 为什么需要“数字孪生 + 安全约束强化学习”？

1. **突破传统经验快充瓶颈**：
   - 传统工业界主流的恒流恒压（CC-CV）协议属于静态开环控制，无法感知电芯全寿命衰退过程中的内阻增高与过电位剧变，在电芯中后期极易引发严重析锂甚至热失控；
   - 经典贝叶斯优化快充（如 Attia et al., *Nature* 2020）采用离线闭环试验，但其搜索空间局限于静态策略，无法随电芯当前退化状态进行自适应动态调整。
2. **耦合先进退化模式分析 (Degradation Mode Analysis, DMA)**：
   - 依赖宏观容量衰减曲线拟合参数具有严重的病态反问题多解性。AlphaLIB 遵循退化机理分析规范（Li et al., *Nature Communications* 2025），将容量损失解耦为活性锂损失（LLI）、负极材料损失（$\text{LAM}_{\text{NE}}$）与正极材料损失（$\text{LAM}_{\text{PE}}$），并据此构建数字孪生置信状态；
3. **消除黑盒安全隐患**：
   - 纯数据驱动强化学习由于缺乏物理归纳偏置，容易在探索期下发析锂高危动作。AlphaLIB 引入电化学物理安全屏障（`SafetyShield`）实施前向探测与硬投影，确保动作永远运行在安全裕度之内。

### 1.2 全生命周期六阶段闭环架构 (Stage A ~ Stage F)

系统架构分为六大协同阶段，形成电芯从出厂（BOL 100% SOH）到退役（EOL 80% SOH）的完整研发与闭环控制闭环：

```mermaid
flowchart TD
    %% Styling
    classDef dataTier fill:#f0f9ff,stroke:#0284c7,stroke-width:1.5px,color:#0369a1;
    classDef stageA fill:#fffbeb,stroke:#d97706,stroke-width:1.5px,color:#92400e;
    classDef stageB fill:#faf5ff,stroke:#9333ea,stroke-width:1.5px,color:#6b21a8;
    classDef stageC fill:#f0fdf4,stroke:#16a34a,stroke-width:1.5px,color:#166534;
    classDef stageD fill:#fef2f2,stroke:#dc2626,stroke-width:1.5px,color:#991b1b;
    classDef stageE fill:#fdf2f8,stroke:#db2777,stroke-width:1.5px,color:#9d174d;
    classDef stageF fill:#f8fafc,stroke:#475569,stroke-width:1.5px,color:#334155;

    subgraph DataLayer ["数据底座 Data Layer (data/)"]
        direction TB
        Datasets["多源基准老化数据集<br>• Oxford Kokam (SLPB 软包, 40°C Artemis)<br>• LG M50T (21700 NMC811/Si-Gr, 25/40°C)<br>• XJTU (三元/磷酸铁锂高倍率循环)<br>• Pouches (PA/PB/PC/PD 高通量电池组)"]:::dataTier
        Standardized["标准化诊断与时序特征<br>• summary.csv (SOH, LLI, LAM, R_int)<br>• traces.csv (V, I, T, Time, Step)"]:::dataTier
        Datasets --> Standardized
    end

    subgraph StageA ["Stage A: 数字孪生贝叶斯标定与置信状态 (src/calibration, src/twin)"]
        direction TB
        CalibSBI["参数反演引擎 (sbi_engine.py)<br>• 神经后验估计 (NPE / SNPE)<br>• 标定 9 项物理退化机理超参数 θ"]:::stageA
        BeliefState["数字孪生置信状态 (posterior.py)<br>• 高斯分布 p(θ|D) 与协方差 Σ_θ<br>• 认知不确定度评估 (Uncertainty Score)<br>• 仿真-实测残差动态补偿模型 Δy(t)"]:::stageA
        CalibSBI -->|"后验参数"| BeliefState
    end

    subgraph StageB ["Stage B: 高保真 P2D 退化仿真与数据工厂 (src/degradation)"]
        direction TB
        PyBaMM["P2D 物理求解核 (simulator.py)<br>• PyBaMM DFN + OKane2022/2023 模型<br>• 耦合 SEI 增长、析锂剥离与颗粒开裂<br>• RPT 物理特征无损提取 (rpt_features.py)"]:::stageB
        DataFactory["离线状态转移数据工厂 (data_factory.py)<br>• MSCC+CV 协议大规模生命周期仿真<br>• 输出高密度转移数据集 (samples.npz)"]:::stageB
        PyBaMM --> DataFactory
    end

    subgraph StageC ["Stage C: 快速状态转移代理模型 (src/transition_model)"]
        direction TB
        Surrogate["概率状态转移代理模型 (model.py)<br>• 10维置信状态 b_t + 3维动作 a_t<br>• 毫秒级输出: 下一状态 b_t+1、耗时、物理风险与方差 σ<br>• TransitionMLP 配合物理保底解析模型"]:::stageC
    end

    subgraph StageE ["Stage E: 动作条件化寿命预测 (src/rul_prediction)"]
        direction TB
        RULHead["重复充电寿命预测头 (models.py)<br>• ActionConditionedRULPredictor (GPR / RF)<br>• 估计在状态 b_t 下持续采用协议 a_t 的剩余寿命 RUL"]:::stageE
    end

    subgraph StageD ["Stage D: 安全约束强化学习与控制屏障 (src/rl, src/control)"]
        direction TB
        RLAgent["非对称强化学习智能体 (src/rl/agent.py)<br>• Asymmetric SAC-Lagrangian<br>• Actor: 基于 10 维可观测状态输出 3 维充电倍率<br>• Critic: 接收宏观状态 + 6 维微观特权信息加速收敛<br>• 拉格朗日自适应对偶乘子 λ 平衡性能与约束"]:::stageD
        SafetyShield["物理与时间安全屏障 (src/control/safety.py)<br>• 硬时间死线: |t_charge - τ_ref| ≤ ε<br>• 电化学安全边界: T ≤ T_max, V ≤ V_max, 析锂风险 ≤ 0.2<br>• 前向虚拟探测与梯度/二分收缩动作投影"]:::stageD
        RLEnv["全生命周期 Gymnasium CMDP 环境 (src/rl/env.py)<br>• LifecycleBatteryChargingEnv (BOL 100% -> EOL 80%)<br>• 状态: 10维 LifecycleState<br>• 动作: 3维连续倍率 [C1, C2, C3]<br>• 即时奖励: 物理微观损伤 r_t = -d_life"]:::stageD

        RLAgent -->|"提议动作 a_raw"| SafetyShield
        SafetyShield -->|"安全投影动作 a_safe"| RLEnv
        RLEnv -->|"状态转移、约束代价与奖励"| RLAgent
    end

    subgraph StageF ["Stage F: P2D 仿真回放与策略验证裁判 (src/evaluation)"]
        direction TB
        Referee["P2D 回放裁判系统 (replay.py)<br>• 真实物理全量求解回放 (Ground-Truth Replay)<br>• 轨迹保真度检验: RMSE, MAE, 累积漂移 Bias<br>• 策略排序保序度: Spearman 秩相关系数 ρ & Top-1 一致性"]:::stageF
    end

    %% 跨阶段数据流与因果反馈
    Standardized -->|"提供实验标定靶标"| CalibSBI
    Standardized -->|"提供退化历史基准"| RULHead
    BeliefState -->|"参数先验扰动采样"| PyBaMM
    BeliefState -->|"注入认知不确定度"| RLEnv
    DataFactory -->|"训练转移代理模型"| Surrogate
    DataFactory -->|"预热经验回放池"| RLEnv
    Surrogate -->|"动力学步进"| RLEnv
    Surrogate -->|"前向虚拟预演"| SafetyShield
    RULHead -.->|"长期价值辅助引导"| RLAgent
    RLEnv -->|"评估策略轨迹"| Referee
    PyBaMM -->|"物理基准轨迹"| Referee
    Referee -.->|"回放误差反馈更新孪生残差模型"| BeliefState
```

---

## 2. 核心协议与动作/状态空间设计

### 2.1 MSCC 快充协议与动作空间设计

系统充电协议采用多阶段恒流加恒压（Multi-Stage Constant Current with Constant Voltage, MSCC-CV）拓扑：
- **阶段划分**：
  1. 第一恒流阶段（CC1）：SOC 0% ~ 40%
  2. 第二恒流阶段（CC2）：SOC 40% ~ 70%
  3. 第三恒流阶段（CC3）：SOC 70% ~ 100% 恒压前
  4. 恒压保持阶段（CV）：维持上限截止电压 $V_{\text{upper}}$ 直至电流衰减至固定截止电流 $I_{\text{cut}}$
- **动作向量设计（3 维连续控制量）**：
  $$a_t = [C_1, C_2, C_3] \in \mathbb{R}^3$$
  动作空间仅对三个阶段的恒流充电倍率进行实时决策与优化。
- **截止电流门限说明**：
  恒压截止电流 $I_{\text{cut}} = 0.05\,\text{A}$ 为实验协议固定的物理终止判据，**不属于动作空间变量**，从而避免动作维度冗余并保障不同策略在循环终止条件上的一致性。

### 2.2 状态空间设计 (`LifecycleState`, 10-dim)

为使强化学习智能体全面感知电芯退化，观测向量囊括宏观指标、工况热学、微观机理退化与不确定度：
$$s_t = [\text{SOH}, R_{\text{int}}, T, \text{Throughput}, \text{LLI}, \text{LAM}_{\text{NE}}, \text{LAM}_{\text{PE}}, \nabla\text{SOH}, \nabla R_{\text{int}}, \sigma_{\text{uncertainty}}]$$

### 2.3 多目标硬死线与电化学物理约束

1. **硬时间死线**：
   $|t_{\text{charge}} - \tau_{\text{ref}}| \le \tau_{\epsilon}$（如目标时长 0.9 小时，死线容差 0.08 小时）；
2. **最高温升安全阈值**：
   $T_{\text{max}} \le 318.15\,\text{K}$（45°C）；
3. **极化端电压安全裕度**：
   $V_{\text{proxy}} \le 4.20\,\text{V}$；
4. **负极析锂过电位安全边界**：
   $P_{\text{plating}} \le 0.20$。

### 2.4 物理损伤即时奖励函数

奖励函数不采用任意经验加权，而是直接反映物理退化造成的实际容量衰减与内阻增长：
$$r_t = - d_{\text{life}}(t) = - \left( \Delta\text{SOH}_t + \kappa_R \Delta R_{\text{int}, t} \right)$$
约束违反则通过 `ConstraintCosts` 进行四通道独立度量，由非对称拉格朗日乘子自适应优化。

---

## 3. 六大核心阶段深度解析

### 3.1 Stage A: 数字孪生贝叶斯标定 (SBI Engine & Posterior Tracking)
- **9 项核心电化学退化参数**：覆盖 SEI 溶剂扩散率、摩尔体积、负极/正极颗粒开裂机械退化速率、析锂交换电流密度及活化能；
- **模拟推断方法**：采用基于深度学习的序列神经后验估计（Sequential Neural Posterior Estimation, SNPE），直接从电芯历史诊断数据 $D$ 反演参数后验分布 $p(\theta \mid D)$；
- **数字孪生残差补偿**：通过高斯过程跟踪物理模型与实测特征之间的系统性漂移 $\Delta y(t)$，实时输出认知不确定度 $\sigma_{\text{uncertainty}}$。

### 3.2 Stage B: 高保真 P2D 仿真底座与数据工厂
- **Doyle-Fuller-Newman (DFN) 耦合退化模型**：采用 PyBaMM 结合 OKane2022/2023 退化机理，求解固液相扩散、电荷转移与副反应动力学刚性微分-代数方程组（DAE）；
- **数据工厂**：通过无近似物理仿真批量生成全生命周期状态转移数据集（包含状态、动作、下一状态、耗时、析锂风险与温升诊断），为后续代理模型提供高质量离线训练基准。

### 3.3 Stage C: 快速状态转移代理模型 (Probabilistic Transition Surrogate)
- **毫秒级推理速度**：PyBaMM 单圈仿真需数秒至数十秒，无法支持数百万步的 RL 探索。代理模型基于多层感知机（MLP）结合物理下界解析方程，将推理延迟降至毫秒级；
- **概率输出机制**：不仅预测均值状态 $[b_{t+1}, t_{\text{charge}}, \text{risks}]$，同时输出预测方差 $\sigma$，为安全屏障提供悲观探索依据。

### 3.4 Stage D: 非对称 SAC-Lagrangian 与安全控制屏障
- **非对称 Critic 设计**：Actor 仅基于 10 维可观测宏观状态 $b_t$ 输出动作；Critic 在训练时接收宏观状态与孪生特权信息（高保真微观变量），显著加速值函数学习；
- **自适应拉格朗日乘子**：对偶变量 $\lambda$ 通过约束超出程度动态上升，在保证不超时、不析锂、不超温的前提下最大化长期电池寿命；
- **安全屏障动作投影 (`SafetyShield`)**：在动作真正下发前，以二分/梯度收缩法在代理模型中进行前向多步拟实预演，动态将高危倍率平滑投影至安全凸集内。

### 3.5 Stage E: 动作条件化寿命预测 (Action-Conditioned RUL Forecaster)
- 构建 `ActionConditionedRULPredictor`，在任意健康度 $b_t$ 下输入拟长期保持的 MSCC 充电协议 $a$，前向估计达到 80% SOH 时的剩余循环寿命与置信区间，为策略提供长期宏观价值指导。

### 3.6 Stage F: P2D 物理回放裁判与策略排序 (Replay Referee)
- **物理金标回放检验**：在无任何简化的 PyBaMM DFN 求解器中全量重放 RL 策略生成的充放电轨迹，检验真实与预测轨迹的 RMSE、MAE 与累积漂移 Bias；
- **策略保序度评估**：计算候选策略在代理模型与高保真物理仿真器中排名的 Spearman 秩相关系数 $\rho$，确保策略择优的物理可信度。

---

## 4. 快速上手与交互体验

### 4.1 环境准备

推荐激活 Conda 环境 `pp`，并将 `src` 加入 Python 搜索路径：

```bash
conda activate pp
export PYTHONPATH=src
```

### 4.2 运行核心测试套件

执行端到端 MVP 单元与集成测试：

```bash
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

### 4.3 端到端 Python 交互示例

以下代码展示如何在 Python 中初始化全生命周期快充环境，提议 3 维 MSCC 动作，触发物理安全屏障投影，并完成单步退化状态转移：

```python
import numpy as np
from rl.env import LifecycleBatteryChargingEnv

# 1. 实例化全生命周期 Gymnasium CMDP 环境 (BOL 100% -> EOL 80%)
env = LifecycleBatteryChargingEnv("configs/rl_lifecycle_config.json")
obs, info = env.reset()

print("电芯初始状态 (10维 LifecycleState):")
print(f"  SOH: {obs[0]:.2f}%, 内阻: {obs[1]:.4f} Ω, 温度: {obs[2]:.2f} K")

# 2. 提议一个 3 阶段 MSCC 充电动作 a_t = [C1, C2, C3]
# 阶段1 (0-40%): 1.8C, 阶段2 (40-70%): 1.2C, 阶段3 (70-100%): 0.6C
action_proposed = np.array([1.8, 1.2, 0.6], dtype=np.float32)

# 3. 环境步进：内部 SafetyShield 自动执行前向探测与物理约束修正
next_obs, reward, terminated, truncated, step_info = env.step(action_proposed)

print("\n执行结果:")
print(f"  即时奖励 (负物理退化损失): {reward:.4f}")
print(f"  屏障修正后的安全动作: {step_info['safe_action']}")
print(f"  步进后电芯健康状态 SOH: {next_obs[0]:.2f}%")
print(f"  四通道约束违反情况: {step_info['constraints']}")
```

---

## 5. 参考文献与学术支撑

1. **快充优化范式**：  
   Attia, P. M. et al. *"Closed-loop optimization of fast-charging protocols for batteries with machine learning"*, ***Nature*** 578, 397–402 (2020). DOI: [`10.1038/s41586-020-1994-5`](https://doi.org/10.1038/s41586-020-1994-5).
2. **退化机理模式分析 (DMA)**：  
   Li, R., Kirkaldy, N. D., Oehler, F. F., Marinescu, M., Offer, G. J., O’Kane, S. E. J. *"The importance of degradation mode analysis in parameterising lifetime prediction models of lithium-ion battery degradation"*, ***Nature Communications***, 16, 2910 (2025). DOI: [`10.1038/s41467-025-57968-3`](https://doi.org/10.1038/s41467-025-57968-3).
3. **P2D 物理模型生态**：  
   Sulzer, V. et al. *"Python Battery Mathematical Modelling (PyBaMM)"*, ***Journal of Open Research Software***, 9(1), 14 (2021). DOI: [`10.5334/jors.309`](https://doi.org/10.5334/jors.309).

---

## 6. 开源许可证

本项目核心代码采用 [MIT License](LICENSE) 开源。
电化学物理仿真部分基于 [PyBaMM](https://github.com/pybamm-team/PyBaMM) 开源生态开发。
