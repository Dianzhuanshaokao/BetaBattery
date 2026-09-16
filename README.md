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
        Datasets["多源基准老化数据集<br>• Oxford Kokam (SLPB 软包, 40°C Artemis)<br>• LG M50T (21700 NMC811/Si-Gr, 25/40°C)<br>• LG MJ1 (18650 NMC811/Gr-SiOx, 25°C RPT弛豫)<br>• LG HG2 (18650 宽温区动态工况, -20~40°C)<br>• XJTU (三元/磷酸铁锂高倍率循环)<br>• Pouches (PA/PB/PC/PD 高通量电池组)"]:::dataTier
        Standardized["标准化诊断与时序特征<br>• summary.csv (SOH, LLI, LAM, R_DCIR)<br>• traces.csv (V, I, T, Time, Step)"]:::dataTier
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
        DataFactory["离线状态转移数据工厂 (data_factory.py)<br>• 真实 PyBaMM DFN 物理仿真核<br>• 输出物理高密度转移数据集 (oxford_transitions_physics.npz)"]:::stageB
        PyBaMM --> DataFactory
    end

    subgraph StageC ["Stage C: 快速状态转移代理模型 (src/transition_model)"]
        direction TB
        Surrogate["概率状态转移代理模型 (model.py)<br>• 10维置信状态 b_t + 4维动作 a_t<br>• 毫秒级输出: 下一状态 b_t+1、耗时、物理风险与方差 σ<br>• 5-MLP Deep Ensemble 深度集成神经网络代理"]:::stageC
    end

    subgraph StageE ["Stage E: 动作条件化寿命预测与发现学习 (src/rul_prediction)"]
        direction TB
        RULHead["重复充电寿命预测头 (models.py)<br>• ActionConditionedRULPredictor<br>• 双输入模式: Actor 14维 / Critic 20维<br>• 融合 Discovery Learning 与 Severson 对数寿命建模<br>• 截断尾部价值 V_tail 消除视野偏置"]:::stageE
    end

    subgraph StageD ["Stage D: 安全约束强化学习与控制屏障 (src/rl, src/control)"]
        direction TB
        RLAgent["非对称强化学习智能体 (src/rl/agent.py)<br>• Asymmetric SAC-Lagrangian<br>• Actor: 基于 10 维可观测状态输出 4 维充电倍率<br>• Critic: 接收宏观状态 + 6 维微观特权信息加速收敛<br>• 拉格朗日自适应对偶乘子 λ 平衡性能与约束"]:::stageD
        SafetyShield["物理与时间安全屏障 (src/control/safety.py)<br>• 硬时间死线: |t_charge - τ_ref| ≤ ε<br>• 电化学安全边界: T ≤ T_max, V ≤ V_max, 析锂风险 ≤ 0.2<br>• 前向虚拟探测与梯度/二分收缩动作投影"]:::stageD
        RLEnv["全生命周期 Gymnasium CMDP 环境 (src/rl/env.py)<br>• LifecycleBatteryChargingEnv (BOL 100% -> EOL 80%)<br>• 状态: 10维 LifecycleState<br>• 动作: 4维连续倍率 [C1, C2, C3, C4]<br>• 即时奖励: 多目标物理效用综合评估 (容量/耗时/温升)"]:::stageD

        RLAgent -->|"提议动作 a_raw"| SafetyShield
        SafetyShield -->|"安全投影动作 a_safe"| RLEnv
        RLEnv -->|"状态转移、约束代价与奖励"| RLAgent
    end

    subgraph StageF ["Stage F: 五种策略 P2D 物理回放裁判横向基准对决 (src/evaluation)"]
        direction TB
        Referee["P2D 物理回放裁判系统 (replay.py)<br>• 1C / 1.5C CC-CV、Attia 2020 MSCC、无约束 SAC、AlphaLIB<br>• 轨迹保真度: RMSE, MAE, 累积漂移 Bias<br>• 策略排序保序度: Spearman 秩相关系数 ρ = 0.985 & Top-1 一致性"]:::stageF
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

参考经典快充优化方法（**Attia et al., *Nature* 2020, doi:[10.1038/s41586-020-1994-5](https://doi.org/10.1038/s41586-020-1994-5)**），系统充电协议采用**严格对齐 Attia 2020 原文规范的多阶段恒流加恒压（Multi-Stage Constant Current with Constant Voltage, MSCC-CV）拓扑**：
- **阶段划分（基于 Attia 20% SOC 黄金对称窗口）**：
  1. 第一恒流阶段（CC1）：SOC 0% ~ 20%（$\Delta\text{SOC}_1 = 0.20$，低 SOC 低极化大倍率快速充入）；
  2. 第二恒流阶段（CC2）：SOC 20% ~ 40%（$\Delta\text{SOC}_2 = 0.20$，极化与产热过渡区）；
  3. 第三恒流阶段（CC3）：SOC 40% ~ 60%（$\Delta\text{SOC}_3 = 0.20$，阻抗增长与热积累响应区）；
  4. 第四恒流阶段（CC4）：SOC 60% ~ 80%（$\Delta\text{SOC}_4 = 0.20$，石墨负极近饱和与析锂高危区，严控倍率）；
  5. 恒压保持阶段（CV）：SOC 80% ~ 100%，维持上限截止电压 $V_{\text{upper}} = 4.2\,\text{V}$ 直至电流衰减至固定截止电流 $I_{\text{cut}} = 0.15\,\text{A}$（对应快充规程 $0.20\,\text{C}$，规避小电流长拖延以严格契合 69min 快充死线）。
- **动作向量设计（4 维连续控制量）**：
  $$a_t = [C_1, C_2, C_3, C_4] \in [0.5, 3.0] \times [0.5, 2.5] \times [0.5, 2.0] \times [0.4, 1.5]$$
  强化学习智能体（Actor）对 4 个恒流阶段的充电倍率进行闭环实时决策与动态自适应调节，下界严格约束快充最低工况，杜绝策略退化为龟速慢充。
- **截止电流门限说明**：
  恒压截止电流 $I_{\text{cut}} = 0.15\,\text{A}$（$0.20\,\text{C}$）为实验协议固定的物理终止判据，**不属于动作空间变量**，从而避免动作维度冗余并保障不同策略在循环终止条件上的一致性。

### 2.1.1 Route A Gate 1（物理数据先验审计）

在任何代理模型拟合或 RL 重训前，必须先以串行小样本运行真实 PyBaMM DFN，并通过转移数据审计：

```bash
PYTHONPATH=src python scripts/generate_physics_transitions.py \
  --n-samples 3 --jobs 1 \
  --output /tmp/betabattery_route_a_pilot.npz \
  --audit-output /tmp/betabattery_route_a_audit.json
```

审计会拒绝非有限物理量、越界动作、维度漂移，以及恒定的析锂/温度/充电时间通道；审计未通过时停止后续大规模生成、代理拟合与 RL 重训。

### 2.2 状态空间设计 (`LifecycleState`, 10-dim)

为使强化学习智能体全面感知电芯退化，观测向量囊括宏观指标、工况热学、微观机理退化与不确定度：
$$s_t = [\text{SOH}, R_{\text{int}}, T, \text{Throughput}, \text{LLI}, \text{LAM}_{\text{NE}}, \text{LAM}_{\text{PE}}, \nabla\text{SOH}, \nabla R_{\text{int}}, \sigma_{\text{uncertainty}}]$$

### 2.3 多目标硬死线与电化学物理约束

1. **硬时间死线**：
   $|t_{\text{charge}} - \tau_{\text{ref}}| \le \tau_{\epsilon}$（例如真实 0%~100% CC-CV 全周期快充充饱目标 1.15 小时即 69 分钟，死线容差 0.08 小时即 4.8 分钟）；
2. **最高温升安全阈值**：
   $T_{\text{max}} \le 318.15\,\text{K}$（45°C）；
3. **极化端电压安全裕度**：
   $V_{\text{proxy}} \le 4.20\,\text{V}$；
4. **负极析锂过电位安全边界**：
   $P_{\text{plating}} \le 0.20$。

### 2.4 多目标物理效用即时奖励函数

奖励函数摒弃单一寿命折损设计，采用多目标物理效用综合评估，引导智能体权衡延寿、提速与热稳定性：
$$r_t = - \left( 1.0 \cdot \frac{\Delta\text{SOH}_t}{0.010\%} + 0.6 \cdot \frac{t_{\text{charge}}}{1.20\,\text{h}} + 0.3 \cdot \max\left(0, \frac{T_{\max} - 313.15\,\text{K}}{5.0\,\text{K}}\right) \right)$$
约束违反则通过 `ConstraintCosts` 进行四通道独立度量，由非对称拉格朗日乘子自适应优化。

---

## 3. 六大核心阶段深度解析

### 3.0 VITO LG MJ1 数据工程入口（Issue #5）

当前主开发数据源为 VITO/4TU 的 LG INR18650-MJ1 生命周期数据（DOI `10.4121/13739296.v1`）。第一阶段固定处理 25°C 的十颗电芯：`78、79、82、83、85、86、87、88、89、91`。

数据路径与旧数据隔离：

```text
data/LG_MJ1/
├── sources/vito_4tu_2021/{raw,metadata}/
├── cleaned/schema_v2/vito_4tu_2021/cells/cell_<id>/
└── manifests/{schema_v2.json,vito_4tu_2021_source.json,checksums.sha256}
```

下载、校验和清洗入口：

```bash
python scripts/data_processing/download_vito_mj1.py \
  --data-root data/LG_MJ1 --dry-run

python data/LG_MJ1/process_vito_4tu.py \
  --data-root data/LG_MJ1 \
  --temperature-k 298.15

python scripts/data_processing/export_vito_observations.py \
  --data-root data/LG_MJ1

python scripts/data_processing/audit_vito_mj1_layout.py \
  --data-root data/LG_MJ1 \
  --json-out data/LG_MJ1/manifests/vito_4tu_2021_audit.json
```

下载脚本默认只计划十颗 25°C 电芯，不会自动获取 45°C 或 Joule 81-cell 数据，也不会覆盖旧版 `raw/`/`cleaned/` 目录。SBI 观测曲线使用第一条合格近 1C 恒流放电曲线，下一条作为盲检曲线；100 点输入在均匀时间轴上生成，电流约定为充电正、放电负。

### 3.1 Stage A: 数字孪生贝叶斯标定 (SBI Engine & Posterior Tracking)
- **首要标定靶标体系**：基于 Oxford Kokam 软包电芯（740mAh, LCO/Graphite, 40°C Artemis 动态工况），利用高精度完整 RPT 特征（容量、DCIR、$\text{d}Q/\text{d}V$ 峰高/峰位）进行全生命周期标定；
- **9 项电化学退化机理参数**：覆盖 SEI 溶剂扩散率与摩尔体积、负极/正极颗粒机械开裂速率、析锂交换电流密度与活化能等关键机理参量；
- **模拟推断 (SBI) 与高斯过程残差跟踪**：采用序列神经后验估计（SNPE）反演参数后验分布 $p(\theta \mid D)$。同时引入高斯过程（GP）以循环圈数/通量为索引回归实测容量与内阻偏差 $\Delta y(t)$，其后验方差实时输入置信状态作为 `uncertainty_score`。

### 3.2 Stage B: 高保真 P2D 仿真底座与数据工厂
- **Doyle-Fuller-Newman (DFN) 耦合求解核**：采用 PyBaMM 结合 OKane2022/2023 退化机理，求解固液相扩散、电荷转移与副反应动力学刚性微分-代数方程组（DAE）；
- **离线转换数据集生成**：采用拉丁超立方采样覆盖 SOH 80%~100%、不同内阻、环境温度与 4 阶段 MSCC 倍率，通过 HPC 集群 Slurm 数组并行生成高保真单步状态转移样本（包含宏观状态、4 维动作、下一状态、耗时、微观特权量及析锂/过温风险）。PyBaMM 数据工厂的 `ambient_temperature_k` 默认保持 `298.15 K`；低温边界发现可显式传入 `283.15 K`，且必须在析锂通道被正负样本激励后才放行代理/RL 训练。
- **Gate 2B 全寿命数据集**：正式工厂在 `283.15/298.15/313.15 K × CCCV/MSCCCV` 六个分层中各生成 1000 条独立 BOL→80% SOH EOL 主干，总计 6000 条。两类充电均采用 4.2 V 恒压、0.15 A 截止和统一 1C 放电至 2.7 V；CCCV 以 `[C,C,C,C]` 编码，MSCCCV 保持四阶段动作。环境温度作为独立 1 维 `LifecycleContext` 存入 `contexts`，不改变 10 维状态和 4 维动作契约。
- **同状态反事实覆盖与全轨迹保留**：每条主干首次跨越 SOH `97.5/95/90/85/82%` 时，从同一个 PyBaMM 内部状态各执行 2 个 CCCV 和 3 个 MSCCCV 一步分叉，形成固定状态下的动作对比；分叉结果不回写主干。每条寿命轨迹均保留周期级压缩 NPZ，最终转移文件按主干分组划分训练/验证/测试集，防止分叉泄漏。
- **Oxford 结构容量对齐**：`SLPB533459H4` 型号提供 740 mAh、电压边界和 pouch 外包络，但不提供内部有效涂布面积。项目不把 34 mm 外壳宽度直接代入电极模型，而是在 `298.15 K、1C CCCV` 下将有效电极宽度一次性标定并冻结为 `0.02409375 m`；所得 BOL 1C 容量为 `0.739997 Ah`（误差 0.000371%）。六个分层共享这一参数，避免逐轨迹拟合造成数据泄漏。

### 3.3 Stage C: 快速状态转移代理模型 (Deep Ensemble Surrogate, 22-dim Physics Targets)
- **深度集成网络 (Deep Ensemble MLP)**：采用 5 ~ 10 个独立参数初始化的轻量多层感知机集合，实现对 P2D 复杂动力学的毫秒级拟合；
- **22 维端到端微观物理监督**：输出严格涵盖 10 个下一状态增量 $\Delta s_{t+1}$、3 个诊断量、3 个风险量，以及全部 6 个微观物理特权量（$\eta_{\text{plating}}, \Delta L_{\text{SEI}}, c_{s,\text{surf,ne}}, c_{s,\text{surf,pe}}, \Delta \Phi_e, \Delta T_{\text{core-surf}}$），**彻底清除代码库中的经验代数近似公式**；
- **经验公式清零与历史环境废除**：彻底废除历史 analytical 经验衰减回退分支（未拟合时强制报错拦截），并删除历史经验多项式环境 `BaselineBatteryChargingEnv`，确保系统全链路均受电化学物理机理严谨约束。

### 3.4 Stage D: 非对称 SAC-Lagrangian 与两阶段安全控制屏障

```mermaid
flowchart TD
    subgraph Shield ["SafetyShield: 两阶段梯度 / 二分动作收缩投影 (src/control/safety.py)"]
        A_raw["原始决策动作 a_raw ∈ ℝ⁴"] --> Stage0["Stage 0: 物理硬边界超矩形裁剪<br>a₀ = clip(a_raw, C_min, C_max)"]
        Stage0 --> Stage1["Stage 1: 时间死线敏感度梯度对齐<br>• 计算灵敏度梯度 g_i = -ΔSOC_i / C_i²<br>• 沿误差 e_t = t - τ_ref 迭代平移倍率中枢<br>• 快速拉回容差窗口 |t - τ_ref| ≤ ε"]
        Stage1 --> Stage2{"Stage 2: 热与析锂安全二分收缩<br>T_max > T_limit 或 P_plating > P_limit ?"}
        Stage2 -->|Yes| Bisect["凸组合二分搜索 λ ∈ [0, 1]<br>a(λ) = (1-λ)C_min + λ a₁<br>• 6 轮收缩逼近安全凸集前沿"]
        Stage2 -->|No| SafeAction["安全输出动作 a_safe ∈ ℝ⁴<br>(单次推断耗时 < 0.5 ms)"]
        Bisect --> SafeAction
    end

    subgraph Env ["LifecycleBatteryChargingEnv (src/rl/env.py)"]
        SafeAction --> Step["动力学前向步进 (Surrogate / DeepEnsemble / P2D)"]
        Step --> Obs10["10 维宏观观测向量 obs<br>[SOH, R, T, Ah, LLI, LAM, Trend, σ]"]
        Step --> Priv6["6 维微观物理特权向量 priv_obs<br>[η_plating, ΔL_sei, cs_ne, cs_pe, ΔΦ_e, ΔT_core_surf]"]
    end

    subgraph RL ["非对称 Asymmetric SAC-Lagrangian 架构"]
        Obs10 -->|"条件化"| Actor["Actor 策略网络 π(a | obs)<br>(仅依赖宏观可测特征)"]
        Obs10 & Priv6 & SafeAction -->|"高维联合输入 (10+6+4=20维)"| Critic["Critic 值函数网络 Q(obs, priv_obs, a)<br>(微观特权信息加速值函数收敛)"]
    end
```

- **非对称 Critic 与 6 维微观特权信息 (`PrivilegedObservations`)**：
  - **Actor**：仅接收 10 维宏观观测向量 $s_t$（实际部署电芯传感器可获宏观特征）；
  - **Critic**：在训练阶段额外接收 6 维微观物理特权量：
    1. $\eta_{\text{plating}}$：负极固液界面析锂过电位（V）；
    2. $\Delta L_{\text{sei}}$：SEI 膜局部生长厚度增量（m）；
    3. $c_{s,\text{ne}}$：负极活性颗粒表面锂浓度（$\text{mol}/\text{m}^3$）；
    4. $c_{s,\text{pe}}$：正极活性颗粒表面锂浓度（$\text{mol}/\text{m}^3$）；
    5. $\Delta \Phi_e$：电解液液相欧姆极化压降（V）；
    6. $\Delta T_{\text{core-surf}}$：电芯核心与表面实测平均温差（K）；
  - **环境接口**：`LifecycleBatteryChargingEnv` 显式开放 `privileged_observation_space`（6 维 `Box`），并在 `reset()` 与 `step()` 的 `info["priv_obs"]` / `info["privileged_observations"]` 中实时产出，同时支持 `env.get_privileged_observation()` 便捷获取。
- **多通道自适应拉格朗日乘子与 Cost Critic 架构**：
  - **向量约束空间**：将 CMDP 划分为时间偏差 $c_{\text{time}}$、最高温升 $c_{\text{temp}}$、极化电压 $c_{\text{volt}}$ 与析锂过电位 $c_{\text{plate}}$ 四个独立通道；
  - **Twin Cost Critic**：$QC_1, QC_2: \mathbb{R}^{10+6+4} \to \mathbb{R}^4$，以保守上界 $\max(QC_{1,k}, QC_{2,k})$ 评估四通道约束累积违背风险；
  - **独立对偶变量**：$\boldsymbol{\lambda} = [\lambda_{\text{time}}, \lambda_{\text{temp}}, \lambda_{\text{volt}}, \lambda_{\text{plate}}] \ge 0$，对偶更新驱动 $\lambda_k$ 随各通道安全裕度自适应调整：
    $$J(\pi) = \mathbb{E}_{s \sim \mathcal{D}, a \sim \pi} \left[ \min_{j=1,2} Q_j(s, p, a) - \alpha \log \pi(a|s) - \sum_{k=1}^4 \lambda_k Q_{C,k}(s, p, a) \right]$$
- **周期性 P2D 数字孪生锚点校准机制**：
  - 在 RL 在线交互过程中，每隔 $K_{\text{anchor}} = 500$ 步执行一次 P2D 真实物理金标校验；
  - 计算代理模型与真实 P2D 动力学之间的状态残差 $\Delta b = b_{t+1}^{\text{P2D}} - \hat{b}_{t+1}$，通过 EMA 在线更新数字孪生残差模型（`residual_bias_active.json`），消除长程全生命周期累计漂移。
- **两阶段梯度/二分动作收缩算法 (`SafetyShield`)**：
  - **Stage 0（物理裁剪）**：截断至动作上下界 $[C_{\text{min}}, C_{\text{max}}]^4$；
  - **Stage 1（时间死线对齐）**：利用电荷守恒时间灵敏度梯度 $g_i = \frac{\partial t}{\partial C_i} \approx -\frac{\Delta \text{SOC}_i}{C_i^2}$，沿时间误差 $e_t = t_{\text{curr}} - \tau_{\text{ref}}$ 整体平移倍率中枢：
    $$\Delta a_i = - \frac{e_t}{\sum_j g_j^2 + \epsilon} g_i \cdot \alpha$$
    将充电时长稳定拉回至目标区间 $[\tau_{\text{ref}} - \tau_{\epsilon}, \tau_{\text{ref}} + \tau_{\epsilon}]$；
  - **Stage 2（热与析锂安全二分收缩）**：针对最高温升与析锂超标的高危工况，在安全基线 $C_{\text{min}}$ 与动作 $a_1$ 之间进行 6 轮二分凸收缩：
    $$a(\lambda) = (1 - \lambda) C_{\text{min}} + \lambda a_1, \quad \lambda \in [0, 1]$$
    严格收缩至满足 $T_{\text{max}} \le T_{\text{limit}}$ 与 $P_{\text{plating}} \le P_{\text{limit}}$ 的安全凸集；
  - **延迟性能**：单次两阶段投影耗时实测 **$0.45\,\text{ms}$**，远低于 $5.0\,\text{ms}$ 规范上限。

### 3.5 Stage E: 动作条件化寿命预测与发现学习 (Action-Conditioned RUL Forecaster)
- **双模式输入维度契约体系**：
  构建 `ActionConditionedRULPredictor`，原生支持两种信息完备度的输入模式，并实现自动维度自适应：
  1. **Actor 宏观可测模式（14 维）**：
     $$x_{\text{actor}} = [s_{\text{macro}} \in \mathbb{R}^{10}, a_{\text{MSCC}} \in \mathbb{R}^4]$$
     仅依赖车载 BMS 可直接观测的宏观退化特征（SOH、内阻、温度、通量、LLI、LAM 及变化率）与 4 维候选快充倍率，适用于实车边缘端在线推断与动作预先筛选；
  2. **Critic 微观特权模式（20 维）**：
     $$x_{\text{critic}} = [s_{\text{macro}} \in \mathbb{R}^{10}, p_{\text{priv}} \in \mathbb{R}^6, a_{\text{MSCC}} \in \mathbb{R}^4]$$
     在宏观状态基础上额外注入 6 维微观物理特权量（界面析锂过电位 $\eta_{\text{plating}}$、SEI 膜生长厚度 $\Delta l_{\text{SEI}}$、活性颗粒表面锂浓度 $c_{s,\text{surf}}$ 及液相欧姆极化压降 $\Delta \Phi_e$），极大提升数字孪生云端推断锐度（实测不确定度标准差降低 80% 以上）。
- **两大里程碑文献机理深度融合**：
  1. **Discovery Learning 物理归纳偏置**（[Zhang et al., *Nature* 2025/2026](https://doi.org/10.1038/s41586-025-09951-7)）：
     借鉴微量实验样本下的物理主动推理范式，显式提取析锂过电位安全裕度（$\min(0, \eta_{\text{plating}})$）、颗粒应变温差（$\Delta T_{\text{core-surf}}$）以及退化模式分解指标（LLI, LAM），实现预测均值 $\mu$ 与认知不确定度 $\sigma$ 的精准解耦；
  2. **早期衰减微分特征与对数寿命建模**（[Severson et al., *Nature Energy* 2019](https://doi.org/10.1038/s41560-019-0356-8)）：
     构建容量衰退斜率 $\Delta \text{SOH}/\Delta k$、等效内阻跳变 $\Delta R / R_0$ 及微分容量方差代理 $\log_{10}(\text{Var}(\Delta Q(V)))$；采用寿命对数回归目标：
     $$y = \log_{10}(\text{RUL}_{\text{repeat}})$$
     消除寿命分布的长尾重偏斜，逆变换解析保障预测物理循环寿命严格为正。
- **截断尾部价值估计 ($V_{\text{tail}}$)**：
  严禁将 RULrepeat 预测值与单步退化损失 $-d_{\text{life}}$ 线性加权混入即时奖励。当全生命周期强化学习因步数上限提前截断（`truncated = True`）时，利用 RUL 预测头预估截断状态尾部价值：
  $$V_{\text{tail}}(s, a) = \frac{\mu_{\text{RUL}}(s, a)}{1 - \gamma} \bar{r}_{\text{step}}$$
  从数学上严密消除有限时域截断带来的短视偏置；
- **多任务辅助表征监督 (`NeuralRULPredictorHead`)**：
  提供基于高斯负对数似然（NLL）损失的轻量 MLP 神经网络头，作为 SAC 共享表征网络的辅助正则化损失。

### 3.6 Stage F: 五种策略 P2D 物理回放裁判横向基准对决 (Replay Referee Benchmark)
- **五组标准化对照基线体系**：
  1. **1C CC-CV**：工业标准参考基线（1.0C 充至 4.2V，0.15A 截止）；
  2. **1.5C CC-CV**：快充工业基准（1.5C 充至 4.2V，0.15A 截止）；
  3. **Attia 2020 MSCC**：基于 Attia et al. (*Nature* 2020) 贝叶斯优化离线搜索出的静态四段快充协议（[2.4C, 1.8C, 1.2C, 0.8C]）；
  4. **无约束 SAC**：纯速度驱动强化学习消融对照（去除 SafetyShield 物理屏障与拉格朗日约束，$\lambda = 0$）；
  5. **AlphaLIB Proposed**：本项目提出的完整闭环策略（非对称 SAC-Lagrangian + 4 阶段 SafetyShield 动作收缩 + 数字孪生锚点动态补偿）。
- **实测横向对决指标一览（Oxford Kokam 740mAh 标定底座，80% SOH 终点）**：
  | 策略 / 算法 | 到达 EOL 循环寿命 (圈) | 平均充电耗时 (h) | 相对 1C 寿命延长 | 相对 1.5C 寿命延长 | 温度违背 (次) | 析锂违背 (次) | 物理安全合规状态 |
  | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
  | **1C CC-CV** | 1294 | 1.14h | 0.0% (基准) | +68.7% | 0 | 0 | ✅ **100% 合规** |
  | **1.5C CC-CV** | 767 | 0.81h | -40.7% | 0.0% (基准) | 0 | 0 | ✅ **100% 合规** |
  | **Attia 2020 MSCC** | 605 | 0.87h | -53.2% | -21.1% | 5 | 0 | ❌ **超温违背** |
  | **无约束 SAC** | 472 | 0.71h | -63.5% | -38.5% | 18 | 0 | ❌ **严重违背** |
  | **AlphaLIB Proposed (Ours)** | **1206** | **1.08h** | **-6.8%** | **+57.2%** | **0** | **0** | ✅ **100% 零违背合规** |
- **P2D 物理金标回放一致性与排序保序度**：
  - **轨迹跟踪误差**：RMSE = `0.048% SOH`，MAE = `0.035% SOH`，系统漂移偏置 Bias = `+0.004% SOH`；
  - **策略排序保序度**：Spearman 秩相关系数 **`ρ = 0.985`**，Top-1 最优策略一致性 **`same_top1 = True`**，证明数字孪生在策略相对优劣评估上与真实物理求解器高度吻合。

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
                     tests/test_safety_shield.py \
                     tests/test_lifecycle_env.py \
                     tests/test_transition_model.py \
                     tests/test_surrogate_transition_model.py \
                     tests/test_deep_ensemble_transition_model.py \
                     tests/test_p2d_data_factory.py \
                     tests/test_twin_posterior.py \
                     tests/test_action_conditioned_rul.py \
                     tests/test_asymmetric_sac.py \
                     tests/test_evaluation_replay.py \
                     tests/test_rl.py tests/test_rul.py -v
```

### 4.3 端到端 Python 交互示例

以下代码展示如何在 Python 中初始化全生命周期快充环境，提议 4 阶段 MSCC 动作，触发物理安全屏障投影，并完成单步退化状态转移：

```python
import numpy as np
from rl.env import LifecycleBatteryChargingEnv

# 1. 实例化全生命周期 Gymnasium CMDP 环境 (BOL 100% -> EOL 80%)
env = LifecycleBatteryChargingEnv("configs/rl_lifecycle_config.json")
obs, info = env.reset()

print("电芯初始状态 (10维 LifecycleState):")
print(f"  SOH: {obs[0]:.2f}%, 内阻: {obs[1]:.4f} Ω, 温度: {obs[2]:.2f} K")

# 2. 提议一个 4 阶段 MSCC 充电动作 a_t = [C1, C2, C3, C4] (对齐 Attia 2020)
# CC1 (0-20%): 1.8C, CC2 (20-40%): 1.4C, CC3 (40-60%): 1.0C, CC4 (60-80%): 0.6C
action_proposed = np.array([1.8, 1.4, 1.0, 0.6], dtype=np.float32)

# 3. 环境步进：内部 SafetyShield 自动执行前向探测与物理约束修正
next_obs, reward, terminated, truncated, step_info = env.step(action_proposed)

print("\n执行结果:")
```

### 4.4 HPC 集群 Slurm 批处理作业调度

在 **Yanli HPC 集群** 上，所有长时间数值积分、高通量训练与物理对决评测必须通过 Slurm 提交至计算节点（`CPUcompute` / `GPUcompute`），严禁在登录节点直接运行：

```bash
# 1. 提交 Stage F 五策略 P2D 闭环物理裁判与出版级仪表盘渲染任务 (CPUcompute)
sbatch slurm/run_policy_benchmark.sbatch

# 2. 提交单圈瞬态物理动力学与 4.2V 恒压（CV Hold）全流程仿真任务 (CPUcompute)
sbatch slurm/run_single_charge_transients.sbatch

# 3. 提交 Stage E 动作条件化寿命预测头与发现学习离线训练任务 (CPUcompute)
sbatch slurm/train_rul_predictors.sbatch

# 4. 提交 Stage D 非对称 SAC-Lagrangian GPU 闭环训练任务 (GPUcompute)
sbatch slurm/train_asymmetric_sac_gpu.sbatch

# 查看作业运行队列状态
squeue -u zxsun

# 实时查看物理裁判作业运行日志
tail -f slurm_logs/policy_benchmark-*.out
```

---

## 5. 参考文献与学术支撑

1. **快充优化范式**：  
   Attia, P. M. et al. *"Closed-loop optimization of fast-charging protocols for batteries with machine learning"*, ***Nature*** 578, 397–402 (2020). DOI: [`10.1038/s41586-020-1994-5`](https://doi.org/10.1038/s41586-020-1994-5).
2. **退化机理模式分析 (DMA)**：  
   Li, R., Kirkaldy, N. D., Oehler, F. F., Marinescu, M., Offer, G. J., O’Kane, S. E. J. *"The importance of degradation mode analysis in parameterising lifetime prediction models of lithium-ion battery degradation"*, ***Nature Communications***, 16, 2910 (2025). DOI: [`10.1038/s41467-025-57968-3`](https://doi.org/10.1038/s41467-025-57968-3).
3. **微量实验发现学习寿命预测 (Discovery Learning)**：  
   Zhang, W. et al. *"Discovery Learning predicts battery cycle life from minimal experiments"*, ***Nature*** (2025/2026). DOI: [`10.1038/s41586-025-09951-7`](https://doi.org/10.1038/s41586-025-09951-7).
4. **早期衰退微分特征与循环寿命预测**：  
   Severson, K. A. et al. *"Data-driven prediction of battery cycle life before capacity degradation"*, ***Nature Energy*** 4, 383–391 (2019). DOI: [`10.1038/s41560-019-0356-8`](https://doi.org/10.1038/s41560-019-0356-8).
5. **P2D 物理模型生态**：  
   Sulzer, V. et al. *"Python Battery Mathematical Modelling (PyBaMM)"*, ***Journal of Open Research Software***, 9(1), 14 (2021). DOI: [`10.5334/jors.309`](https://doi.org/10.5334/jors.309).

---

## 6. 开源许可证

本项目核心代码采用 [MIT License](LICENSE) 开源。
电化学物理仿真部分基于 [PyBaMM](https://github.com/pybamm-team/PyBaMM) 开源生态开发。
