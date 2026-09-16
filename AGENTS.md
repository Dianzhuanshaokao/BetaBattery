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
        +float c_rate_4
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

    class PrivilegedObservations {
        +float eta_plating
        +float delta_l_sei
        +float cs_surf_ne
        +float cs_surf_pe
        +float delta_phi_e
        +float delta_temp_core_surf
        +to_dict() dict
        +to_array() list
        +from_dict(dict) PrivilegedObservations
        +from_array(list) PrivilegedObservations
    }

    class SingleChargeOutcome {
        +LifecycleState state
        +LifecycleAction action
        +LifecycleState next_state
        +dict diagnostics
        +TransitionRisks risks
        +ConstraintCosts constraints
        +PrivilegedObservations priv_obs
    }

    class EpisodeStepSample {
        +LifecycleState state
        +LifecycleAction action
        +LifecycleState next_state
        +ConstraintCosts constraints
        +TransitionRisks risks
        +UncertaintyBundle uncertainty
        +dict labels
        +PrivilegedObservations privileged_obs
    }

    SingleChargeOutcome *-- LifecycleState
    SingleChargeOutcome *-- LifecycleAction
    SingleChargeOutcome *-- ConstraintCosts
    SingleChargeOutcome *-- TransitionRisks
    SingleChargeOutcome *-- PrivilegedObservations

    EpisodeStepSample *-- LifecycleState
    EpisodeStepSample *-- LifecycleAction
    EpisodeStepSample *-- ConstraintCosts
    EpisodeStepSample *-- TransitionRisks
    EpisodeStepSample *-- UncertaintyBundle
    EpisodeStepSample *-- PrivilegedObservations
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

### 2.2 动作空间规范 (`LifecycleAction`, 4-dim)

> [!IMPORTANT]
> **动作空间严格规范**：
> - 充电协议严格对齐 Attia et al. (*Nature* 2020, doi:10.1038/s41586-020-1994-5) 的 4 阶段恒流充电规范，**动作空间严格为 4 维连续控制量**：
>   $$a_t = [C_1, C_2, C_3, C_4] \in \mathbb{R}^4$$
>   - `c_rate_1` (float): 阶段 1 充电倍率（CC1: SOC 0% ~ 20%，$\Delta\text{SOC}_1 = 0.20$）；
>   - `c_rate_2` (float): 阶段 2 充电倍率（CC2: SOC 20% ~ 40%，$\Delta\text{SOC}_2 = 0.20$）；
>   - `c_rate_3` (float): 阶段 3 充电倍率（CC3: SOC 40% ~ 60%，$\Delta\text{SOC}_3 = 0.20$）；
>   - `c_rate_4` (float): 阶段 4 充电倍率（CC4: SOC 60% ~ 80%，$\Delta\text{SOC}_4 = 0.20$）。
> - **区间与截止电流门限说明**：
>   - 4 段恒流区间固定为 `[0.2, 0.2, 0.2, 0.2]`（覆盖 0%~80% 核心快充黄金窗口）；动作空间各段下界设定为 $C_{\text{min}} = [0.5, 0.5, 0.5, 0.4]$，上界为 $C_{\text{max}} = [3.0, 2.5, 2.0, 1.5]$，保障快充最低工况并彻底杜绝退化为龟速慢充；
>   - 80% ~ 100% 阶段在电压达到 $V_{\text{upper}} = 4.2\,\text{V}$ 后转入恒压（CV）保持，直至电流衰减至固定物理终止门限 $I_{\text{cut}} = 0.15\,\text{A}$（对应 $0.74\,\text{Ah}$ 电芯的标准快充截止倍率 $0.20\,\text{C}$，由 `configs/constraints_config.json` 的 `i_cut_fixed_a` 指定），严禁将截止电流并入动作空间向量。

### 2.2.1 Gate 2B 全寿命数据集协议与环境上下文规范

- `LifecycleState` 保持 10 维、`LifecycleAction` 保持 4 维；环境温度必须通过独立的 `LifecycleContext([ambient_temperature_k])` 和数据集 `contexts [N,1]` 传递，严禁隐式扩展状态向量；
- Gate 2B 正式数据集包含 `283.15 K`、`298.15 K`、`313.15 K` 与 `CCCV`、`MSCCCV` 的六个分层，每层 1000 条彼此独立、从 BOL 完整运行至 80% SOH EOL 的主干轨迹；
- `CCCV` 编码为四个相同倍率 `[C,C,C,C]`，其中 `C ∈ [0.5,1.5]`；`MSCCCV` 使用四段 20% SOC 动作边界。两类协议均在 4.2 V 转入 0.15 A 截止的 CV，并统一使用 1C 放电至 2.7 V；
- 主干跨越 SOH `97.5/95/90/85/82%` 时，必须从同一个 PyBaMM 内部状态生成 2 个 CCCV 与 3 个 MSCCCV 反事实一步分叉；分叉不得改变主干；
- 每条主干保存独立的周期级压缩 NPZ 全轨迹分片。只有 6000 条主干全部到达 EOL 且审计通过后，方可备份并原子替换 `results/transition_data/oxford_transitions_physics.npz`。
- `Kokam SLPB533459H4` 的外壳宽度不得直接当作内部有效电极宽度。Gate 2B 使用 `298.15 K、1C CCCV` 标准循环把 `Electrode width [m]` 一次性标定并冻结为 `0.02409375 m`，对应 BOL 1C 放电容量 `0.739997 Ah`（相对 0.740 Ah 误差 0.000371%）；所有温度、协议、主干和分叉必须共享该值。

### 2.3 约束与安全屏障指标规范 (`ConstraintCosts`)

全生命周期充放电控制必须实时评估并惩罚四通道物理约束：
1. **时间死线约束 (Time Violation)**：$|t_{\text{charge}} - \tau_{\text{ref}}| \le \tau_{\epsilon}$（针对 0%~100% 全周期充饱工况，基准快充死线设定为 $\tau_{\text{ref}} = 1.15\,\text{h}$ 即 69 分钟，容差 $\tau_{\epsilon} = 0.08\,\text{h}$ 即 4.8 分钟，由 `configs/constraints_config.json` 指定）；
2. **最高温升极限 (Temperature Violation)**：$T_{\text{max}} \le T_{\text{limit}}$（例如 318.15 K）；
3. **极化端电压安全裕度 (Voltage Violation)**：$V_{\text{proxy}} \le V_{\text{limit}}$（例如 4.20 V）；
4. **析锂过电位安全边界 (Plating Violation)**：$P_{\text{plating}} \le P_{\text{limit}}$（例如 0.20）。

### 2.3.1 多目标物理效用即时奖励规范 (`LifecycleReward`)

强化学习环境 `LifecycleBatteryChargingEnv` 摒弃单一寿命衰减奖励，采用多目标综合物理效用函数：
$$r_t = - \left( 1.0 \cdot \frac{\Delta\text{SOH}_t}{0.010\%} + 0.6 \cdot \frac{t_{\text{charge}}}{1.20\,\text{h}} + 0.3 \cdot \max\left(0, \frac{T_{\max} - 313.15\,\text{K}}{5.0\,\text{K}}\right) \right)$$
- **容量衰减项**：以单步基准衰减率 0.010% SOH 归一化；
- **快充提速项**：以标称耗时 1.20h 归一化，引导智能体在安全边界内积极提高充电效率；
- **温升应变项**：针对超过 $40^\circ\text{C}$（313.15 K）的温升进行线性惩罚，保障电芯热稳定性。

### 2.4 非对称 Critic 微观物理特权信息规范 (`PrivilegedObservations`, 6-dim)

在非对称强化学习（Asymmetric SAC）中，Actor 仅接收 10 维宏观观测向量，Critic 额外接收由数字孪生/P2D 物理求解器输出的 6 维微观物理特权信息以加速值函数收敛：
1. `eta_plating` (float, V): 负极固液界面析锂过电位（局部电极电位与锂沉积平衡电位之差）；
2. `delta_l_sei` (float, m): SEI 膜局部生长厚度增量；
3. `cs_surf_ne` (float, $\text{mol}/\text{m}^3$): 负极活性颗粒表面锂浓度 / 化学计量比；
4. `cs_surf_pe` (float, $\text{mol}/\text{m}^3$): 正极活性颗粒表面锂浓度 / 化学计量比；
5. `delta_phi_e` (float, V): 电解液液相欧姆极化压降；
6. `delta_temp_core_surf` (float, K): 电芯内部核心与表面实测平均温差。

### 2.5 多通道自适应拉格朗日乘子与 Cost Critic 规范 (`MultiLagrangianMultiplier`, 4-dim)
- **四通道约束向量与独立对偶变量**：
  将约束马尔可夫决策过程（CMDP）从单标量惩罚拓展为向量约束空间：
  $$\mathbb{E} \left[ \sum_{t=0}^{\infty} \gamma^t c^{(k)}(s_t, a_t) \right] \le d_k, \quad k \in \{1, 2, 3, 4\}$$
  对应四个独立物理通道：时间死线偏差 $c_{\text{time}}$、最高温升 $c_{\text{temp}}$、极化电压 $c_{\text{volt}}$ 与析锂过电位 $c_{\text{plate}}$；
- **多通道 Twin Cost Critic 架构**：
  $Q_{C1}, Q_{C2}: \mathbb{R}^{10+6+4} \to \mathbb{R}^4$，以保守上界 $\max(Q_{C1,k}, Q_{C2,k})$ 评估各通道累计约束风险；
- **自适应对偶梯度上升**：
  每个通道拥有独立的非负对偶乘子 $\lambda_k = \exp(\zeta_k) \in [0, \lambda_{\max}]$。Actor 优化目标中引入加权惩罚项 $\sum_{k=1}^4 \lambda_k Q_{C,k}(s, p, a)$；
  对偶乘子随当前约束裕度动态自适应：
  $$\zeta_k \leftarrow \zeta_k - \eta_{\lambda} \frac{\partial \mathcal{L}}{\partial \zeta_k}, \quad \mathcal{L}(\zeta_k) = -\zeta_k \cdot \left( \mathbb{E}[Q_{C,k}(s, p, a)] - d_k \right)$$

### 2.6 周期性 P2D 数字孪生锚点校准规范 (`run_p2d_anchor_calibration`)
- **仿真残差动态补偿**：
  在 RL 在线探索交互过程中，每隔 $K_{\text{anchor}} = 500$ 步，触发一次高保真 P2D 物理金标锚点对齐校验；
- **残差偏置迭代更新**：
  计算代理模型预测值 $\hat{b}_{t+1}$ 与高保真 P2D 真实转移 $b_{t+1}^{\text{P2D}}$ 之间的微观电化学状态残差 $\Delta b = b_{t+1}^{\text{P2D}} - \hat{b}_{t+1}$；
  利用指数移动平均（EMA）在线更新数字孪生残差模型 (`env.twin.residual_model.update`) 并实时落盘保存至 `residual_bias_active.json`，消除全生命周期长程累积漂移。

### 2.7 状态转移代理规范 (`DeepEnsembleSurrogate`, 22-dim Physics Targets)
- 采用 5 ~ 10 个独立参数初始化的轻量 MLP 神经网络集合（Deep Ensemble）；
- **全物理 22 维目标监督**：输出严格包含 10 个下一状态增量 $\Delta s_{t+1}$、3 个关键诊断量（充电时长、最高温度、极化电压）、3 个物理风险指标（单步寿命折损、连续析锂过电位、热失控风险），以及由 P2D 微分方程系统直接监督的 **全部 6 个微观物理特权量**（$\eta_{\text{plating}}, \Delta L_{\text{SEI}}, c_{s,\text{surf,ne}}, c_{s,\text{surf,pe}}, \Delta \Phi_e, \Delta T_{\text{core-surf}}$），**代码库彻底消除任何代数经验近似公式**；
- **经验回退彻底清零**：全面废止历史 analytical 经验多项式衰减回退，未拟合模型或未加载权重时强制抛出 `RuntimeError` 拦截，杜绝伪物理伪机理；
- **历史环境废弃**：全面删除历史经验多项式环境 `BaselineBatteryChargingEnv`，全生命周期控制严格以 `LifecycleBatteryChargingEnv` 为唯一标准；
- 输出方差协方差对角阵 $\sigma^2$ 作为认知不确定度 `uncertainty_score`，具备毫秒级推断能力，支持离线数据集（2,000 条 P2D 样本）预训练。

### 2.8 安全屏障梯度/二分收缩算法规范 (`SafetyShield`)
- **Stage 0（物理边界裁剪）**：将动作直接投影至 4 维物理可行超矩形 $a \in [C_{\text{min}}, C_{\text{max}}]^4$（其中 $C_{\text{min}} = [0.5, 0.5, 0.5, 0.4]$，保证快充最低工况并杜绝退化为慢充）；
- **Stage 1（时间死线对齐）**：
  根据充电时间敏感度梯度 $g_i = \frac{\partial t}{\partial C_i} \approx -\frac{\Delta \text{SOC}_i}{C_i^2} = -\frac{0.2}{C_i^2}$，沿时间误差 $e_t = t_{\text{curr}} - \tau_{\text{ref}}$ 方向进行梯度位移：
  $$\Delta a_i = - \frac{e_t}{\sum_{j=1}^4 g_j^2} g_i \cdot \alpha$$
  将充电时长迭代拉回至目标区间 $[\tau_{\text{ref}} - \tau_{\epsilon}, \tau_{\text{ref}} + \tau_{\epsilon}]$；
- **Stage 2（热与析锂安全二分收缩）**：
  若当前动作产生温升或析锂超标（$T_{\text{max}} > T_{\text{limit}}$ 或 $P_{\text{plating}} > P_{\text{limit}}$），在安全基线 $C_{\text{min}} \in \mathbb{R}^4$ 与提议动作 $a \in \mathbb{R}^4$ 构成的凸线段上进行二分搜索：
  $$a(\lambda) = (1 - \lambda) C_{\text{min}} + \lambda a, \quad \lambda \in [0, 1]$$
  迭代 6 轮快速逼近满足物理硬边界的最大安全充放电倍率；结合集中热模型对流换热参数（$h = 45.0\,\text{W}/(\text{m}^2\cdot\text{K})$ 工业强制风冷标准，环境恒温 $298.15\,\text{K}$），确保快充温升稳定在 $35^\circ\text{C} \sim 42^\circ\text{C}$ 安全物理区间；
- **延迟硬指标**：单次动作投影耗时必须低于 **$5\,\text{ms}$**（实测 $< 0.5\,\text{ms}$），保障 RL 交互与大规模训练效率。

### 2.9 寿命预测头定位与输入维度契约规范 (`ActionConditionedRULPredictor`)
- **双模式输入维度契约规范**：
  寿命预测头原生支持两种输入维度模式，并支持自动维度检测与显式模式选择：
  1. **Actor 宏观可测模式（14 维）**：
     $$x_{\text{actor}} = [s_{\text{macro}} \in \mathbb{R}^{10}, a_{\text{MSCC}} \in \mathbb{R}^4]$$
     包含 10 维 `LifecycleState` 宏观观测与 4 维 MSCC 候选充电倍率，适用于实车/电芯边缘 BMS 宏观在线推断与动作预先筛选；
  2. **Critic 微观特权模式（20 维）**：
     $$x_{\text{critic}} = [s_{\text{macro}} \in \mathbb{R}^{10}, p_{\text{priv}} \in \mathbb{R}^6, a_{\text{MSCC}} \in \mathbb{R}^4]$$
     在宏观状态基础上额外注入 6 维微观物理特权量（$\eta_{\text{plating}}$、$\Delta l_{\text{SEI}}$、$c_{s,\text{surf,ne}}$、$c_{s,\text{surf,pe}}$、$\Delta \Phi_e$、$\Delta T_{\text{core-surf}}$），适用于数字孪生云端仿真与高保真寿命评估。
- **文献机理融合标准**：
  1. **Discovery Learning 物理特征注入** ([Zhang et al., *Nature* 2025/2026, doi:10.1038/s41586-025-09951-7](https://doi.org/10.1038/s41586-025-09951-7))：
     将负极界面析锂过电位安全裕度、SEI 膜生长厚度累积、液相欧姆极化压降及电芯核心-表面温差作为物理归纳偏置特征，并输出预测均值 $\mu$ 与认知不确定度 $\sigma$；
  2. **早期衰退微分特征与对数变换** ([Severson et al., *Nature Energy* 2019, doi:10.1038/s41560-019-0356-8](https://doi.org/10.1038/s41560-019-0356-8))：
     提取容量衰减斜率 $\Delta \text{SOH}/\Delta k$、内阻跳变 $\Delta R / R_0$ 及微分容量方差代理 $\log_{10}(\text{Var}(\Delta Q(V)))$；采用目标对数变换 $y = \log_{10}(\text{RUL}_{\text{repeat}})$ 消除重尾偏斜，逆变换保障输出物理循环圈数严格大于零。
- **截断尾部价值估计 ($V_{\text{tail}}$)**：
  严禁将 RULrepeat 预测值与单步退化损失 $-d_{\text{life}}$ 线性加权混入即时奖励。当全生命周期环境因步数上限提前截断（`truncated = True`）时，利用 RUL 头预估截断状态尾部价值：
  $$V_{\text{tail}}(s, a) = \frac{\mu_{\text{RUL}}(s, a)}{1 - \gamma} \bar{r}_{\text{step}}$$
  消除有限视野截断带来的策略短视偏置。
- **多任务辅助表征监督网络 (`NeuralRULPredictorHead`)**：
  提供 PyTorch 轻量 MLP 头，采用高斯负对数似然（NLL）损失作为 SAC 共享表征网络的辅助监督正则化项。

### 2.10 五种策略 P2D 物理回放裁判基准规范 (Stage F Baselines & Referee Protocol)
策略发布与回放裁判必须基于真实/高保真 PyBaMM P2D 微分方程系统，全量闭环评测以下五种标准化对照基线：
1. **1C CC-CV**：工业标准参考基线（1.0C 恒流充至 4.2V，0.15A 恒压截止）；
2. **1.5C CC-CV**：激进快充工业基准（1.5C 恒流充至 4.2V，0.15A 恒压截止）；
3. **Attia 2020 MSCC**：基于 Attia et al. (*Nature* 2020) 贝叶斯优化离线搜索出的静态四段快充协议（[2.4C, 1.8C, 1.2C, 0.8C] 恒流充至 4.2V，0.15A 截止）；
4. **无约束 SAC**：数据驱动强化学习消融基准（去除 `SafetyShield` 与拉格朗日代价约束，仅优化速度，$\lambda = 0$）；
5. **AlphaLIB Proposed**：本项目提出的完整闭环策略（非对称 SAC-Lagrangian + 4 阶段 `SafetyShield` 敏感度/二分收缩 + 数字孪生周期性残差补偿）。

**物理裁判指标规范 (`P2DPolicyReferee`)**：
- **寿命与循环能力**：到达 80% SOH 终止门限的循环圈数 $N_{\text{EOL}}$ 及相对 1C/1.5C 的寿命延长率（Life Extension %）；
- **快充耗时性能**：全周期单圈平均充电时长 $\bar{t}_{\text{charge}}$ 及死线满足率；
- **物理安全合规性**：最高温升违背数（$T_{\max} > 318.15\,\text{K}$）与析锂过电位违背数（$\eta_{\text{plating}} < 0\,\text{V}$），AlphaLIB 必须达到 100% 零违背（Zero-Violation Compliant）；
- **轨迹保真度检验**：数字孪生预测轨迹与真实 P2D 轨迹的 RMSE、MAE 及累积漂移 Bias；
- **策略排序保序度**：策略优劣排序的 Spearman 秩相关系数 $\rho$（要求 $\rho > 0.95$）与最优策略一致性（`same_top1 = True`）。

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
│   └── cell_specs/           # 各电芯本征基准模型规范 (Stage 0 Base Cell Parameters)
├── data/                     # Tier 1 标准化输入数据集
│   ├── AGENTS.md             # 数据集管理、前处理规范与基准参数指南
│   ├── Oxford_Kokam/         # Oxford Kokam SLPB 软包电芯数据 (Category A - 含 RPT)
│   ├── LG_M50T/              # LG 21700 NMC811/Si-Gr 电芯数据 (Category A - 含 RPT)
│   ├── LG_MJ1/               # LG 18650 NMC811/Gr-SiOx 电芯数据 (Category A - 含 RPT, 优先处理)
│   ├── LG_HG2/               # LG 18650-HG2 宽温区动态工况数据 (Category B - 无 RPT, 保留 raw)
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

### 3.3 数据集分类治理、前处理准则与两阶段参数架构

具体前处理规范与电芯基准模型代码由 [`data/AGENTS.md`](data/AGENTS.md) 专职定义，系统全链路必须遵守以下统一准则：

1. **数据集分类判定与分流处理**：
   - **含 RPT 数据集 (Category A，如 `LG_MJ1`, `Oxford_Kokam`, `LG_M50T`, `XJTU`, `Pouches`)**：必须深度清洗，遍历所有电芯输出全生命周期 `summary.csv` 与诊断 Checkpoint 的 `traces.csv`，作为 Stage A 参数反演与 Stage F 物理裁判的核心基准；
   - **无 RPT 数据集 (Category B，如 `LG_HG2`)**：不执行全寿命周期清洗，但必须解压并建立完整 `raw/` 目录，仅作为宽温区（如 -20°C 极低温）电热阻抗与动态工况泛化验证底座。
2. **诊断特征清洗规范 (`summary.csv` 与 `traces.csv`)**：
   - **直流内阻 (DCIR) 提取标准**：从 RPT 脉冲步（如 2C 10s 脉冲）直接计算 $R = |\Delta V| / |\Delta I|$ 并记入 `Resistance` 列；若包含多形态脉冲，扩展记录平均内阻（`Resistance_mean`）与方差（`Resistance_var`）；
   - **`traces.csv` 物理定位**：完整保留原始 RPT 时序，**RPT 数据不参与长周期循环仿真，仅作为退化 Checkpoint 状态估计锚点与对齐验证金标**。
3. **两阶段电化学参数架构准则 (Two-Stage Parameter Architecture)**：
   - **Stage 0: 固化新电芯本征参数 (Base Cell Parameters)**：电极几何、孔隙率、初始化学计量比、OCP 函数与 11 个本征电化学传输参数（$D_s, k, \sigma_e, D_e, R_f, \epsilon_s, \theta_{\text{init}}$）属于新鲜电芯基准模型，必须先行固化并导出至 `configs/cell_specs/<dataset>_spec.py` 或 JSON；
   - **Stage 1: 叠加 OKane2023 退化机理**：在固化的 Base Cell 底座上，叠加 SEI 生长、死锂、LAM、裂纹扩展等物理退化子模型，由 Stage A 依据经验 RPT 提取的特征执行贝叶斯反演。

### 3.4 VITO LG MJ1 schema-v2 数据入口（Issue #5）

- VITO 4TU 数据源固定为 DOI `10.4121/13739296.v1`；第一阶段只处理 25°C 的 Cell78、79、82、83、85、86、87、88、89、91。
- 原始文件只允许进入 `data/LG_MJ1/sources/vito_4tu_2021/raw/`；清洗产物只允许进入 `data/LG_MJ1/cleaned/schema_v2/vito_4tu_2021/cells/cell_<id>/`。
- `data/LG_MJ1/raw/` 与 `data/LG_MJ1/cleaned/` 是旧版数据入口，未经来源审计不得覆盖、移动或重新标记。
- 下载必须经过 `data/LG_MJ1/manifests/vito_4tu_2021_source.json` 的文件名、大小和 MD5 校验；原始数据不得提交 Git。
- 每颗电芯必须输出 `summary.csv`、`cycle_summary.csv`、`traces.csv`、`protocol.json`、`inference_curve.csv`、`blind_check_curve.csv`、`observation_100.npy` 和 `preprocessing_manifest.json`。
- 100 点 SBI 输入采用均匀时间轴、充电为正/放电为负、不加人工噪声；第一条合格近 1C 恒流放电曲线用于 inference，下一条用于 blind check，缺少两条时必须失败。
- VITO 45°C 与 Joule 81-cell 不属于本阶段输入；不得在数据清洗阶段混入 Stage C/D 代理或 RL 训练。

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
- **PYTHONPATH**：所有批处理作业必须显式指定 `export PYTHONPATH=src`；
- **内存参数规范 (`--mem=0`)**：由于集群 `slurm.conf` 中节点设定 `RealMemory=1M`，指定具体数值内存（如 `--mem=16G`）将导致调度器报 `ReqNodeNotAvail` 拒绝或挂起。因此**统一采用 `#SBATCH --mem=0`** 或不指定 `--mem`，并建议添加 `#SBATCH --exclude=c[8,10-11]` 排除离线节点。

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
#SBATCH --mem=0
#SBATCH --exclude=c[8,10-11]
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

**GPU 强化学习训练作业 (`GPUcompute` 分区, `slurm/train_asymmetric_sac_gpu.sbatch`)**：
```bash
#!/usr/bin/env bash
#SBATCH --job-name=alpha_asym_sac_gpu
#SBATCH --partition=GPUcompute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=0
#SBATCH --exclude=c2
#SBATCH --time=12:00:00
#SBATCH --output=slurm_logs/%x-%j.out
#SBATCH --error=slurm_logs/%x-%j.err

mkdir -p slurm_logs logs results/rl_training
set -euo pipefail

if command -v module &>/dev/null; then
    module purge 2>/dev/null || true
    module load gnu9
    module load cuda/11.5
fi

cd /home/zxsun/BetaBattery
source /home/zxsun/miniconda3/etc/profile.d/conda.sh
conda activate pp
export PYTHONPATH=src:.

python src/rl/train_agent.py \
    --env-config configs/rl_lifecycle_config.json \
    --offline-transitions results/transition_data/oxford_transitions_physics.npz \
    --surrogate-weights results/transition_model/oxford_ensemble_surrogate.npz \
    --residual-bias results/surrogate_calibration/residual_bias.json \
    --total-steps 3000 \
    --device cuda

python scripts/plot_rl_training_curves.py \
    --history results/rl_training/training_history.json \
    --output results/rl_training/rl_training_curves.png
```

**CPU 5-Policy 闭环物理裁判基准对决作业 (`CPUcompute` 分区, `slurm/run_policy_benchmark.sbatch`)**：
```bash
#!/usr/bin/env bash
#SBATCH --job-name=policy_benchmark
#SBATCH --partition=CPUcompute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=0
#SBATCH --exclude=c[8,10-11]
#SBATCH --time=06:00:00
#SBATCH --output=slurm_logs/%x-%j.out
#SBATCH --error=slurm_logs/%x-%j.err

mkdir -p slurm_logs logs results/evaluation
set -euo pipefail

if command -v module &>/dev/null; then
    module purge 2>/dev/null || true
    module load gnu9
    module load Miniforge/3 2>/dev/null || true
fi

cd /home/zxsun/BetaBattery
source /home/zxsun/miniconda3/etc/profile.d/conda.sh
conda activate pp
export PYTHONPATH="src:."
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}

python scripts/evaluate_policy_benchmarks.py \
    --max-cycles 100 \
    --actor-path results/rl_training/best_actor.pt \
    --output-dir results/evaluation

python scripts/plot_policy_benchmark_microphysics.py
python scripts/simulate_single_charge_transients.py
python scripts/plot_single_charge_transients.py
python scripts/plot_degradation_phase_portraits.py
```

- **单圈物理瞬态动力学与 4.2V 恒压充电调度 (`slurm/run_single_charge_transients.sbatch`)**：
  为避免在终端或登录节点执行耗时仿真，单圈瞬态物理时序数据提取采用独立 Slurm 批处理调度：
  ```bash
  sbatch slurm/run_single_charge_transients.sbatch
  ```
  该脚本调用 PyBaMM 第一性原理 DFN 求解器，严格执行多阶段恒流与 `"Hold at 4.2V until 0.15A"` 恒压步，确保端电压恒定于 4.200 V、电流自然指数衰减、SOC 充饱至 100.0%，并输出 9 面板出版级看板 `results/evaluation/single_charge_transient_dynamics.png`。

---

## 6. 决策对齐、测试驱动开发 (TDD) 与质量保证规范

1. **决策深度盘问与交互对齐守则 (Proactive Decision Grilling Mandate)**：
   - > [!CRITICAL]
     > **遇到决策问题主动盘问用户**：
     > 严禁在涉及科学建模、算法设计、物理约束边界、奖励函数权衡或架构演进时单方面做出未经确认的静默假设；
     > 凡遇到关键技术决策、参数选型、机理分歧或多路径工程权衡，智能体（Agent）**必须主动且深入地盘问用户（Grill the User）**。
   - **典型盘问触发场景**：
     - **契约与架构选型**：状态向量增删、动作空间维度定义（如 MSCC 阶段设定、截止电流判定）、模块接口变更；
     - **物理安全边界确定**：最高温度限制、析锂过电位安全裕度、截止电压门限、机理子模型开关；
     - **优化目标与奖励工程**：寿命衰减项、充电时间死线惩罚、过温析锂代价之间的加权权衡与拉格朗日超参设定；
     - **工程与求解算法权衡**：神经网络代理 vs 物理模型、CasADi vs IDAKLU 求解器、数据清洗过滤规则。
   - **盘问执行标准**：
     - 在采取不可逆或重大编码操作前暂停并结构化梳理技术两难点，清晰陈述背景、候选方案利弊与潜在风险；
     - 优先采用交互式选择工具（`ask_question`）提出问题，给出带 `(Recommended)` 前缀的具体建议与技术论据，等待并获取用户的显式决断。
2. **测试驱动开发流程**：
   - 严格遵守 **RED -> GREEN -> REFACTOR** 循环；
   - 在为模块添加新特性或修改契约前，先编写或修改自动化测试使其报错（RED），再编写最小可行实现使其通过（GREEN），最后重构消除重复代码并保障代码规范（REFACTOR）。
3. **实证调试原则**：
   - 严禁猜测错误原因或静默吞咽异常；
   - 必须通过完整的堆栈回溯（Traceback）分析根本原因，并在提出修复假设后通过运行测试获得实证验证。
4. **核心验证命令**：
   ```bash
   conda activate pp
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
