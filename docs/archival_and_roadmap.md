# AlphaLIB 项目代码整理、归档说明与演进路线图

本文档基于 [`docs/comments_by_zhang/alphaLIB_digital_twin_rl_mvp.md`](comments_by_zhang/alphaLIB_digital_twin_rl_mvp.md)（张老师《AlphaLIB：数字孪生与强化学习最小可用系统建议》），系统梳理当前 `BetaBattery` 仓库的代码结构整理结果、历史资产归档清单、现状差距分析（Gap Analysis）以及后续实施路线图。

---

## 1. 系统架构分层与代码整理对齐

AlphaLIB MVP 的核心目标是验证：**经实际电芯数据校正的 P2D 数字孪生，能否支持一个在完整生命周期内、满足充电时间与安全边界的强化学习充电策略。**

代码库已对照张老师建议的 6 大阶段（Stage A ~ F）完成系统化解耦与结构映射：

```text
┌──────────────────────────────────────────────────────────────────────────────────┐
│                           AlphaLIB 闭环系统架构映射                              │
└──────────────────────────────────────────────────────────────────────────────────┘

Stage A. 数字孪生参数后验与残差标定
  ├── src/calibration/sbi_engine.py             <- SBI 贝叶斯反演引擎与加权多目标损失
  ├── src/calibration/run_surrogate_calibration.py <- 前向代理模型反演流程
  ├── src/twin/posterior.py                     <- TwinBeliefState, ResidualModel, Kalman 估计器
  ├── configs/calibration_spec.json             <- 9 个物理退化参数边界与先验
  └── configs/posterior_sampling_config.json    <- 过程噪声与先验协方差配置

Stage B. 高保真 P2D 仿真与样本数据工厂
  ├── src/degradation/simulator.py              <- PyBaMM DFN / OKane2023 全退化机理求解器
  ├── src/degradation/protocol.py               <- 诊断 RPT 与循环充放电协议生成
  ├── src/degradation/rpt_features.py           <- SOH, LLI, LAM 物理特征提取
  └── configs/degradation_config.json           <- 电芯几何尺寸、热边界与求解器设置

Stage C. 动作条件化概率状态转移代理模型
  ├── src/transition_model/model.py             <- ProbabilisticTransitionModel (均值/风险/不确定度)
  └── src/lifecycle/contracts.py                <- 统一契约 (LifecycleState, LifecycleAction, EpisodeStepSample)

Stage D. 全生命周期 RL 环境与动作安全屏障
  ├── src/rl/env.py (LifecycleBatteryChargingEnv) <- 全生命周期 CMDP 交互环境 (SOH 100% -> 80%)
  ├── src/control/safety.py (SafetyShield)       <- 动作安全屏障 (tau_ref 约束、温度、电压、析锂裕度)
  ├── configs/rl_lifecycle_config.json          <- 闭环动作/状态/不确定度超参数
  └── configs/constraints_config.json           <- 硬约束与容差边界 (|t - tau_ref| <= epsilon)

Stage E. 动作条件化 RULrepeat 辅助预测头
  ├── src/rul_prediction/models.py (ActionConditionedRULPredictor) <- 协议重复寿命预测与不确定度头
  └── src/rul_prediction/features.py            <- 容量/内阻趋势斜率提取

Stage F. 实测验证与回放评测体系
  ├── src/evaluation/replay.py                  <- compute_replay_consistency, compare_strategy_rankings
  └── configs/experiment_plan_config.json       <- 并行短期实测 -> 一次更新 -> 长期验证方案
```

---

## 2. 物理建模与参数标定机理设计原则（补充规范）

结合物理退化建模理论与实际电芯数据处理经验，明确以下三条核心设计原则：

### 2.1 P2D 模型的开路电压 (OCP) 曲线电化学定制化
P2D 模型中正负极固相表面的开路电位（OCP）函数决定了充放电过程中的电极电位演化、恒压切换时机以及析锂过电位安全边界。
- **材料体系敏感性**：不同的电芯材料体系（如纯石墨 vs 硅碳复合负极 Gr-SiOx；LCO vs NMC111 vs NMC811 正极）具有截然不同的充放电电位平台与相变特征。
- **定制化实施规范**：不能使用单一通用的经验 OCP（如直接硬套 Marquis2019）。针对不同数据集电芯，必须依据正负极实际活性物质成分进行**特别定制**：
  1. 优先采用材料体系配套的半电池/纽扣电池低倍率实测 OCP 离散标定数据；
  2. 或使用数据集提供的基准低倍率（C/20 或 C/50）伪 OCV 曲线，利用仓库内 [`src/degradation/ocv_fitting.py`](../src/degradation/ocv_fitting.py) 模块进行化学计量比与 OCP 联合拟合提取；
  3. 在 [`configs/degradation_config.json`](../configs/degradation_config.json) 中按电芯数据集扩展专用 `ocp_parameter_set` 与插值入口。

### 2.2 退化超参数体系的物理文献来源与机理设置
本项目在 `configs/calibration_spec.json` 中配置的 9 个退化参数及其识别架构，直接参考并对齐了发表于 *Nature Communications* 的权威退化模式分析研究：
> **参考文献**：  
> Ruihe Li, Niall D. Kirkaldy, Fabian F. Oehler, Monica Marinescu, Gregory J. Offer, Simon E. J. O’Kane.  
> *"The importance of degradation mode analysis in parameterising lifetime prediction models of lithium-ion battery degradation"*,  
> ***Nature Communications***, 16, 2910 (2025). DOI: [`10.1038/s41467-025-57968-3`](https://doi.org/10.1038/s41467-025-57968-3).

- **机理背景与参数关联**：该研究明确指出，仅依靠宏观容量衰减与功率衰减进行参数标定存在强烈的病态反问题（不同退化机理的随意组合可能产生几乎相同的容量衰减曲线）。只有引入包含**退化模式分析（DMA：SOH, LLI, LAM_PE, LAM_NE）**的多目标约束，并耦合 5 种核心物理退化机理（SEI间隙锂扩散、颗粒开裂SEI、部分可逆析锂与孔隙率变化、应力驱动LAM、固相扩散动力学），模型才能在跨温度、跨倍率下具备可外推的物理预测能力。
- **损失函数对应**：本项目采用的加权损失函数：
  $$L = \text{mean}_{\text{CP}} \left[ \frac{1}{2} \text{MPE}_{\text{SOH}} + \frac{1}{6} \text{MPE}_{\text{LLI}} + \frac{1}{6} \text{MPE}_{\text{LAM\_NE}} + \frac{1}{6} \text{MPE}_{\text{LAM\_PE}} \right]$$
  严格源自该文献建立的退化模式标定原则，确保反演出的参数具有真实的微观退化机理物理意义。

### 2.3 参数辨识的双重范式：全生命周期长时间仿真 vs 单次 RPT 曲线级 SBI
在工程实现上，必须明确区分两种不同尺度的参数识别与仿真范式：
1. **范式一：单次 RPT 曲线级的 SBI 静态参数识别 (Single-RPT Curve SBI)**
   - **对象**：聚焦单次周期性诊断 RPT 的高精细度动态时序曲线（例如单个伪 OCV 缓慢充放电时序、dQ/dV 峰位偏移、HPPC 阶跃脉冲响应等）。
   - **目标**：识别当前快照时点的即时电化学状态与静态物化参数（如当前的锂库存偏置、活性物质有效比表面积、固相扩散阻抗与欧姆阻抗）。
   - **特点**：单次仿真仅模拟一个或数个周期的极短物理过程（耗时数秒），计算开销小，适合在线估计当前电芯内部状态快照。
2. **范式二：全生命周期长时间退化仿真与代理反演 (Long-Term Aging Lifecycle Simulation, 当前 Slurm 脚本)**
   - **对象**：当前 [`slurm/sampling_cpu.sbatch`](../slurm/sampling_cpu.sbatch) 运行的长时间多检查点仿真。
   - **目标**：固定一组全局演化参数 $\theta$，驱动 PyBaMM 连续跨越数百至上千圈循环，求解高刚性退化 DAE 方程组，捕获电芯跨全生命周期各检查点（CP0 ~ CPk）的累积退化轨迹。
   - **特点**：计算复杂度高（单次全寿命求解长达数十分钟，因此采用 64 核并行 + IDAKLU 稀疏求解器），旨在构建前向高维代理模型，从全生命周期演化曲率中反演长效退化机制参数。

---

## 3. 资产归档与解耦说明

为保持代码库整洁并支持长周期科学复现，本次整理对历史模块与实验资产实施了非破坏性归档：

### 3.1 强化学习环境解耦
- **主环境（推荐）**：`src/rl/env.py::LifecycleBatteryChargingEnv`。完全对齐张老师 MVP 规范，状态扩展为 10 维孪生后验量（含 SOH、内阻、温度、LLI、LAM、趋势与不确定度），动作包含三段 C-rate 与 CV 截止电流 `[C1, C2, C3, Icut]`，步长为单次 0%→100% 充电，内置 `SafetyShield` 安全屏障。
- **历史基准环境（已归档）**：`src/rl/env.py::BaselineBatteryChargingEnv`。标记为 `@deprecated`，保留原经验公式退化模型与 3 维 C-rate 动作空间，仅供基线对比与老用例回归测试。

### 3.2 历史文档与规范归档
- 建立了 [`docs/archive/`](archive/README.md) 专有归档目录：
  - `walkthrough_2026_05_legacy.md`：归档 2026 年 5 月针对 PyBaMM 求解器稳定性优化及 SBI 断点续跑的早期验证记录；
  - `superpowers/plans/` 与 `superpowers/specs/`：归档早期 dQ/dV 平滑与参数反演设计文档；
  - `sbi_predictive_check_report.md`：归档 Oxford Kokam 早期先验/后验预测检验分析。

### 3.3 临时残留清理
- 彻底清理了 `src/pouches_sbi/`（仅存 `__pycache__` 的废弃目录）。

---

## 4. 现状差距分析 (Gap Analysis)

对比张老师 MVP 规划建议，当前代码已经完成了核心骨架、接口契约和逻辑闭环，但仍存在以下技术差距需要在后续阶段补充实现：

| 模块 | 张老师 MVP 要求 | 当前代码现状 | 差距与后续任务 |
| --- | --- | --- | --- |
| **Stage A: twin 标定** | 输出电芯参数后验分布 $p(\theta \mid D)$ 与物理一致残差 $\delta$ | `sbi_engine.py` 支持后验筛选；`twin/posterior.py` 支持卡尔曼残差更新 | 需将 Oxford/目标电芯的实际后验协方差固化并传入 `LifecycleBatteryChargingEnv` |
| **Stage B: P2D 数据工厂** | 批量生成多状态、多 MSCC+CV 协议的 P2D 全生命周期轨迹样本库 | `simulator.py` 支持完整循环协议仿真，但缺少面向代理模型训练的离线批量并行采样脚本 | 需开发 `scripts/generate_p2d_transition_dataset.py`，支持多进程/Slurm 批量导出 |
| **Stage C: 状态转移代理** | 以深度集成或 GBDT 学习 P2D 映射：$[b_t, a_t] \to [b_{t+1}, t, \text{risk}, \sigma]$ | `transition_model/model.py` 当前采用参数化物理缩放经验多项式作为轻量级占位实现 | 需在 Stage B 数据生成后，实现神经网络/集成树代理模型训练与权重加载逻辑 |
| **Stage D: RL 训练算法** | 非对称 Actor-Critic 架构（Critic 享有 P2D 降阶特权特征，Actor 仅用可观测状态） | 环境接口 `LifecycleBatteryChargingEnv` 已支持，但尚未编写 Actor-Critic 策略训练脚本 | 需编写基于 PyTorch 的强化学习算法（如 SAC-Lagrangian / PPO），支持非对称观察 |
| **Stage E: RULrepeat 头** | 动作条件化 RUL 预测头，作为状态编码器辅助损失与动作保守筛选 | `ActionConditionedRULPredictor`（随机森林双头模型）已就绪，有单元测试 | 需在 P2D 样本生成时注入全寿命 repeat 仿真标签，完成实际拟合与校准 |
| **Stage F: 实测闭环** | 少量实测样本校准残差，评估策略排序一致性与回放误差 | `evaluation/replay.py` 已实现 RMSE/MAE 及 Spearman 排序相关性检验 | 需接入实验设备（如 Land/Arbin）的真实 CSV/MPR 数据加载清洗管道 |

---

## 5. 需求补充与确认清单

为加速下一阶段的工程实现，请用户根据实际条件提供或确认以下关键需求：

1. **目标电芯选型与实测数据**：
   - 当前仿真基于 Oxford Kokam (0.740 Ah)。如需切换至其他商业电芯（如 LG M50T, XJTU, 或自测小软包），请提供目标电芯名义参数（容量、标称电压、工作温区）；
   - 若已有少量实测充电（I-V-T）及低倍率诊断容量数据，请放置于 `data/`，我们将编写专用解析器对接 `summary_row_to_lifecycle_state`。
2. **离线 P2D 采样任务启动**：
   - 是否授权启动 Slurm 批量采样脚本，在集群多核节点上运行 PyBaMM DFN 批量仿真，构建用于 Stage C 代理模型拟合的百万级状态转移数据集？
3. **策略训练算法选型**：
   - 强化学习算法是否优先采用 **SAC-Lagrangian**（处理时间与安全硬约束更自然）还是 **PPO + Cost Critic**？
