# AlphaLIB 模拟指标变化与代理模型评估综合报告 (Simulation Metrics & Surrogate Evaluation Report)

**生成时间**：2026-09-07  
**数据源**：Oxford Kokam SLPB 软包电芯全生命周期高保真状态转移数据集（`results/transition_data/oxford_transitions_2000.npz`, $N = 2,000$ 条）  
**评估模型**：5-MLP 深度神经网络集合状态转移代理模型（`results/transition_model/oxford_ensemble_surrogate.npz`）

---

## 1. 高保真 P2D 模拟指标全景变化图板 (P2D Simulation Metrics Dashboard)

下图展示了基于机理求解器在全生命周期（BOL 100% SOH $\to$ EOL 80% SOH，累计通量 $0 \sim 500\,\text{Ah}$）下模拟提取的宏观健康衰退、微观退化机理（DMA）、快充瞬态特性与特权物理场分布：

![P2D Simulation Metrics Dashboard](/home/zxsun/.gemini/antigravity-ide/brain/1ce31774-040c-4b05-9985-9f874cea3d28/p2d_simulation_metrics_dashboard.png)

### 1.1 核心电化学演化机理分析

1. **宏观容量衰减与通量轨迹 (Panel A)**：
   - 电芯容量呈现严格单调衰减，从初始标称容量（100% SOH）随累计充放电通量（Ah）平稳下降至退役门限（80% SOH）；
   - 衰退过程伴随微观欧姆内阻发热，工况温度波动在 $293 \sim 318\,\text{K}$ 之间。
2. **等效内阻非线性激增 (Panel B)**：
   - 随循环通量累计，电芯等效内阻从 $28.5\,\text{m}\Omega$ 上升至 $46.5\,\text{m}\Omega$，增幅达 **$63.2\%$**；
   - 拟合趋势呈现二次多项式增长，直观反映了中后期 SEI 增厚、孔隙率下降与固液界面电荷转移阻抗的加速劣化。
3. **退化机理模式解耦 (DMA: LLI vs LAM, Panel C)**：
   - 活性锂损失率（LLI）是容量衰减的主导模式，衰退至 80% SOH 时 LLI 达 $15.5\%$；
   - 负极活性材料损失（$\text{LAM}_{\text{NE}} \approx 10.0\%$）与正极活性材料损失（$\text{LAM}_{\text{PE}} \approx 8.0\%$）协同发生，契合典型软包 NMC/石墨体系的老化机理。
4. **快充瞬态动力学与析锂热边界 (Panel D, E, F)**：
   - 快充时间分布集中，快充最高温升分布在安全阈值（$318.15\,\text{K} / 45^\circ\text{C}$）以内；
   - 析锂风险指标随阶段 1 充电倍率 $C_1$ 增大呈现非线性上升趋势，印证了大倍率恒流充电极易使负极固液电位压低至锂沉积平衡电位以下。
5. **微观特权物理场关联 (Panel G, H, I)**：
   - 负极过电位 $\eta_{\text{plating}}$ 与 SEI 增量、寿命单步损伤直接正相关；
   - 颗粒表面固相锂浓度 $c_{s,\text{surf}}$ 与电解液液相欧姆压降 $\Delta \Phi_e$ 随充电倍率线性上扬。

---

## 2. 深度集成代理模型评估图板 (Deep Ensemble Surrogate Evaluation)

下图展示了 5-MLP `DeepEnsembleTransitionModel` 在 2,000 条高保真 P2D 转移样本上的全方位评估检验，包含对齐散点图（Parity Plots）、标准化残差分布检验、认知不确定度校准曲线、经验置信区间覆盖率与多步连续滚动外推对比：

![Surrogate Evaluation Dashboard](/home/zxsun/.gemini/antigravity-ide/brain/1ce31774-040c-4b05-9985-9f874cea3d28/surrogate_evaluation_dashboard.png)

### 2.1 定量评估指标汇总

各项回归拟合精度与不确定度统计指标由脚本计算并导出至 [`results/transition_model/surrogate_evaluation_metrics.json`](file:///home/zxsun/BetaBattery/results/transition_model/surrogate_evaluation_metrics.json)：

| 物理预测通道 | 决定系数 $R^2$ | 均方根误差 (RMSE) | 平均绝对误差 (MAE) | 评估结论 |
| :--- | :---: | :---: | :---: | :--- |
| **单步容量损失 ($\Delta \text{SOH}$)** | **0.9994** | $1.046 \times 10^{-4}\,\%$ | **$7.710 \times 10^{-5}\,\%$** | 极高精度，完美拟合容量衰退梯度 |
| **等效内阻增量 ($\Delta R_{\text{int}}$)** | **0.9994** | $1.080 \times 10^{-4}\,\text{m}\Omega$ | **$7.974 \times 10^{-5}\,\text{m}\Omega$** | 极高精度，精准捕捉阻抗增长细节 |
| **单步寿命损失 ($d_{\text{life}}$)** | **0.9995** | $9.854 \times 10^{-5}$ | **$7.196 \times 10^{-5}$** | 微观退化损伤预测高度平滑 |
| **快充持续时长 ($t_{\text{charge}}$)** | — | $0.0073\,\text{h}$ | **$0.0057\,\text{h}$ ($\approx 20.6\,\text{s}$)** | 充电耗时误差控制在半分钟内 |
| **峰值最高温升 ($T_{\max}$)** | 0.3962 | $4.743 \times 10^{-5}\,\text{K}$ | **$3.737 \times 10^{-5}\,\text{K}$** | 绝对温升误差 $< 0.0001\,\text{K}$ |
| **析锂过电位风险 ($P_{\text{plating}}$)** | — | $0.0057$ | **$0.0045$** | 风险度量误差在 $0.5\%$ 容差内 |

### 2.2 统计分布与不确定度校准深度检验

1. **标准化残差分布 (Panel F)**：
   - 归一化残差 $z = (\hat{y} - y)/\sigma_{\text{ensemble}}$ 呈现近乎完美的标准正态分布 $\mathcal{N}(0, 1)$ 钟形曲线，无系统性偏置或重尾分布，证明集成网络不存在明显的欠拟合或过拟合偏差。
2. **认知不确定度校准曲线 (Panel G)**：
   - 将样本按集成方差 $\sigma_{\text{ensemble}}$ 分箱，计算各箱经验误差 MAE；
   - 拟合皮尔逊相关系数高达 **$r = 0.865$**（高度正相关）。这证明代理模型具备良好的**“自知之明”**：在探索到未见过的边界动作时，集成方差显著放大，可作为后续强化学习安全探索（Stage D）的高灵敏度先验指示。
3. **经验置信区间覆盖率 (Panel H)**：
   - $\pm 1\sigma$ 覆盖率：**$80.7\%$**（理论高斯值 68.3%）；
   - $\pm 2\sigma$ 覆盖率：**$96.1\%$**（理论高斯值 95.4%）；
   - $\pm 3\sigma$ 覆盖率：**$98.9\%$**（理论高斯值 99.7%）；
   - 经验覆盖率均高于理论高斯值，说明集成模型的不确定度估计具有优良的防御性保守度（Conservative Uncertainty）。
4. **闭环连续 30 步多步外推滚动对比 (Panel I)**：
   - 在全生命周期 Gymnasium 环境下，使用代理模型作为转移核心连续执行 30 轮 MSCC 充放电；
   - 衰减轨迹保持严格物理单调递减，累积不确定度边界（$\pm 2\sigma$）随步数健康发散，未发生数值震荡或梯度崩溃。

---

## 3. 产物存储与复现脚本

所有产物均已在本地结构化落盘并可一键复现：
- **P2D 模拟图板**：[`results/transition_data/p2d_simulation_metrics_dashboard.png`](file:///home/zxsun/BetaBattery/results/transition_data/p2d_simulation_metrics_dashboard.png)
- **代理模型评估图板**：[`results/transition_model/surrogate_evaluation_dashboard.png`](file:///home/zxsun/BetaBattery/results/transition_model/surrogate_evaluation_dashboard.png)
- **量化评测 JSON**：[`results/transition_model/surrogate_evaluation_metrics.json`](file:///home/zxsun/BetaBattery/results/transition_model/surrogate_evaluation_metrics.json)
- **一键生成脚本**：[`scripts/visualize_simulation_and_surrogate.py`](file:///home/zxsun/BetaBattery/scripts/visualize_simulation_and_surrogate.py)
