# BetaBattery 项目总体说明

BetaBattery 面向锂离子电池早期寿命建模、剩余寿命预测和充电策略优化，目标是把可解释的物理退化建模与数据驱动预测、强化学习控制连接起来。项目当前以公开电池老化数据为入口，先用早期循环与诊断数据识别电池退化相关的超参数，再把这些超参数、早期循环特征、充电参数和 RUL 标签组合成可解释的预测器，最后在特定电池上使用在线 RUL 早期预测模块驱动强化学习，动态优化分段充电参数。

整体思路不是直接用黑箱模型从循环数据预测寿命，而是先通过物理模型约束电池退化状态，再将物理可解释量作为机器学习和控制模块的输入。这样可以让寿命预测结果同时具备数据拟合能力和退化机理含义，并为后续充电策略优化提供更稳定的状态表示。

## 1. 项目背景

锂离子电池的循环寿命受充电倍率、温度、SOC 区间、材料副反应、锂沉积、SEI 膜增长和活性材料损失等因素共同影响。传统经验模型通常依赖完整寿命数据，难以及早给出可靠的 RUL 预测；纯数据驱动模型虽然能够拟合早期循环曲线，但在跨电池、跨工况泛化时容易受到数据分布变化影响。

BetaBattery 采用三层结构解决这个问题：

1. 使用基于 PyBaMM 的电化学退化模型模拟电池老化过程，并通过 SBI 或代理模型反演识别关键退化参数。
2. 使用早期循环数据、反演得到的物理超参数、充电参数和 RUL 构建预测器，使 RUL 估计同时包含实验特征和物理解释。
3. 将 RUL 预测模块接入强化学习环境，在电池使用早期就在线评估不同充电参数对寿命和充电速度的影响，从而优化充电策略。

当前主数据集为 `data/Oxford_Kokam/cleaned`，重点条件为 `40T_DriveCycle_Oxford_Kokam_cell_1`。仓库也保留了 LG M50 和 CALCE 数据处理入口，用于后续扩展。

## 2. 总体技术路线

```text
公开电池循环数据
        |
        v
早期循环与 RPT 诊断特征提取
        |
        v
SBI / 代理模型校准 PyBaMM 退化参数
        |
        v
电池超参数 + 早期循环特征 + 充电参数 + RUL 标签
        |
        v
可解释 RUL 神经网络预测器
        |
        v
在线 RUL 预测模块
        |
        v
强化学习优化分段充电 C-rate
```

这里的“电池超参数”指由物理退化模型识别得到的参数，例如 SEI 生长、锂沉积、LAM、裂纹扩展和扩散活化能相关参数。这些参数不是普通神经网络权重，而是与电池退化机理对应的可解释状态描述。

## 3. 第一阶段：基于 SBI 的电池超参数识别

第一阶段使用早期电池循环数据和 RPT 诊断数据识别电池的退化超参数。项目当前实现了两类校准路径：

- `src/calibration/sbi_engine.py`：基于 SBI 的参数采样、仿真、后验估计和加权损失筛选。
- `src/calibration/run_surrogate_calibration.py`：代理模型优先的校准流程，先批量采样退化参数并运行完整 PyBaMM 协议，再训练前向代理模型，最后反演与实验 RPT 特征最匹配的参数。

当前物理模型使用 PyBaMM DFN 模型、`OKane2023` 退化参数集和 Oxford Kokam 电池几何近似。校准向量来自 `configs/calibration_spec.json`，包含 9 个关键退化参数：

- SEI 锂扩散率
- 内外层 SEI 偏摩尔体积
- SEI 生长活化能
- 死锂衰减常数
- 锂沉积反应速率常数
- 正极 LAM 速率
- 负极 LAM 速率
- 负极裂纹速率因子
- 负极扩散活化能

Oxford 当前使用的 RPT 特征包括：

- `SOH`：1C 诊断放电容量相对初始容量的比例
- `LLI`：锂库存损失
- `LAM_NE`：负极活性材料损失
- `LAM_PE`：正极活性材料损失

这些特征由仿真摘要和实验摘要对齐后构成 SBI 或代理模型的观测向量。损失函数对 CP1 及后续 checkpoint 计算加权百分比误差，CP0 作为初始状态锚点，不参与平均损失。

## 4. 第二阶段：可解释 RUL 预测器

第二阶段的目标是构建一个带解释性的 RUL 预测器。输入不只包含早期循环统计特征，还包含第一阶段识别出的物理退化超参数和充电参数，从而让预测器能够回答“为什么该电池寿命更短或更长”。

推荐的预测器输入包括：

- 早期循环特征：容量衰减斜率、内阻增长斜率、容量相对变化、内阻相对变化。
- 物理超参数：SBI 或代理模型识别出的 SEI、锂沉积、LAM、裂纹和扩散相关参数。
- 充电参数：不同 SOC 分段下的 C-rate、目标 SOC、温度或协议标识。
- 状态特征：SOH、温度、累计 throughput、诊断 checkpoint 编号等。
- 标签：RUL 或达到 EOL 阈值前剩余循环数。

当前代码中的 `src/rul_prediction/` 已实现早期寿命特征提取和基线预测器：

- `features.py` 从容量、内阻和循环编号中提取容量衰减与内阻增长特征。
- `models.py` 提供 Gaussian Process Regressor 和 Random Forest Regressor 两种基线模型，并在 GPR 路径返回预测均值与不确定性。

总体研究目标是在该基线之上扩展可解释神经网络预测器。例如可以采用多分支结构：一个分支处理早期循环序列，一个分支处理物理超参数，一个分支处理充电协议参数，最后通过注意力权重、特征归因或单调约束输出 RUL。这样既保留神经网络的非线性表达能力，又能通过物理参数和特征贡献解释寿命变化来源。

## 5. 第三阶段：基于数字孪生与安全屏障的强化学习充电优化 (AlphaLIB MVP)

第三阶段在特定电芯上运行全生命周期强化学习控制模块。根据张老师架构建议（`docs/comments_by_zhang/alphaLIB_digital_twin_rl_mvp.md`），系统从传统的经验公式分段环境演进为基于数字孪生后验估计的全生命周期 CMDP 环境：

### 5.1 全生命周期闭环环境 (`LifecycleBatteryChargingEnv`)
- **动作协议**：动作包含三段 C-rate 与 CV 截止电流 `a_t = [C1, C2, C3, Icut]`，单步执行 0%→100% 完整充电协议。
- **状态空间**：扩展为 10 维孪生后验量 `[SOH, R, T, throughput, LLI, LAM_NE, LAM_PE, SOH趋势, R趋势, 不确定度]`。
- **硬约束与安全屏障 (`SafetyShield`)**：固定参考充电时间 $\tau_{\text{ref}}$，强制满足 $|t_{\text{charge}} - \tau_{\text{ref}}| \le \epsilon$；实时拦截并修正违反温度上限、截止电压或析锂边界的候选动作。
- **即时奖励**：采用增量寿命损伤 $r_t = -d_{\text{life}}(t)$，由长期 Damage Critic 学习累积衰减期望，避免任意多目标加权引起的策略退化。

### 5.2 历史基线环境 (`BaselineBatteryChargingEnv`, 归档)
- 保留原 `src/rl/env.py` 中基于三段经验衰减公式的基准环境 `BaselineBatteryChargingEnv`（别名 `BatteryChargingEnv`），动作仅控制 3 段 C-rate，用于历史算法基线对照。


## 6. 关键模块说明

| 路径 | 作用 |
| --- | --- |
| `configs/calibration_spec.json` | 退化参数搜索空间和物理参数映射 |
| `configs/degradation_config.json` | PyBaMM 模型、退化机制和实验协议配置 |
| `configs/rpt_short.json` / `configs/rpt_long.json` | Oxford RPT 诊断协议定义 |
| `configs/rl_config.json` | 强化学习环境的 C-rate 范围、奖励权重和训练参数 |
| `configs/rl_lifecycle_config.json` | 闭环生命周期环境（动作、状态、不确定度、约束）配置 |
| `configs/state_schema.json` | 统一 state/action/constraint/risk 字段契约 |
| `configs/constraints_config.json` | deadline/温度/电压/析锂约束参数 |
| `configs/posterior_sampling_config.json` | twin 后验噪声与采样设置 |
| `src/degradation/simulator.py` | 构建 PyBaMM 老化协议、运行仿真、提取退化特征 |
| `src/calibration/sbi_engine.py` | SBI 校准、特征裁剪、加权损失和后验参数筛选 |
| `src/calibration/run_surrogate_calibration.py` | 批量采样、训练前向代理模型、反演参数并验证 |
| `src/rul_prediction/features.py` | 从早期循环中提取容量和内阻趋势特征 |
| `src/rul_prediction/models.py` | RUL 预测基线模型 |
| `src/rl/env.py` | 分段 C-rate 强化学习环境 |
| `src/lifecycle/contracts.py` | 闭环训练统一样本契约（state/action/constraint/risk/uncertainty） |
| `src/twin/posterior.py` | twin 后验状态与残差更新 |
| `src/transition_model/model.py` | 动作条件化一步状态转移与风险/不确定度输出 |
| `src/control/safety.py` | deadline/温度/电压/析锂约束安全屏障 |
| `src/evaluation/replay.py` | twin 回放一致性与策略排序一致性评估 |
| `process_oxford_kokam.py` | Oxford Kokam 原始数据清洗 |
| `process_lg_m50.py` | LG M50 原始数据清洗 |
| `process_calce.py` | CALCE 原始数据清洗 |

## 7. 当前实现状态

已经实现或正在维护的部分包括：

- Oxford Kokam 数据清洗和 RPT checkpoint 对齐。
- PyBaMM DFN 退化仿真流程。
- 基于 SBI 和代理模型的退化参数识别流程。
- 多 checkpoint 特征向量、特征裁剪和加权损失函数。
- 早期容量/内阻趋势特征提取。
- GPR 和随机森林 RUL 预测基线。
- Gymnasium 格式的分段充电强化学习环境。
- Slurm 脚本，用于 CPU 批量采样、GPU 代理模型训练和可视化验证。

仍需进一步完善的研究模块包括：

- 将 SBI 识别出的物理超参数正式并入 RUL 训练数据表。
- 实现面向 RUL 的可解释神经网络预测器。
- 把 RUL 预测器接入强化学习环境的状态或奖励函数。
- 在同一电池的在线滚动窗口中更新 RUL 估计，并评估策略稳定性。
- 在不同电池、不同温度和不同充电协议下验证泛化能力。

## 8. 典型运行流程

准备环境：

```bash
conda activate pp
export PYTHONPATH=src
```

清洗 Oxford Kokam 数据：

```bash
python process_oxford_kokam.py
```

采样 PyBaMM 仿真数据并保存代理模型训练样本：

```bash
SIMULATIONS=200 \
JOBS=8 \
FOLDERS=40T_DriveCycle_Oxford_Kokam_cell_1 \
MAX_CHECKPOINTS=all \
SOLVER=idaklu \
SHARD_INDEX=0 \
SHARD_COUNT=1 \
sbatch -w c10 slurm/sampling_cpu.sbatch
```

训练代理模型、反演退化参数并进行完整 PyBaMM 验证：

```bash
sbatch slurm/train_validate_gpu.sbatch
```

运行单元测试：

```bash
pytest -q
```

## 9. 输出与评估

代理模型校准输出通常位于 `results/surrogate_calibration/`，包括：

- `sample_shards/`：有效 PyBaMM 仿真样本，保存 `theta_train` 和 `x_train`。
- `surrogate_forward_model.pt`：前向代理模型权重和归一化统计量。
- `surrogate_training_data.npz`：代理模型训练数据和训练损失。
- `index.html` / `sample_index.json`：采样与可视化结果索引。
- 可视化图像和 JSON provenance：用于检查单个参数向量的仿真轨迹。

RUL 预测器需要重点评估：

- RUL MAE / RMSE
- EOL 提前预警误差
- 预测不确定性校准
- 不同电池和不同工况上的泛化误差
- 物理超参数对预测结果的解释贡献

强化学习模块需要重点评估：

- 平均充电时间
- 累计 SOH 损失
- 预测 RUL 保持率
- 策略在不同初始 SOH、温度和内阻状态下的稳定性
- 与固定 CC-CV 或固定分段 C-rate 策略的对比

## 10. 项目定位

BetaBattery 的核心定位是一个“物理校准 + 可解释寿命预测 + 在线充电控制”的研究框架。SBI 负责从早期循环中识别具有物理含义的电池超参数；RUL 预测器负责把早期数据、超参数和充电协议映射到寿命估计；强化学习模块负责在特定电池上利用该寿命估计在线选择更优充电参数。

当前仓库已经具备物理校准、RUL 基线和 RL 环境雏形。下一步的关键工作是打通三者的数据接口，使物理超参数真正成为 RUL 预测和 RL 控制中的在线状态变量。
