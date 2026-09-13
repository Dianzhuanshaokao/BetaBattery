# Issue #4：Gate 门槛建立前的 P2D、代理模型、RL 与评估链路缺陷

## 摘要

在 Gate 0/1/2A 门槛建立之前，项目的 P2D 生命周期标签、析锂/电压安全标签、MSCC 协议、代理模型配置、数字孪生更新、强化学习奖励与 Stage F 评估存在系统性不一致。若不先完成本 Issue 的 P0 修复，后续代理模型训练、SafetyShield 学习、SAC 训练和策略排名都缺少可信的物理监督，现有训练曲线、策略权重和评估报告不能作为安全策略或寿命结论。

本 Issue 汇总历史问题，不代表其中每项都仍存在于当前 Gate 2B 实现；关闭条件必须以代码、测试、数据审计和可追溯报告共同证明。

## P0：必须先修复

### 1. P2D 生命周期标签仍使用经验公式

PyBaMM 虽然提供 LLI、LAM、温度等物理量，但单循环 SOH 损失仍由手工系数构造：

```python
(d_lli * 5.5 + d_lam_ne * 0.25) * thermal_factor + dead_li_loss
```

电阻也使用人工 `kappa_sei`、面积和倍率 `5.0` 换算。位置：`src/degradation/data_factory.py`（历史实现约第 270 行）。

这与项目“彻底消除代数经验近似”的规范冲突。因此当时的 Stage F 只能称为“DFN 瞬态 + 经验寿命映射”，不能称为纯 P2D 生命周期裁判。

**验收标准**

- SOH、寿命损失和电阻标签直接由可追溯的 PyBaMM/P2D 状态或经明确校准的物理观测定义产生；
- 删除或 fail-closed 拦截经验多项式/手工寿命回退；
- 提供单循环和多循环一致性测试，证明标签不是由隐藏经验系数生成。

### 2. 600 条数据没有析锂或有效电压违背样本

历史数据统计为：

- `risks[:, plating_risk]` 全部为 0；
- `eta_plating` 的 600 条样本全部固定为 `+0.05 V`；
- 电压 600 条全部为 `4.2 V`；
- 最高温度仅约 `308.15 K`，低于 `318.15 K` 限制。

根因是找不到 PyBaMM 析锂变量时静默填入 `+0.05 V`。位置：`src/degradation/data_factory.py`（历史实现约第 227 行）。

结果是温度、电压、析锂三个 Cost Critic 几乎没有正例，SafetyShield 未经过危险边界训练；所谓“零析锂违背”主要反映标签恒为安全值，而不是策略真实安全。

**验收标准**

- 所需析锂、电压、温度变量缺失时立即失败，不得填充安全常数；
- 数据集必须同时包含正/负析锂过电位、非零析锂风险、有效电压和温度边界样本；
- 审计报告必须给出各安全通道的正例/负例计数、范围和分层覆盖。

### 3. MSCC 协议与四段契约冲突

规范声称四段分别覆盖 0–20%、20–40%、40–60%、60–80% SOC；历史实现按理论时长执行四段后，又增加一次“以 C4 继续到 4.2 V”，最后进入 CV。位置：`src/degradation/data_factory.py`（历史实现约第 37 行）。

实际协议为：

```text
4 个定时 CC 段 + 不定长度 C4 段 + CV
```

而不是文档中严格的四段协议，导致核心协议测试失败。

**必须明确选择一个契约**

- 推荐：前三个边界固定为 20/40/60% SOC，C4 从 60% 持续到 `V_upper`，然后 CV；动作仍为 4D，但不再宣称 C4 严格止于 80%；
- 备选：严格在 80% 切换 CV，但必须解决端电压尚未到 4.2 V 时的控制连续性，不得制造电压跳变。

**验收标准**

- `build_charge_steps`、PyBaMM Experiment、状态/动作契约和文档采用同一协议定义；
- 测试覆盖实际 SOC 边界、4.2 V 转 CV、CV 截止电流和 1C 放电；
- 充电步骤数量和每步终止原因可从轨迹中审计。

### 4. 加载权重覆盖运行配置

Deep Ensemble 加载权重时，历史实现用 checkpoint 中的空 `config` 覆盖运行时配置。位置：`src/transition_model/deep_ensemble.py`（历史实现约第 372 行）。

当时权重内 `config={}`，实际推断使用默认 `I_cut=0.05 A`，而规范和运行配置要求 `0.15 A`。这会同时改变充电时间标签、安全屏障行为和策略比较条件。

**验收标准**

- checkpoint 配置与运行配置执行显式合并和冲突校验；
- `I_cut`、电压上限、动作边界、温度和模型版本不一致时 fail-closed；
- 加载后单步回归测试证明推断使用的是运行时冻结配置，而不是空 checkpoint 默认值。

### 5. 数字孪生残差跨时间尺度、跨字段注入

历史残差文件使用 `soh_pct`，RL 使用 `soh`；残差来自跨 checkpoint 的累计误差（LLI/LAM 约 `0.8–0.95%`），却被作为每个单循环的加性偏差注入。

此外，Twin 每步把代理预测同时作为 prior 和 observation，形成同一预测的自反馈，而非传感器/P2D 观测更新。所谓周期性 P2D anchor 也未调用 PyBaMM，而是从离线 `.npz` 随机抽取旧样本。位置：`src/rl/env.py`（历史实现约第 191 行）、`src/rl/train_agent.py`（历史实现约第 84 行）。

**验收标准**

- 统一字段名、单位、时间尺度和残差定义；区分单步残差、累计残差和后验状态；
- Twin observation 只能来自真实传感器或高保真 P2D anchor，不能把同一预测回灌为观测；
- anchor 调用链、采样时间、P2D 配置和 EMA 更新记录在 manifest 中；
- 残差注入有幅值、单位和漂移上限测试。

## P1：RL 设计与训练冲突

### 1. Actor 边界与物理边界不一致

`configs/rl_lifecycle_config.json` 历史 Actor 下界为 `[0.1, 0.1, 0.1, 0.1]`，而 SafetyShield 下界为 `[0.5, 0.5, 0.5, 0.4]`。Actor 可以长期输出必然被裁剪的动作，且 Actor 更新没有对投影求导，导致优化动作与环境执行/replay 动作不一致。

### 2. 离线和在线奖励语义不同

离线转移导入 replay 时奖励仅为 `-life_damage`（历史位置：`src/rl/replay_buffer.py` 约第 150 行）；在线环境使用 SOH、时间和温升的加权奖励。混合 replay 后 Q 值没有一致的 Bellman 目标。

### 3. 热奖励长期为零

Deep Ensemble 输出键为 `temperature_k`，在线奖励读取 `t_max_k`，缺失时回退 `298.15 K`。位置：`src/rl/env.py`（历史实现约第 197 行）。代理预测的热风险可能因此不进入奖励。

### 4. 时间目标与可行域不匹配

历史训练可行率始终为 `0%`，时间 Cost 约 `0.195 h`。SafetyShield 将动作推到上界仍无法进入 `1.15±0.08 h` 窗口；例如 `[2.0,1.5,1.0,0.6]` 被推到 `[3.0,2.5,2.0,1.5]` 后，代理仍预测 `1.394 h`。

这属于代理、截止电流和约束可行域不一致，不能靠增加训练步数解决。

### 5. 状态含义和归一化不清

10D 状态中的 LLI/LAM 不是普通 BMS 直接测量量，却被称为 Actor 的“宏观可测状态”。应改称“数字孪生后验状态估计”，并定义观测来源、更新频率和不确定度。

宏观状态和 6D privileged features 也缺少统一归一化契约：浓度约 `20,000`、SEI 约 `1e-15`、过电位约 `1e-2`，直接拼接会导致 Critic 数值条件恶化。

### 6. RUL tail value 只有声明，没有使用

训练脚本加载 RUL predictor 后没有调用预测器，也没有将 `V_tail` 写入截断目标。位置：`src/rl/train_agent.py`（历史实现约第 299 行）。

## P1：结果与报告不可信

- 历史训练曲线回报几乎恒定、可行率始终为 0，`best_actor.pt` 不能视为有效安全策略；
- Stage F 历史只真实运行 50 圈，随后线性外推到 2805、3330、3997 圈。位置：`src/evaluation/replay.py`（历史实现约第 436 行）；
- Attia 策略第 44 圈求解器失败却标记为 `reached_eol=true`，当时 SOH 仍为 `98.76%`。位置：`src/evaluation/replay.py`（历史实现约第 322 行）；
- `zero_violation_compliant` 只检查温度和析锂，忽略时间和电压；1C 策略有 50 次时间违背仍被标为 100% compliant。位置：`src/evaluation/replay.py`（历史实现约第 445 行）；
- JSON 显示 AlphaLIB 相对 1C 寿命为 `-29.82%`，Markdown 却写成寿命延长；报告宣称 AlphaLIB top-1，但表中 1C 外推寿命最高；
- 多次运行直接覆盖同名 artifact，没有数据 hash、配置快照、git commit、seed 和 model lineage，图、JSON、权重无法可靠追溯。

## P2：规范和工程卫生

- `configs/state_schema.json`（历史约第 15 行）仍定义 3D action；
- `src/transition_model/AGENTS.md` 仍声称动作是 `[C1,C2,C3,Icut]`，并称 analytical fallback 存在，与根规范和代码冲突；
- 多个单元测试仍使用 3D action、RUL 13D/19D 等旧契约；
- PyBaMM 采样曾在 GPU 节点运行但主要使用 CPU；Stage B 应使用 `CPUcompute` 数组，Stage C/D 神经网络训练独立使用 `GPUcompute`；
- 评估缺少失败隔离：求解器失败既被当作物理失效，又污染寿命和安全统计。

## 建议拆分

- `P0-physics-labels`：P2D 生命周期标签和 fail-closed 物理信号；
- `P0-protocol-contract`：MSCC/CCCV 协议和截止电流统一；
- `P0-config-lineage`：checkpoint、运行配置、数据 hash 和模型 lineage；
- `P0-twin-anchor`：真实 P2D anchor、残差时间尺度和观测来源；
- `P1-rl-contract`：动作边界、奖励、状态归一化和 RUL tail value；
- `P1-evaluation-integrity`：失败隔离、EOL 判定、零违背全通道统计和报告一致性；
- `P2-spec-hygiene`：旧 schema、AGENTS、测试和 Slurm 分区清理。

## 总体关闭条件

- [ ] P0 项均有对应实现、单元测试和至少一个真实 PyBaMM 集成测试；
- [ ] 物理标签审计覆盖正/负析锂、温度、电压和时间约束样本；
- [ ] 离线/在线 replay 奖励完全同义并有 Bellman 目标回归测试；
- [ ] 所有 Stage F 策略均以真实闭环 P2D 运行到 EOL，求解失败不伪装成 EOL；
- [ ] 报告中的数值、排序、合规率和图表由同一带 hash 的 manifest 生成；
- [ ] canonical `oxford_transitions_physics.npz` 只通过审计后的原子替换更新；
- [ ] 关闭前附上测试命令、数据/配置 hash、Git commit 和复现实验入口。
