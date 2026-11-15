# BetaBattery MSCC 仿真引擎

以 JOULE LG INR18650-MJ1、25°C 为基础，将 **11D 等效初态与 7D 退化模型**组织为真实 P2D 多阶段恒流充电（MSCC）引擎，并提供最小 Gymnasium 环境，为后续强化学习准备基础仿真能力。

均质模型与现实存在差距；引擎侧重协议事件、状态连续性、物理量与失败记录。真实曲线拟合不作为引擎开发前置条件，也不用于证明参数真值。

## 路线与架构

1. **物理输入与准备态**：加载同源cell/RPT的11D初态、显式7D参数及机理/储液池假设；真实放电至低压终点，再充至10% SOC。
2. **MSCC协议与P2D引擎**：按SOC事件执行四段恒流、尾段CC/CV及返回10%的放电，保存原生状态和轨迹。
3. **最小环境**：封装reset/step、动作、观测和终止；提供原始充电时间、退化与违规信息，奖励保持禁用。
4. **终点RPT条件推断与映射**：在固定7D和原生端点上下文中准备完整11D候选，按显式映射处理候选与原生场的关系，再接入新协议；与不改原生场的热续接区分。
5. **后续扩展**：在引擎与环境基础上生成P2D数据，再开发代理、belief、安全控制和RUL；最终由独立P2D比较策略。

数据流为 **11D + 7D → 准备态 → MSCC P2D引擎 → Gymnasium交互 → 后续学习与控制**。同一准备态可供不同动作分叉，各分支独立连续演化。

## 协议与环境边界

- 额定容量3.5 Ah同时用于SOC计量及倍率换算；SOC以实际低压放电终态为零点，通过净充入电量计量，不按衰减容量重新归一化。
- 动作为 `[C1,C2,C3,C4]`，SOC分段为10→20→40→60→80%；倍率下限为 `[0.5,0.5,0.5,0.5]`，上限为 `[2,2,1.5,1]`。
- 四段恒流是 10–20% 用 C1、20–40% 用 C2、40–60% 用 C3、60–80% 用 C4。到 80% SOC，或任一恒流段先到 4.2 V，就转为 4.2 V 恒压，直到电流小于 0.05C（0.175 A）。没有 90% SOC 限制。80% 前到 4.2 V 进入恒压，不是协议不可行。
- MSCC后以1C放电回10%，保持电化学及退化状态；准备和放电的耗时/退化分列，不额外静置。
- 首版为25°C等温开发环境，不提供热安全结论；reward为0且明确标注奖励未启用。belief、SafetyShield、策略训练、代理训练与RUL属于后续扩展。

## 参数来源与结果解释

- RPT100没有前一相邻RPT区间，动力学可用注册三角先验众数作为明确标注的技术控制；不能把100→200后验当作RPT100之前已经识别的历史参数。
- 从某次 RPT 向未来仿真时，物理因果链先恢复并继承上一 RPT 的真实原生电化学状态与当期有效 **11D 状态**（或在尚未启用 11D 条件推理的相邻区间按已冻结有效 11D 起点接续），再在此既有历史基础上辨识 **7D 退化参数**，随后按新工况协议（如 MSCC）前向推演。`R_f` 是 5 nm 参考厚度下的等效膜电阻。在已采集 MJ1 离线数据上可联合历史训练 11D/7D 摊销模型，但在真实电芯在线运行时仅在每次 RPT 完成后按实测更新辨识器（见 [#29](https://github.com/Dianzhuanshaokao/BetaBattery/issues/29) 与[接口契约](src/calibration/joule_mj1_7d_mscc_interval_contract.md)）。恒定 SEI 快照的旧 11D 不能代替新前向模型下的后验。log10 后验均值不同于物理参数均值，也不同于先验众数。
- SEI厚度、裂纹几何、初始镀锂/死锂、储液池、润湿/干池及机械LAM账本初值属于另设机理隐态假设，不是11D/7D后验附带辨识出的状态。热续接保留原生`c_s(x,r)`、活性物质体积分数字段及机理/账本状态，不将新theta重新写成均匀浓度场；已有原生终态可以直接作为新协议的续接起点。终点SBI的结果应用方式须与该状态保留边界区分。
- 显式端点映射将eps_s按比例缩放至候选体积加权均值，再按新权重对颗粒浓度加常数偏移，实现目标theta且保留原浓度梯度。其他锂池物质量保持，SEI厚度、孔隙体积及电解液浓度按现有本构一致变化，7D与L_SEI,ref不刷新；越界不裁剪。数学数组投影与原生模型适配的验证范围须分开说明。
- 初始物理镀锂浓度与`plating_state_scale_mol_m3`分别表示物理种子和数值尺度；solver、容差、网格与模型时长上限属于求解设置。复用内部配置的部分字段时，以实际工厂构造和运行inputs记录解释后端。
- 单批锂账残差、逐圈带符号合计和整段累计漂移分别报告；圈内抵消不能替代长期累计诊断。等温运行与单一路径通过不构成普适长程稳定或热安全结论。

完整科学与工程要求见 [AGENTS.md](AGENTS.md)。任务安排见 [Workthrough.md](Workthrough.md)，交付与实测结果见 [Achieve.md](Achieve.md)，这些内容不在本文件维护进度副本。

## 模块与目录

| 位置 | 职责 |
| --- | --- |
| `src/degradation/` | MJ1物理参数、MSCC协议、准备过程和P2D状态续接 |
| `src/rl/` | 最小Gymnasium环境与观测/终止接口 |
| `src/calibration/` | 11D/7D输入来源与既有区间基础工具 |
| `configs/` | 科学参数与显式运行设置 |
| `scripts/`、`slurm/` | CLI与CPUcompute执行入口 |
| `tests/` | 协议、物理接口、环境和运行记录的正式测试 |
| `data/LG_MJ1/` | Joule原始数据、来源记录与观测 |
| `data/VITO_MJ1/` | 来源隔离的后线数据 |
| `model/`、`results/` | 输入模型及科学运行证据，各保留唯一副本 |
| `slurm_logs/`、`scratch/` | 作业日志和临时产物 |
| `docs/` | 项目相关文献 |

## 环境与运行方式

使用项目pp环境，在仓库根目录设置：

```bash
conda activate pp
export PYTHONPATH=src:.
```

依赖与pytest配置见 [pyproject.toml](pyproject.toml)。耗时P2D与完整测试通过CPUcompute运行；模块和节点按实时情况核验。配置使用普通参数及明确路径，数据/结果可通过CLI参数或`BETABATTERY_DATA_DIR`、`BETABATTERY_RESULTS_DIR`指定，不复制历史大数组或权重到worktree。

MSCC 固定验证入口为 [scripts/joule_mj1_mscc.py](scripts/joule_mj1_mscc.py)，配置为 [configs/joule_mj1_mscc.json](configs/joule_mj1_mscc.json)，集群脚本为 [slurm/joule_mj1_mscc.sbatch](slurm/joule_mj1_mscc.sbatch)。RPT200研究配置见 [configs/joule_mj1_mscc_cell1_rpt200.json](configs/joule_mj1_mscc_cell1_rpt200.json)：`validation.branches[0].cycles`指定正整数循环数，`source.degradation.theta_log10`指定固定动力学均值，运行时不重新抽样。运行证据由 [MSCC结果索引](results/MSCC/README.md)维护。基础 11D/7D 工具仍可通过 [scripts/sbi_0p1c.py](scripts/sbi_0p1c.py) 与 [区间前向CLI](scripts/joule_mj1_7d_interval_pilot.py) 查看。既有 M/D/H 工具不能代替 MSCC 环境。

## 终点条件接口入口

| 职责 | 入口 |
| --- | --- |
| 端点观测、11D域检查与请求构造 | [joule_mj1_endpoint_sbi.py](src/calibration/joule_mj1_endpoint_sbi.py) |
| 原生上下文、显式mapper契约与粒子数组投影 | [joule_mj1_endpoint_state.py](src/degradation/joule_mj1_endpoint_state.py) |
| 原生初值、一致化及RPT tail→MSCC编排 | [joule_mj1_endpoint_initial_state.py](src/degradation/joule_mj1_endpoint_initial_state.py) |
| 端点候选数据生产 | [joule_mj1_endpoint_sbi_dataset.py](scripts/joule_mj1_endpoint_sbi_dataset.py)、[CPU脚本](slurm/joule_mj1_endpoint_sbi_dataset.sbatch) |
| 后验训练及工件加载 | [joule_mj1_endpoint_sbi_train.py](scripts/joule_mj1_endpoint_sbi_train.py)、[CPU脚本](slurm/joule_mj1_endpoint_sbi_train.sbatch) |
| 冻结模型的独立same-endpoint test | [joule_mj1_endpoint_sbi_generalization.py](scripts/joule_mj1_endpoint_sbi_generalization.py) |
| 固定切分NLL、采样诊断及真实Q–V draw0导出 | [joule_mj1_endpoint_sbi_evaluate.py](scripts/joule_mj1_endpoint_sbi_evaluate.py) |
| 后验候选的独立checkpoint验证 | [joule_mj1_endpoint_validation.py](scripts/joule_mj1_endpoint_validation.py) |
| 共享跨 cell 原生条件 388D→11D 全链入口 | [joule_mj1_endpoint_sbi_shared.py](scripts/joule_mj1_endpoint_sbi_shared.py)、[数据CPU脚本](slurm/joule_mj1_endpoint_sbi_shared_dataset.sbatch)、[P2D回放CLI](scripts/joule_mj1_endpoint_posterior_replay.py) |
| MSCC Track A SEI 2D 粒子滤波闭环 | [joule_mj1_mscc_track_a.py](scripts/joule_mj1_mscc_track_a.py)、[数组CPU脚本](slurm/joule_mj1_mscc_track_a_array.sbatch)、[汇总脚本](slurm/joule_mj1_mscc_track_a_aggregate.sbatch) |
| 任意相邻 RPT（200→300 等）7D+MSCC 热加载续接 | [joule_mj1_adjacent_rpt_mscc.py](scripts/joule_mj1_adjacent_rpt_mscc.py)（实现于 [src](src/degradation/joule_mj1_adjacent_rpt_mscc.py)） |
| 单端点长期 MSCC 连续运行入口 | [joule_mj1_endpoint_long_run.py](scripts/joule_mj1_endpoint_long_run.py)、[CPU脚本](slurm/joule_mj1_endpoint_long_run.sbatch) |
| MSCC 专属 7D 区间辨识与 Twin/预检接口契约（前置与 30–50 预检脚手架已落地） | [joule_mj1_7d_mscc_interval_contract.md](src/calibration/joule_mj1_7d_mscc_interval_contract.md) |

共享跨cell试验配置见[专用合同](configs/joule_mj1_endpoint_sbi_shared.json)：原生微分状态按scale/reference还原，连续条件只用训练cell等权fit的冻结变换，cell身份仅作group/provenance。共享模型的代码与实际运行状态见[成果摘要](Achieve.md)。

接口调用链为`EndpointRPTCondition → build_endpoint_state_mapping_request → 显式mapper`。未提供mapper时明确报未实现；数组投影组件返回建议初值与颗粒锂差额，不创建已求解Solution。原生适配、数据生产与训练通过上述独立入口执行；训练的epoch计数沿既有实现，每轮为一次优化器更新，完整train/validation逐对NLL须另行评价。模型权重唯一保留在`model/11D/`，运行报告由`results/MSCC/`索引引用。评价入口按完整验证集逐对NLL比较两个预算，并导出显式seed的draw0候选；原始flow域比例和有界采样统计分别报告。validation的continuation模式须显式传`--checkpoint`、`--endpoint-candidate`和新的`--output-dir`，Slurm使用`BETABATTERY_ENDPOINT_CHECKPOINT`与`BETABATTERY_ENDPOINT_CANDIDATE`。实际适配与验证情况见[Achieve.md](Achieve.md)。

## 文档索引

| 文档 | 用途 | 链接 |
| --- | --- | --- |
| 分支要求 | 科学合同、接口和工程规则 | [AGENTS.md](AGENTS.md) |
| 当前任务 | 开发步骤、依赖和未决事项 | [Workthrough.md](Workthrough.md) |
| 成果摘要 | 交付物、实测证据和限制 | [Achieve.md](Achieve.md) |
| 退化模块要求 | 参数和P2D模块边界 | [src/degradation/AGENTS.md](src/degradation/AGENTS.md) |
| 强化学习要求 | 环境及后续学习边界 | [src/rl/AGENTS.md](src/rl/AGENTS.md) |
| 结果索引 | 11D/7D输入和运行证据 | [results/README.md](results/README.md) |
| 模型说明 | 模型发布清单、微调指南与加载推理说明 | [model/README.md](model/README.md) |
