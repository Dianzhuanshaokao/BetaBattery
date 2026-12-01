# BetaBattery Joule MJ1 数字孪生与 DFN 仿真

以 Joule LG INR18650-MJ1、25°C 为基础，用 **11D 有效初态与 7D 退化参数**驱动原生 DFN。Stage A 使用名义两段 CCCV 复现各芯 M/D/H 历史，已具备原生 RPT 热续接。首版单芯数字孪生待接入 CCCV 专用 7D 辨识。四段 MSCC 引擎及最小 Gymnasium 环境用于后续控制研究。模型随用途放在对应工作树，见[模型索引](model/README.md)。

均质模型与现实存在差距；引擎侧重协议事件、状态连续性、物理量与失败记录。真实曲线拟合不作为引擎开发前置条件，也不用于证明参数真值。

## MSCC 路线与架构

1. **物理输入与准备态**：加载同源cell/RPT的11D初态、显式7D参数及机理/储液池假设；真实放电至低压终点，再充至10% SOC。
2. **MSCC协议与P2D引擎**：按SOC事件执行四段恒流、尾段CC/CV及返回10%的放电，保存原生状态和轨迹。
3. **最小环境**：封装reset/step、动作、观测和终止；提供原始充电时间、退化与违规信息，奖励保持禁用。
4. **终点RPT条件推断与映射**：在固定7D和原生端点上下文中准备完整11D候选，按显式映射处理候选与原生场的关系，再接入新协议；与不改原生场的热续接区分。
5. **后续扩展**：在引擎与环境基础上生成P2D数据，再开发代理、belief、安全控制和RUL；最终由独立P2D比较策略。

数据流为 **11D + 7D → 准备态 → MSCC P2D引擎 → Gymnasium交互 → 后续学习与控制**。同一准备态可供不同动作分叉，各分支独立连续演化。

## MSCC 协议与环境边界

- 额定容量3.5 Ah同时用于SOC计量及倍率换算；SOC以实际低压放电终态为零点，通过净充入电量计量，不按衰减容量重新归一化。
- 动作为 `[C1,C2,C3,C4]`，SOC分段为10→20→40→60→80%；倍率下限为 `[0.5,0.5,0.5,0.5]`，上限为 `[2,2,1.5,1]`。
- 四段恒流是 10–20% 用 C1、20–40% 用 C2、40–60% 用 C3、60–80% 用 C4。到 80% SOC，或任一恒流段先到 4.2 V，就转为 4.2 V 恒压，直到电流小于 0.05C（0.175 A）。没有 90% SOC 限制。80% 前到 4.2 V 进入恒压，不是协议不可行。
- MSCC后以1C放电回10%，保持电化学及退化状态；准备和放电的耗时/退化分列，不额外静置。
- 首版为25°C等温开发环境，不提供热安全结论；reward为0且明确标注奖励未启用。belief、SafetyShield、策略训练、代理训练与RUL属于后续扩展。

## 参数来源与结果解释

- RPT100没有前一相邻RPT区间，动力学可用注册三角先验众数作为明确标注的技术控制；不能把100→200后验当作RPT100之前已经识别的历史参数。
- 从某次 RPT 向未来仿真时，物理因果链先恢复并继承上一 RPT 的真实原生电化学状态与当期有效 **11D 状态**（或在尚未启用 11D 条件推理时由 `SBI_0.1C` 快照冷启动），再在此既有历史基础上辨识 **7D 退化参数**，随后按新工况协议（如 MSCC 或由 M/D/H 改写后的四段恒流倍率）前向推演并结束于两 mode 名义 RPT（可选导出下一阶段原生检查点）。`R_f` 是 5 nm 参考厚度下的等效膜电阻。在已采集 MJ1 离线数据上可联合历史训练 11D/7D 摊销模型，但在真实电芯在线运行时仅在每次 RPT 完成后按实测更新辨识器（见 [#29](https://github.com/Dianzhuanshaokao/BetaBattery/issues/29) 与 [AGENTS.md §5.2](AGENTS.md#52-端点映射与条件sbi)）。恒定 SEI 快照的旧 11D 不能代替新前向模型下的后验。log10 后验均值不同于物理参数均值，也不同于先验众数。
- SEI厚度、裂纹几何、初始镀锂/死锂、储液池、润湿/干池及机械LAM账本初值属于另设机理隐态假设，不是11D/7D后验附带辨识出的状态。热续接保留原生`c_s(x,r)`、活性物质体积分数字段及机理/账本状态，不将新theta重新写成均匀浓度场；已有原生终态可以直接作为新协议的续接起点。终点SBI的结果应用方式须与该状态保留边界区分。
- 显式端点映射将eps_s按比例缩放至候选体积加权均值，再按新权重对颗粒浓度加常数偏移，实现目标theta且保留原浓度梯度。其他锂池物质量保持，SEI厚度、孔隙体积及电解液浓度按现有本构一致变化，7D与L_SEI,ref不刷新；越界不裁剪。数学数组投影与原生模型适配的验证范围须分开说明。
- 初始物理镀锂浓度与`plating_state_scale_mol_m3`分别表示物理种子和数值尺度；solver、容差、网格与模型时长上限属于求解设置。复用内部配置的部分字段时，以实际工厂构造和运行inputs记录解释后端。
- 单批锂账残差、逐圈带符号合计和整段累计漂移分别报告；圈内抵消不能替代长期累计诊断。等温运行与单一路径通过不构成普适长程稳定或热安全结论。

完整科学与工程要求见 [AGENTS.md](AGENTS.md)。任务安排见 [Workthrough.md](Workthrough.md)，交付与实测结果见 [Achieve.md](Achieve.md)，这些内容不在本文件维护进度副本。

## 模块与目录

| 位置 | 职责 |
| --- | --- |
| `src/data_processing/` | Joule 原始 `0.1C Q-V` 与外源 Q-V 加载、特征编码及整芯划分 |
| `src/identification_11d/` | 协议无关 11D 辨识（`SBI_0.1C` 快照模型与端点条件 SBI 训练/评估/回放） |
| `src/identification_7d/` | 协议相关 7D 退化参数先验、MSCC 可辨识性预检、Track A SEI-2D 滤波与多区间闭环 |
| `src/mscc_simulation/` | P2D 湿润域物理引擎、名义 RPT、任意 RPT Mode A 热加载 / Mode B 冷启动向前仿真与 M/D/H 改写 |
| `src/transition_model/` | 转移模型合同、协议/模拟器审计工具与 Deep Ensemble |
| `src/twin/`、`src/lifecycle/`、`src/control/`、`src/rl/`、`src/rul_prediction/` | Twin 后验、21D 强类型生命周期契约、安全控制、最小 Gymnasium 环境与 RUL |
| `configs/` | 科学参数、11D/7D 合同与 [mscc_simulation.json](configs/mscc_simulation.json) |
| `scripts/`、`slurm/` | 统一 CLI 与 Slurm 执行模板 |
| `tests/` | 协议、物理接口、辨识、环境和 CLI 正式测试 |
| `data/LG_MJ1/` | Joule 原始数据、来源记录与标准化观测 |
| `data/VITO_MJ1/` | 来源隔离的后线只读证据 |
| `model/`、`results/` | 唯一模型权重与科学运行证据索引 |
| `slurm_logs/`、`scratch/` | 作业日志和临时产物 |
| `docs/` | 项目相关文献 |

## 环境与运行方式

使用项目pp环境，在仓库根目录设置：

```bash
conda activate pp
export PYTHONPATH=src:.
```

依赖与 pytest 配置见 [pyproject.toml](pyproject.toml)。耗时 P2D 与完整测试通过 CPUcompute 运行。各工作树通过 CLI 参数或 `BETABATTERY_DATA_DIR`、`BETABATTERY_RESULTS_DIR` 使用主检出的数据与结果目录。

- **Stage A 两段 CCCV**。区间前向接收同芯合格原生检查点和显式参数。[区间 CLI](scripts/joule_mj1_cccv_interval.py) · [P1 开发证据](results/MSCC/README.md#issue-31-stage-a-cccv-与-p1)
- **MSCC 任意 RPT 前向**。在 `worktrees/mscc_simulation` 运行，Mode A 使用该工作树的多 RPT 条件权重，Mode B 显式传入 Stage A 主检出的快照权重。支持 `--action` 或 `--mdh-protocol M|D|H`，默认以完整两 mode 名义 RPT 和检查点导出收尾。[运行 CLI](scripts/joule_mj1_adjacent_rpt_mscc.py) · [Slurm](slurm/joule_mj1_adjacent_rpt_mscc.sbatch) · [模型路径](model/README.md)
- **统一 11D (`SBI_0.1C`) 入口**：[scripts/sbi_0p1c.py](scripts/sbi_0p1c.py)（汇总原数据登记、准备、先验、区域探索、切分、仿真分片、训练、评价、闭环与 `pilot` 等 14 个子命令）。

## 终点条件与闭环接口入口

| 职责 | 入口 |
| --- | --- |
| 11D 端点观测、条件提取与映射请求 | [endpoint_sbi.py](src/identification_11d/endpoint_sbi.py)、[endpoint_condition.py](src/identification_11d/endpoint_condition.py) |
| 原生上下文、显式 mapper 契约与粒子数组投影 | [endpoint_state.py](src/mscc_simulation/endpoint_state.py) |
| Mode A 端点初始化、Mode B BOL/RPT 准备与尾段续接 | [endpoint_initial_state.py](src/mscc_simulation/endpoint_initial_state.py) |
| 端点候选数据生产与独立评价模块 | [joule_mj1_endpoint_sbi_dataset.py](scripts/joule_mj1_endpoint_sbi_dataset.py)、[endpoint_evaluation.py](src/identification_11d/endpoint_evaluation.py) |
| 共享跨 cell / 多 RPT 条件 11D 训练、评估与回放 | [joule_mj1_endpoint_sbi_shared.py](scripts/joule_mj1_endpoint_sbi_shared.py)、[数据CPU脚本](slurm/joule_mj1_endpoint_sbi_shared_dataset.sbatch)、[多RPT训练脚本](slurm/joule_mj1_endpoint_sbi_multi_rpt_train.sbatch)、[P2D回放CLI](scripts/joule_mj1_endpoint_posterior_replay.py) |
| MSCC 7D 可辨识性预检 | [joule_mj1_mscc_7d_precheck.py](scripts/joule_mj1_mscc_7d_precheck.py)、[数组脚本](slurm/joule_mj1_mscc_7d_precheck_array.sbatch)、[汇总脚本](slurm/joule_mj1_mscc_7d_precheck_aggregate.sbatch) |
| MSCC Track A SEI 2D 粒子滤波 | [joule_mj1_mscc_track_a.py](scripts/joule_mj1_mscc_track_a.py)、[数组脚本](slurm/joule_mj1_mscc_track_a_array.sbatch)、[汇总脚本](slurm/joule_mj1_mscc_track_a_aggregate.sbatch) |
| 任意 RPT 热加载/冷启动 MSCC 向前仿真 | [joule_mj1_adjacent_rpt_mscc.py](scripts/joule_mj1_adjacent_rpt_mscc.py)（实现于 [arbitrary_rpt_runner.py](src/mscc_simulation/arbitrary_rpt_runner.py)） |
| RPT 门控多区间滚动双闭环编排 | [joule_mj1_mscc_closed_loop.py](scripts/joule_mj1_mscc_closed_loop.py)、[CPU脚本](slurm/joule_mj1_mscc_closed_loop.sbatch)（实现于 [mscc_closed_loop.py](src/identification_7d/mscc_closed_loop.py)） |

共享跨cell试验配置见[专用合同](configs/joule_mj1_endpoint_sbi_shared.json)与[多RPT合同](configs/joule_mj1_endpoint_sbi_multi_rpt.json)：原生微分状态按scale/reference还原，连续条件只用训练cell等权fit的冻结变换，cell身份仅作group/provenance。共享模型的代码与实际运行状态见[成果摘要](Achieve.md)。

接口调用链为`EndpointRPTCondition → build_endpoint_state_mapping_request → 显式mapper`。未提供mapper时明确报未实现；数组投影组件返回建议初值与颗粒锂差额，不创建已求解Solution。模型权重唯一保留在`model/11D/`，运行报告由`results/MSCC/`索引引用。实际适配与验证情况见[Achieve.md](Achieve.md)。

## 文档索引

| 文档 | 用途 | 链接 |
| --- | --- | --- |
| 分支要求 | 科学合同、接口和工程规则 | [AGENTS.md](AGENTS.md) |
| 当前任务 | 开发步骤、依赖和未决事项 | [Workthrough.md](Workthrough.md) |
| 成果摘要 | 交付物、实测证据和限制 | [Achieve.md](Achieve.md) |
| 配置规范 | 有效合同目录与 MJ1/RPT 语义 | [configs/AGENTS.md](configs/AGENTS.md) |
| 强化学习要求 | 环境及后续学习边界 | [src/rl/AGENTS.md](src/rl/AGENTS.md) |
| 数字孪生要求 | 后验、Belief 与 Track A 接口 | [src/twin/AGENTS.md](src/twin/AGENTS.md) |
| 结果索引 | 11D/7D输入和运行证据 | [results/README.md](results/README.md) |
| 模型说明 | 模型发布清单、微调指南与加载推理说明 | [model/README.md](model/README.md) |
