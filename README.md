# BetaBattery MSCC 仿真引擎

以 JOULE LG INR18650-MJ1、25°C 为基础，将 **11D 等效初态与 7D 退化模型**组织为真实 P2D 多阶段恒流充电（MSCC）引擎，并提供最小 Gymnasium 环境，为后续强化学习准备基础仿真能力。

均质模型与现实存在差距；引擎侧重协议事件、状态连续性、物理量与失败记录。真实曲线拟合不作为引擎开发前置条件，也不用于证明参数真值。

## 路线与架构

1. **物理输入与准备态**：加载同源cell/RPT的11D初态、显式7D参数及机理/储液池假设；真实放电至低压终点，再充至10% SOC。
2. **MSCC协议与P2D引擎**：按SOC事件执行四段恒流、尾段CC/CV及返回10%的放电，保存原生状态和轨迹。
3. **最小环境**：封装reset/step、动作、观测和终止；提供原始充电时间、退化与违规信息，奖励保持禁用。
4. **后续扩展**：在引擎与环境基础上生成P2D数据，再开发代理、belief、安全控制和RUL；最终由独立P2D比较策略。

数据流为 **11D + 7D → 准备态 → MSCC P2D引擎 → Gymnasium交互 → 后续学习与控制**。同一准备态可供不同动作分叉，各分支独立连续演化。

## 协议与环境边界

- 额定容量3.5 Ah同时用于SOC计量及倍率换算；SOC以实际低压放电终态为零点，通过净充入电量计量，不按衰减容量重新归一化。
- 动作为 `[C1,C2,C3,C4]`，SOC分段为10→20→40→60→80%；倍率下限为 `[0.5,0.5,0.5,0.5]`，上限为 `[2,2,1.5,1]`。
- 80%后以C4继续至4.2 V，再CV；90% SOC或0.175 A先到即停。80%前达到4.2 V报告不可行。
- MSCC后以1C放电回10%，保持电化学及退化状态；准备和放电的耗时/退化分列，不额外静置。
- 首版为25°C等温开发环境，不提供热安全结论；reward为0且明确标注奖励未启用。belief、SafetyShield、策略训练、代理训练与RUL属于后续扩展。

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

MSCC入口和参数用法随接口交付登记；基础11D/7D工具可通过 [scripts/sbi_0p1c.py](scripts/sbi_0p1c.py) 与 [区间前向CLI](scripts/joule_mj1_7d_interval_pilot.py) 查看。既有M/D/H工具不能代替MSCC环境。

## 文档索引

| 文档 | 用途 | 链接 |
| --- | --- | --- |
| 分支要求 | 科学合同、接口和工程规则 | [AGENTS.md](AGENTS.md) |
| 当前任务 | 开发步骤、依赖和未决事项 | [Workthrough.md](Workthrough.md) |
| 成果摘要 | 交付物、实测证据和限制 | [Achieve.md](Achieve.md) |
| 退化模块要求 | 参数和P2D模块边界 | [src/degradation/AGENTS.md](src/degradation/AGENTS.md) |
| 强化学习要求 | 环境及后续学习边界 | [src/rl/AGENTS.md](src/rl/AGENTS.md) |
| 结果索引 | 11D/7D输入和运行证据 | [results/README.md](results/README.md) |
| 模型索引 | 权重组织与加载材料 | [model/README.md](model/README.md) |
