# 成果与验证摘要

## 可复用基础

| 交付物 | 入口 | 已有证据与边界 |
| --- | --- | --- |
| 11D SBI 与 RPT 等效初态 | [11D 结果索引](results/11D/README.md)、[模型索引](model/README.md) | 401 条已编码 RPT 的描述性闭环；提供等效初态和特征，无真实参数真值 |
| 7D 机理与参数 prior | [退化模块要求](src/degradation/AGENTS.md)、[先验来源索引](results/7D/degradation_priors/README.md) | prior、参数映射及前向组件作为建模基础；未知隐态和储液池保留显式假设 |
| corrected 区间条件模型与 P2D 比较 | [区间结果](results/7D/interval_posterior/formal_seed7_corrected/README.md)、[模型索引](model/README.md) | 训练2540行，best epoch 8；324项中293通过、24项Q–V超限、3项执行失败、4项excluded；全范围未通过 |

上述结果用于 MSCC 引擎开发，不能据曲线误差通过证明参数正确、可辨识或真实寿命重放成立。MSCC 引擎和新强化学习基础环境尚无本轮实现或运行交付；代码目录和既有骨架不作为完成证据。

## 路线调整与 Issue 收尾

按用户决定，Issue [#7](https://github.com/Dianzhuanshaokao/BetaBattery/issues/7)、[#13](https://github.com/Dianzhuanshaokao/BetaBattery/issues/13)、[#14](https://github.com/Dianzhuanshaokao/BetaBattery/issues/14)、[#25](https://github.com/Dianzhuanshaokao/BetaBattery/issues/25)、[#26](https://github.com/Dianzhuanshaokao/BetaBattery/issues/26)、[#27](https://github.com/Dianzhuanshaokao/BetaBattery/issues/27)、[#28](https://github.com/Dianzhuanshaokao/BetaBattery/issues/28) 已关闭为 `closed/not_planned` 并回读确认。原因是方案调整及均质仿真与现实存在差距，后续专注 11D + 7D 基础上的 MSCC 引擎。原验收项不补记完成，已关闭方案不作为新方向前置依赖。

## 本轮文档整理

- 重写四份根文档，删除历史流水、旧授权、作业交接和重复状态叙述；保留科学合同、技术路线、必要成果与证据入口。
- AGENTS 只记录项目要求，README 只记录项目说明与路线；任务步骤在 Workthrough，成果与限制在本文件。
- 未变更源码、配置、科学参数、数据、模型权重或结果文件，未运行仿真/训练；未创建归档副本、临时脚本或目录。
- 验证：四份根文档的47个本地 Markdown 链接、标题结构、职责分离检查及 `git diff --check` 通过；11D/7D共18行参数表、固定物理量、MSCC/RL状态/动作与公式、SBI核心合同对照保留。纯文档改动未运行代码测试。
- 精简结果：Workthrough 从920行减至30行，Achieve 从864行减至27行；旧版本可查 Git，原科学结果与 `.claude/` 用户文件未动。

## 维护方式

本文件只保留仍有用途的成果摘要；详细运行指标和失败证据查看 [results 索引](results/README.md)，版本与退役文件查看 Git 历史，当前工作查看 [Workthrough.md](Workthrough.md)。

## MSCC开发准备

已创建`codex/mscc-engine`；用户确认真实P2D引擎+最小环境、四段协议、额定3.5 Ah SOC、25°C等温与reward禁用，以及两种动作各连续3圈的固定验证范围。分支AGENTS/README已围绕这些合同重写；worker与新数值结果尚待交付。此前文档精简结果保留，未改既有科学产物。
