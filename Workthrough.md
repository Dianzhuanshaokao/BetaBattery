# 当前任务

## Issue #31 · Stage A 首版数字孪生

- **现行路径**。主检出用于 Stage A。沿用有效 11D 初始化和同芯原生 RPT 热续接，接入 CCCV 专用 7D 辨识后，按各芯名义 M/D/H 回放下一 RPT。先使用容量及 Q–V，其他通道按可用性纳入。开发期以 5 mAh 为容量误差目标，报告整芯留出的 MAE、达标比例和超差个例。训练尚未启动。
- **起点与模型**。P1 六芯起点和来源记录见 [Stage A 结果索引](results/MSCC/README.md#issue-31-stage-a-cccv-与-p1)。主检出保留 `SBI_0.1C`，MSCC 热加载与 N8/v5 分属各自工作树。[模型分布与恢复](model/README.md)
- **阶段交接**。Codex 完成文档和资产收尾，Lead A 参与核定保留边界。后续由主控承接 CCCV 7D 训练方案。P1 按原规则结束，`test=[22,43,66]` 封存，`release_ready=false`。[P1 结论](Achieve.md) · [Issue #31 签认](https://github.com/Dianzhuanshaokao/BetaBattery/issues/31#issuecomment-7316106846) · [Issue #30 签认](https://github.com/Dianzhuanshaokao/BetaBattery/issues/30#issuecomment-7316104536)
