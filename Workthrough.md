# 当前任务

Stage A CCCV 闭环（验收定义见 [AGENTS.md](AGENTS.md#stage-a-cccv-闭环)）。Active Leader 为 Lead B。本隔离切片的 7D-C Builder 已交付，基线 `feat/cccv-engine @ 5800675`。下一步由主控安排跨家族盲审，再决定进入完整 M1–M2–M3 实跑。

## 已交付与验证

- 7D-C curated23 因果特征、纯 JSON ExtraTrees、quad-u Stage-2、legacy v1/7D-B/7D-C 加载兼容、CLI 接入、57 芯 Stage-1 LOO 与 18 折双 LOO 已实现。
- 最终指定 pytest：Slurm `59692`，`64 passed in 118.68s`；`git diff --check` 和 Python 编译检查通过。
- 全开发集与 pool_h 模型已拟合并校验。指标和边界见 [Achieve.md](Achieve.md) 与 [拟合报告](/home/zxsun/BetaBattery/results/CCCV/stage_a_7dc_closed_loop/seven_d_fit_report_7dc.json)。

## 边界

- 仅使用 split development 57 芯和 pool_h 的 p1_6/dev12 运行；validation/test 数据读取数为 0。
- 离线 double-LOO 数字来自四锚点 pool 插值，尚未运行完整 M1–M2–M3；默认 7D-B 与 `configs/` 未改，`parameter_truth_available=false`、`verdict_emitted=false`。
