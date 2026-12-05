# Stage A CCCV 结果索引

同芯相邻 RPT 的同一次运行按[项目合同](../../AGENTS.md#stage-a-cccv-闭环)评分。M1 比较 11D 映射后模拟起点与实测起点，M2 检查百圈容量严格递减，M3 比较模拟终点与实测终点。M1、M3 的绝对误差均须小于 5 mAh。

## 已有证据

| 运行 | M1 | M2 | M3 | 证据范围 |
| --- | ---: | ---: | ---: | --- |
| [P1 六芯留一](../MSCC/joule_mj1_cccv_stage_a_uniform_native/p1_02_stage2/summary/stage2_summary.json) | 6/6 | 6/6 | 4/6 | RPT100 容量锚定及候选搜索的开发结果。M2 按该次报告口径，终点 MAE 2.985 mAh。 |
| [Phase 3 冻结开发运行](../MSCC/joule_mj1_stage_a_closed_loop/verify_summary.json) | 12/12 | 12/12 | 9/12 | 12 条区间均实际串接了条件 11D、CCCV 7D-B 和终点 RPT。联合 9/12，两组为 5/6、4/6，冻结整批验收未通过。 |
| [c29 四锚点开发对照](../MSCC/joule_mj1_stage_a_nonlinear_m3/c29_shape_comparison/shape_scoring_summary.json) | 4/4 | 4/4 | 0/4 | 同一个 RPT200 起点的四个显式 7D 锚点。另一个锁定 11D 对照在 M1 停步。 |

Phase 3 的三个终点超差都发生在 M1、M2 已通过的区间。c60 的 RPT200→300 为 −6.41 mAh，c12 的 RPT300→400 为 +24.13 mAh，c26 的 RPT300→400 为 −8.70 mAh。[逐区间结果与 7D-B 拟合证据](../MSCC/joule_mj1_stage_a_closed_loop/README.md)

**c29 的 M1 通过。** 映射后的模拟起点为 3.118672 Ah，实测为 3.120641 Ah，误差 −1.969 mAh。3.180018 Ah 来自同一满充检查点未应用该次 11D 映射的原生模拟对照，两次模拟之差 −61.345 mAh 仅供诊断。c29 的 1C 形状使用更正件，M3 仍为 0/4。[M1 原始记录](../MSCC/joule_mj1_stage_a_nonlinear_m3/c29_shape_comparison/c29_rpt201_projection_protocol_contrast/m1_gate.json) · [原生模拟对照](../MSCC/joule_mj1_stage_a_nonlinear_m3/c29_shape_comparison/c29_rpt200_short_contrast/B1/rpt_200/rpt_protocol_record.json) · [1C 形状更正](../MSCC/joule_mj1_stage_a_nonlinear_m3/c29_shape_comparison/shape_scoring_1c_verified.json)

## 运行与归档

- 新 CCCV 结果写入本目录。默认起点检查点路径为 `CCCV/cell_<id>/rpt_<cycle>/endpoint_full_charge/endpoint_checkpoint.json`。存于旧目录的 CCCV 原生检查点用 `--checkpoint-path` 显式指定。
- 已拟合的 CCCV 7D-B 和配套条件 11D 保存在 `worktrees/stage_a_closed_loop`。主分支当前提供前向运行入口，完整模型驱动与联合评分接入见[当前任务](../../Workthrough.md)和[模型索引](../../model/README.md)。
- 全量总账仍为 405 个端点、324 个区间，保留缺测、排除和失败。Phase 3 独立 test 为 0/48，继续封存，`release_ready=false`。留出终点仅用于评分。
