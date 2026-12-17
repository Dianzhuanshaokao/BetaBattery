# MSCC 结果索引

MSCC（多阶段恒流）1000 圈充电仿真引擎的结果与端点 SBI 先验池。2026-12-17 清理：旧 Phase 2 池/消融、旧 precheck、cell20 容量对比、旧端点汇总、阶段 A 非均质 m3 等目录已删除，可从 `pre-governance-20261216` 标签恢复。

| 目录 | 作用 | Issue |
| --- | --- | --- |
| `47013/` | cell 1 / RPT200 连续 1000 圈 MSCC 运行（完成 1000/1000 圈，失败 0）；`inputs.json`、`preparation.json`、逐圈 JSON、`summary.json`。图 3 数据来源 | #29（47012/47013 记录）、#30（MSCC 引擎） |
| `joule_mj1_cccv_stage_a_uniform_native/` | 阶段 A 共用组合：`p1_02/`（P1 六芯 M1 与候选池，`summary/m1_summary.json`）、`p1_02_stage2/`（P1 六芯 M3 汇总）、`stage_a_m1/conditional_11d_r1r2/`（现行 11D 的 M1 证据，9/9、24/24、12/12）、`stage_a_cccv_18cells/`（18 芯 × 4 RPT 的 100 圈 CCCV 运行，供 #37/#39 使用） | #31、#33、#39 |
| `endpoint_shared_prior_1000_spatial_product/` | 端点 SBI 的 12 芯 × 1000 候选先验池（`README.md` 含逐芯统计） | #29（12×1000 先验池）、#30、#33 |
| `endpoint_shared_native/` | 端点 SBI 使用的 12 芯 RPT200 满充原生状态 bundle | #29、#30、#33 |

入口：`scripts/joule_mj1_cccv_interval.py`（区间仿真）、`scripts/joule_mj1_endpoint_*.py`（端点 SBI）。模型归属见 [模型说明](../../model/README.md)。
