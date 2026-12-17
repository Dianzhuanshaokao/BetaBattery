# MSCC 结果索引（前缀 `mscc-`）

MSCC（多阶段恒流）1000 圈充电仿真引擎的结果与端点 SBI 先验池。2026-12-17 清理：旧 Phase 2 池/消融、旧 precheck、cell20 容量对比、旧端点汇总、阶段 A 非均质 m3 等目录已删除（可从 `pre-governance-20261216` 标签恢复）。

| 目录 | 作用 | Issue |
| --- | --- | --- |
| `mscc-47013-run/` | cell 1 / RPT200 连续 1000 圈 MSCC 运行（完成 1000/1000 圈，失败 0）；`inputs.json`、`preparation.json`、逐圈 JSON、`summary.json`。图 3 数据来源 | #29（47012/47013 记录）、#30（MSCC 引擎） |
| `mscc-endpoint-shared-prior-1000/` | 端点 SBI 的 12 芯 × 1000 候选先验池（`README.md` 含逐芯统计） | #29（12×1000 先验池）、#30、#33 |
| `mscc-endpoint-shared-native/` | 端点 SBI 使用的 12 芯 RPT200 满充原生状态 bundle | #29、#30、#33 |

入口：`scripts/joule_mj1_cccv_interval.py`（区间仿真）、`scripts/joule_mj1_endpoint_*.py`（端点 SBI）。模型归属见 [模型说明](../model/README.md)。阶段 A 共用组合目录改名后归到 issue 前缀：`results/issue-31-stage-a/`。
