# 7D 退化参数结果说明

7D 指 SEI 生长、活性材料损失、析锂等 7 个退化参数（`log10` 坐标）。区间 = 两个相邻 RPT 之间约 100 圈的仿真。

| 目录 | 作用 | Issue |
| --- | --- | --- |
| `interval_campaign/formal_seed7_8_per_interval_corrected/` | 区间仿真数据集：`interval_index.json`（81 芯 × 4 区间索引，配置与端到端数据集脚本会读取）、`dataset.npz`（冻结训练集，2,540 行）、`candidates/`（逐候选原始前向轨迹，约 43G，只用于追溯，不参与训练） | #31（Stage A 专用 7D 区间数据） |
| `interval_posterior/formal_seed7_corrected/` | 区间后验闭环：`summary.details.json`/`summary.json`（图 2 数据来源）、`README.md`、`selection/`（选出的 0 号 draw 的候选 spec，`configs/joule_mj1_endpoint_sbi_*.json` 会读取）、`candidates/`（原始前向记录）、`queries/` | #29（区间闭环误差分解）、#33 |
| `degradation_priors/` | 7D 参数先验（Li2025）与来源、迁移审计 JSON/README | #15（Li2025 七机理复核）、#27、#29 |
| `parameter_identifiability/` | 7D 参数可辨识性诊断（图与 CSV，`README.md` 说明口径） | #33（灵敏度/可辨识性分析）、#13 |
| `source_audit/` | 放电数据来源审计 | #14、#15 |

2026-12-17 已删除 7D `interval_pilot/`（早期单区间 pilot）。可辨识性诊断的脚本在 `scratch/kaiti_figs/diagnose_7d_identifiability.py`。
