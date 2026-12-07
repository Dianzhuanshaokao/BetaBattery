# 当前任务

**Stage A CCCV 闭环开发与一次性预登记独立 `test` 终验（Wave 1–9）已全部完成并获 Lead A（`gpt-6.2-sol xhigh`）跨家族终审签认（`PASS_WITH_CAVEATS`），[GitHub Issue #31](https://github.com/Dianzhuanshaokao/BetaBattery/issues/31) 已按 Dispatcher 授权方案 A 正式关闭。**

## 收口状态（`feat/cccv-engine`，代码 `93b7bed`）

- **一次性预登记独立 `test` 终验（Wave 9，`60300` / `60311` / `60312`，Lead A 终审 `PASS_WITH_CAVEATS`）**：
  - 固定分母 `48`（12 颗独立测试芯 × 4 区间）：**44/44 可运行全完成、M2 严格递减 `4,400/4,400`、连续守恒 `44/44`（max Li `9.270e-14 mol`、孔体积 `0.0 m³`）、逐报告 3 向反混并 `44/44` 通过**；`cell_74` 4 条排除项（因 `RPT100` 原始 Q–V 不可编码）诚实保留于固定分母 48。
  - **Cohort T1（`RPT200–400`，通用条件 11D 热加载 + 冻结 `7D-E` v7 `dual K20→50`，`--allow-extended-7d-prior`）**：条件 11D M1 **`33/33`**（max `2.66 mAh`）、联合达标 **`24/33`（分母 `24/36`）**、`<10 mAh` **`30/33`**、MAE **`3.3174 mAh`**（中位 `1.8471`、RMSE `4.6868`、P90 `8.8749`、Max `12.0899 mAh`）、DFN 抛物线实现偏差均值 **`+0.4671 mAh`（MAE `1.1922 mAh`）**。
  - **Cohort T2（`RPT100→200`，`p1_capacity_bisected_tail` P1 容量锚定 + 开环 `K=0`，100% 注册 Li2025 先验内，冻结 CLI 使用与 v7 逐字节等价的冻结 v6）**：P1 锚定 M1 **`11/11`**（残差 `[-0.37, +0.45] mAh`）、0 饱和 / 0 越界先验、联合达标 **`10/11`（分母 `10/12`）**、`<10 mAh` **`11/11`**、MAE **`2.0072 mAh`**（Max `5.1162 mAh`）。
  - **固定分母 48 合计**：M3 严格 `<5 mAh` **`34/44`（`34/48`）**、`<10 mAh` **`41/44`（`41/48`）**、44 条可运行 MAE **`2.9898 mAh`**。
- **固定边界保持**：`configs/` 未改动；默认 `model/7D/` 保持注册先验 `7D-C`（`a12dd09`）；全套证据保留 `release_ready=false, parameter_truth_available=false, verdict_emitted=false, exact_waveform_match=false`。

## 后续可选方向（已移出 #31 范围）

1. 如需全量 81 芯部署推广或将默认 `model/7D/` 从注册先验 `7D-C` 升级为 `7D-E` v7，须另立新 Issue 并完成发布门禁评估。
2. 如需对 `RPT100` 实现通用条件 11D 热加载（替代当前 `p1_capacity_bisected_tail`）或将 `RPT100` CLI 兼容至 `schema_version == 7`，可于后续维护 Issue 推进。
