# 当前任务

Stage A CCCV 闭环开发与验证（验收见 [AGENTS.md](AGENTS.md#stage-a-cccv-闭环)）。已按 Dispatcher 批准完成 **Scheme 3A 冻结 `7D-D` 18 区间前瞻跨芯盲评**（`59898` 18/18 `0:0`、`59899` 评估），并获 Lead A（`gpt-6.2-sol xhigh`）跨家族终审签认 **`PASS_WITH_CAVEATS`**。**独立 `test` 维持 `0/48` 严格封存，`configs/` 未改动，默认 `model/7D/` 保持 `7D-C`，GitHub Issue #31 暂保 `OPEN` 待 Dispatcher 拍板最终收口。**

## Scheme 3A 核心结论与待拍板决策

- **工程与守恒全通**：`59898` 全部 18 路单核盲评 **M1 18/18、M2 18/18（每路 100/100 步严格递减）、连续守恒 18/18**（1,800 圈最大整芯 Li 残差 `8.335e-14 mol`、最大孔体积残差 `0.0 m³`）、**饱和 0/18**、**`test` 0/48 严格封存**。
- **三模型跨芯 18 验证区间对照（`7D-D` vs `7D-C` vs `7D-B`）**：
  - `7D-D` 全面解除上界饱和（`all24` 饱和 `0/24`）并取得最优整体/尾部误差：`val_all18` MAE **`11.83`** vs `12.59 / 14.41 mAh`、RMSE **`18.94`** vs `23.23 / 24.27 mAh`、最大绝对误差 **`59.49`** vs `81.50 mAh`；
  - `7D-C` 在注册 Li2025 先验内保有更高严格 `<5 mAh` 达标数：`val_all18` **`8/18`** vs `6/18`（`7D-D`）/ `7/18`（`7D-B`）；
  - 18 条验证区间 Stage-1 MAE 为 `11.20 mAh`，DFN 响应与 Stage-2 代理偏差 MAE 为 `2.10 mAh`（最大 `c73@400` `+10.15 mAh`）；三模型官方 `verify` 均为 `failed`，且 `7D-C/D` 均对 `RPT100` 起点 fail-closed（覆盖 `test` 48 区间中的 12 条）。
- **Lead A 建议（待 Dispatcher 最终拍板）**：
  1. 保留 `7D-C` 为 `model/7D/` 注册先验默认，归档 `7D-D`（通过 `--allow-extended-7d-prior` 显式启用）。
  2. 保持 `test` `0/48` 封存，经批准拆分范围后关闭 Issue #31（收口引擎、数值收敛、M1/M2 与连续守恒及三模型跨芯基准，保留 `verify=failed` 与 324 固定分母），并新建关联后续 Issue 承接严格 M3 `<5 mAh`、`RPT100` 起点支持、起点后自适应同化与独立 `test` 48 区间验收。

## 固定边界

- 独立 `test`（12 芯 / 48 区间）`0/48` 严格封存；`configs/` 未改动；`release_ready=false, parameter_truth_available=false, verdict_emitted=false, exact_waveform_match=false`。
