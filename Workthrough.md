# 当前任务

Stage A CCCV 闭环开发与验证（验收见 [AGENTS.md](AGENTS.md#stage-a-cccv-闭环)）。已按 Dispatcher 授权方案 A 完成 **Wave 8（冻结 `7D-E` schema v7 `dual K20→50` 在复用验证集 `val18` 的 18 区间五臂跨芯对照）**，获 Lead A（`gpt-6.2-sol xhigh`）跨家族终审 **`PASS_WITH_CAVEATS`**，确认冻结 v7 具备进入一次性独立测试预登记的依据。**独立 `test`（12 芯 / 48 区间，尚无原生检查点）维持 `0/48` 严格封存，`configs/` 未改动，默认 `model/7D/` 保持 `7D-C`，GitHub Issue #31 暂保 `OPEN`，待 Dispatcher 拍板是否解封独立 `test` 终验关单。**

## 最新已签核核心状态（Wave 8 + Wave 7 + Wave 5–6）

- **Wave 8 — 冻结 `7D-E` v7（`dual K20→50` + `b0` 抛物线 SEI）`val18` 五臂对照（`60281`/`60299`，Lead A `PASS_WITH_CAVEATS`）**：
  - 严格按 `reused_validation_comparative_not_fresh_blind` 披露；封存先于提交 `26.7 s`；模型 SHA-256 `6d367570...`（纯开发 57 芯，`val=0/test=0`）；**完成 / M1（max `2.36 mAh`）/ M2（1,800/1,800 严格递减，`Q[21]-Q[20] ∈ [-1.5370, -0.1718]`，`Q[51]-Q[50] ∈ [-1.9016, -0.1686] mAh`）/ 连续守恒（max Li `6.095e-14 mol`、孔体积 `0.0 m³`）/ 3 向反混并全 `18/18`**，饱和 **`0/18`**，`test` **`0/48`** 封存；DFN 实现偏差均值 **`+1.0045 mAh`**（MAE **`1.1720 mAh`**）。
  - 五臂同 18 区间对照：**`7D-E` v7（`dual K20→50`）** 联合 **`13/18`（72.2%；`val6` `6/6` MAE `1.99 mAh`，`val_new12` `7/12` MAE `4.56 mAh`）**、`<10 mAh` **`17/18`（94.4%）**、MAE **`3.70 mAh`**（vs `7D-E v5 K=20` `6.52` [`-43.3%`]、`7D-D` `11.83`、`7D-C` `12.59`、`7D-B` `14.41` [`-74.3%`]）、中位 `2.22`、RMSE **`5.84`**、P90 **`6.93`**、Max **`19.29 mAh`**；配对 Wilcoxon（vs `K=20`，区间级探索性）`W = 28.0, p = 0.0104`；既往极端膝点 `c49@400` `+21.30 → -5.68 mAh`，`c73@300` `+39.49 → +19.29 mAh`。
- **Wave 7 — 纯开发 `7D-E` v7（`93b7bed`，Lead A `APPROVE`、`60280` `65 passed`）**：Track 7A `K=50` 170 区间 LOO MAE `3.593 mAh`（`<5` `80.0%`）、56 芯连续 rollout `100→500` `7.097 mAh`；20 路真实 DFN 探针验证零参数抛物线 SEI 律 MAE `0.84 mAh`；dev15 闭环（`60260`）DFN 偏差清零至 `+0.0087 mAh`，联合 `9/15`、MAE `5.0055 mAh`。
- **已签核基线（Wave 5B & Wave 6）**：Wave 5B `RPT100→200`（100% 注册先验内，`p1_capacity_bisected_tail` 口径）`open_loop_k0` **`6/6`（MAE `1.79 mAh`）**（v6 完整保留于 v7 中）；Wave 6 四轨离线审计全部 `HOLD/STOP`。

## 待决事项（待 Dispatcher 拍板）

1. 按 Lead A 建议预登记并授权**一次性独立 `test`（12 芯 / 48 区间）终验**后关闭 Issue #31（须明确原生检查点生成、`--allow-extended-7d-prior`、`RPT200–400` 36 区间通用条件 11D + `v7 dual K20→50` 与 `RPT100→200` 12 区间 `p1_capacity_bisected_tail` + `K=0` 分口径报告、含 1 条 `RPT100` 起点不可编码保留于固定分母 48、终点仅评分）；或仅先跑 `test` `RPT200–400` 36 区间；或保持 `test 0/48` 封存按范围拆分关闭 #31。
2. 固定边界维持不变：`test 0/48` 未授权前零触碰、`configs/` 未改动、`model/7D/` 保持 `7D-C`、`release_ready=false, parameter_truth_available=false, verdict_emitted=false, exact_waveform_match=false`。
