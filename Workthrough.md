# 当前任务

Stage A CCCV 闭环开发与验证（验收见 [AGENTS.md](AGENTS.md#stage-a-cccv-闭环)）。已按 Dispatcher 授权方案 C 完成 **Wave 7（纯开发 Stage-1 拐点/视界扫描 + 抛物线 SEI 反演律 + `7D-E` schema v7 双检查点 `K20→50` 接线与 15 区间闭环）**，获 Lead A（`gpt-6.2-sol xhigh`）跨家族终审 **`APPROVE`** 并已合入 `feat/cccv-engine @ 93b7bed`。**独立 `test`（12 芯 / 48 区间，尚无原生检查点）维持 `0/48` 严格封存，`configs/` 未改动，默认 `model/7D/` 保持 `7D-C`，GitHub Issue #31 暂保 `OPEN`。**

## 最新已签核核心状态（Wave 7 + Wave 5–6）

- **Wave 7 — `7D-E` schema v7（`online_causal_dual_k20_k50` + `b0` 对齐抛物线 SEI 反演，`93b7bed`，Lead A `APPROVE`）**：
  - **纯开发离线与物理探针**：Track 7A（`60216`/`60239`，57 芯 LOO）证实保留零新增特征的 `a0_base` 并将视界延展至 `K=50`，170 区间 MAE 从 `4.496 → 3.593 mAh`（`-20.1%`，`<5 mAh` `136/170 = 80.0%`，`p = 6.72e-4 / 6.44e-6`），56 芯连续 rollout `RPT100→500` 从 `8.827 → 7.097 mAh`（`200→500` `7.898 → 6.323 mAh`）；额外去暂态/`0.1C` 尾段特征无显著增益（`p > 0.31`），`Huber+ET` 尾部恶化。Track 7B（`60217` + `60232`）全 **12/12 M1 / 严格 M2 / 全程守恒 / handoff 通过**（max Li `1.36e-13 mol`、孔体积 `0`）；零自由参数抛物线 SEI 守恒反演律（$Q_0 = 100\text{ mAh}$）在全部 **20 路真实 DFN 探针**（4B + 7B）将残余衰减控制 MAE 从 `1.95 → 0.84 mAh`（`-57%`）。
  - **纯开发 15 区间严守双 LOO 闭环（`60260`，复用 `60241` 全开发/18 折 LOO 模型，`60280` 单核回归 `65 passed in 32.00s`）**：完成/M1/M2（1,500/1,500 严格递减，`Q[21]-Q[20] ∈ [-1.5740, -0.1395]`，`Q[51]-Q[50] ∈ [-0.8587, -0.0866] mAh`）/连续守恒（max Li `8.299e-14 mol`、孔体积 `0.0 m³`）/3 向反混并（含 `v5/v6/null`、`RPT100`、`events=None` 拦截）全 **`15/15`**。
  - **头对头结果**：`b0 = p0 - q_m1` 对齐后 DFN 实现偏差均值从 `-5.0525` 清零至 **`+0.0087 mAh`**（MAE `5.0617 → 1.7005 mAh`）；同 15 区间联合 **`9/15`**、`<10 mAh` **`13/15`**、MAE **`5.0055 mAh`**（优于 Wave 4 `7D-E v5 K=20` `8/15` / `5.4315 mAh` 及 Wave 3 `7D-D K=0` `5/13` / `8.1209 mAh`；两路超 10 mAh 区间 `c10@300` / `c69@200` 的 DFN 实现偏差仅 `-0.48 / -0.88 mAh`，95% 为 Stage-1 `K=50` 未见拐点残差）。
- **已签核基线（Wave 5A/5B & Wave 6）**：Wave 5A `7D-E (K=20)` `val_all18` 联合 **`11/18`**、`<10 mAh` `16/18`、MAE `6.52 mAh`；Wave 5B `RPT100→200`（100% 注册先验内）`open_loop_k0` **`6/6`（MAE `1.79 mAh`）**、`K=20` `5/6`（v6 完整保留于 v7 中）；Wave 6 四轨离线审计全部 `HOLD/STOP`。

## 待决事项（待 Dispatcher 拍板）

1. 按 Lead A 建议收口纯开发迭代：选择 **(A) 冻结 `7D-E` v7 在复用验证集 `val18` 做一次 `dual K20→50` vs `K=20` 跨芯对照（保持 `test 0/48` 封存）**、**(B) 直接授权一次性解封 `test 48` 终验后关闭 #31**，或 **(C) 保持 `test 0/48` 封存按范围拆分关闭 #31**。
2. 固定边界维持不变：`test 0/48` 封存、`val6/val_new12` 如实标注复用验证集、`configs/` 未改动、`model/7D/` 保持 `7D-C`、`release_ready=false, parameter_truth_available=false, verdict_emitted=false, exact_waveform_match=false`。
