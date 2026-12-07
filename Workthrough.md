# 当前任务

Stage A CCCV 闭环开发与验证（验收见 [AGENTS.md](AGENTS.md#stage-a-cccv-闭环)）。已按 Dispatcher 批准完成 **Wave 4 Scheme 4C 纯开发集 `7D-E (K=20)` 在线同化与 `RPT100` Stage-1 开发与 15 区间端到端闭环验证**（`feat/cccv-engine @ 7bb6afd`，`60023`/`60024`/`60025` 全 `COMPLETED 0:0`），获 Lead A（`gpt-6.2-sol xhigh`）跨家族终审签认 **`PASS_WITH_CAVEATS`**。**独立 `test` 维持 `0/48` 严格封存，`configs/` 未改动，默认 `model/7D/` 保持 `7D-C`，GitHub Issue #31 暂保 `OPEN`，待 Dispatcher 授权下一阶段。**

## Wave 4 Scheme 4C 核心结论与待拍板决策

- **纯开发合规与工程全通**：`60023` 全部 15 路严格双 LOO 单核闭环 **完成 15/15、M1 15/15（最大 `3.5301 mAh`）、M2 15/15（1,500 次相邻探针全负，`Q[21]-Q[20] ∈ [-1.6125, -0.1441] mAh`）、连续守恒 15/15（1,500 圈最大 Li 残差 `8.088e-14 mol`、孔体积残差 `0.0 m³`）、反混并 15/15（`open_loop` 拒绝 / `online_causal_cycle_20` 放行）**；全过程 `validation_cells_read=0, test_cells_read=0, roster_json_read=false`。
- **在线 `K=20` 实跑突破（`online_causal_cycle_20` 独立口径，不与 `open_loop_k0` 混并）**：
  - 同区间实跑对照（`matched13` vs `7D-D K=0`）：MAE **`8.1209 → 5.9603 mAh`（-26.6%）**、最大误差 **`20.4442 → 10.9639 mAh`（-46.4%）**、联合达标 `5/13 → 6/13`、`<10 mAh` `9/13 → 11/13`（其中 `dev12_ext7` 7 路高衰减膝盖段 MAE **`11.0601 → 6.1220 mAh`**，`-44.6%`，联合 `1/7 → 3/7`；`p1_6` 联合 `4/6 → 3/6`，MAE `4.6917 → 5.7717 mAh`）。
  - 极端压力测试 `dev12_stress2` **`2/2` 联合达标**（MAE **`1.9939 mAh`**）：`c13@400` 5 步缓降（`-17.184 → -17.750`）逐圈递减且误差 **`-16.48 → +1.16 mAh`**，`c9@200` 骤降拐点误差 **`+31.22 → +2.83 mAh`**。
  - 全 15 区间严格 M3 与联合达标 **`8/15`**、`<10 mAh` **`13/15`**、MAE **`5.4315 mAh`**（最大 `10.9639 mAh`）。
- **`RPT100` 起点 Stage-1 达标**：56 颗可编码开发芯零伪造 `RPT0`，ExtraTrees LOO 达 `K=0: 3.099 mAh (49/56 <5 mAh)`、`K=20: 3.1025 mAh (49/56)`；Stage-2 按 Lead A 要求暂标 `out_of_training_rpt_range`，待同域校准。
- **Lead A 签核前置满足，待 Dispatcher 授权**：
  1. **方案 A（前瞻盲验）**：冻结全开发拟合 `7D-E (K=20)` 在 `val6 + val_new12`（18 区间，继续保持 `test 0/48` 封存）运行前瞻盲评，与 `7D-B/C/D (K=0)` 分栏对照。
  2. **方案 B（`RPT100` Stage-2 同域校准）**：纯开发集 6 颗 P1 开发芯 × 4 锚点（零 `val/test` 读取）标定 `RPT100` Stage-2 响应并验证 `RPT100→200` 闭环（覆盖 `test` 48 区间中的 12 条）。

## 固定边界

- 独立 `test`（12 芯 / 48 区间）`0/48` 严格封存；`configs/` 未改动；默认 `model/7D/` 保持 `7D-C`；`release_ready=false, parameter_truth_available=false, verdict_emitted=false, exact_waveform_match=false`。
