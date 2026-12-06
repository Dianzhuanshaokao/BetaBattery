# 当前任务

Stage A CCCV 闭环开发与验证（验收见 [AGENTS.md](AGENTS.md#stage-a-cccv-闭环)）。引擎数值收敛（Wave 2A v4）、`7D-C` 升级模型与 Phase 4 36 区间全闭环盲测对照均已完成并获跨家族终审签认（`feat/cccv-engine @ f36a46c`，`149 passed`）。**官方严格 `verify` 仍为 `failed`，`test` 0/48 继续封存，GitHub Issue #31 保持 `OPEN` 等待 Dispatcher 治理拍板。**

## 阻塞与待决策（需 Dispatcher 确认）

现行合同下普遍 `<5 mAh` 终点误差（M3）已证实受两道物理与信息天花板制约：
1. **纯起点因果预测底噪约 `6.5–7.0 mAh` MAE**：纯开发 57 芯 / 170 区间 Stage-1 LOO 最低 `6.76 mAh`（`<5 mAh` 57.6%），前瞻跨芯非饱和 14 区间实跑验证为 `7.41 mAh`（7D-C）vs `9.34 mAh`（7D-B）。
2. **注册 7D 先验上界 `log10(D_sei) <= -17.0`**：开发集高衰减探针（`59667`）与盲测 `c73@300→400 / 400→500` 均证实当前 1D 反演在膝盖段饱和（两臂精确相同超差 `+81.50 / +39.11 mAh`），先验内其余轴（`k_pl/beta_p/k_cr`）增幅 `≤0.13 mAh`。

待 Dispatcher 决策两项治理事项：
- **默认模型选型**：当前保留冻结 `7D-B` 为 `model/7D/` 默认、`7D-C` 归档于 [model_7dc](results/CCCV/stage_a_7dc_closed_loop/model_7dc/joule_mj1_cccv_interval_model.json)。若以跨芯泛化为默认目标，请批准将 `7D-C` 提升至 `model/7D/`（全部 18 验证区间 7D-C 全面领先：联合 `8/18 vs 7/18`、`<10 mAh` `13/18 vs 11/18`、MAE `12.59 vs 14.41 mAh`）。
- **Issue #31 收口口径**：
  - **方案 A（保留原合同）**：继续开放 #31，授权放宽或重构物理机理/先验边界（如修改 `configs/` 7D 上界或引入高衰减膝盖机理）并在纯开发集重新预登记验证，冻结后再单独批准解封 `test`。
  - **方案 B（正式拆分范围）**：按引擎、数值收敛、M1/M2 与连续守恒 36/36 全通收口工程交付，将严格 M3 `<5 mAh` 与独立 `test` 验收转入关联后续 Issue（保留 `verify=failed` 与 324 固定分母记录）。

## 固定边界

- 独立 `test`（12 芯 / 48 区间）`0/48` 严格封存；`configs/` 未改动；`release_ready=false, parameter_truth_available=false, verdict_emitted=false, exact_waveform_match=false`。
