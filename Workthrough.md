# 当前任务

Stage A CCCV 闭环开发与验证（验收见 [AGENTS.md](AGENTS.md#stage-a-cccv-闭环)）。已按 Dispatcher 拍板完成方案 1B（`7D-C` 提升至 `model/7D/`，`a12dd09`）与方案 2A 的 **Wave 3 纯开发集突破（`7D-D` 6 锚点扩展先验模型与 13 区间纯开发全闭环实跑，`bb08d2d`）**，并经跨家族复核签认 **`PASS`**（Opus 5.5 复核 `59897` 整改项，衔接 Lead A 全量原始复算）。**独立 `test` `0/48` 严格封存，`configs/` 未改动，GitHub Issue #31 保持 `OPEN`，现待 Dispatcher 审批冻结 `7D-D` 进入前瞻跨芯盲测（`val_new12` 12 + `val6` 6）。**

## 已交付与待审批事项

- **默认先验内模型（方案 1B）**：`model/7D/joule_mj1_cccv_interval_model.json` 已切换为 `7D-C`（`a12dd09`，详见 [model/README.md](model/README.md)）；单核仿真规则（`--cpus-per-task=1`）已写入 [AGENTS.md](AGENTS.md#L68)（`26d62ad`）。
- **冻结 `7D-D` 纯开发验证（方案 2A Wave 3）**：
  - 物理探针 `59780`（16/16 `0:0`）证实 1D 扩展 `log10(D_sei) ∈ [-17.75, -16.25]` 是唯一干净、无干涸、M2 100% 严格单调解锁 `-100 ~ -250 mAh` 膝盖衰减的机制（`k_pl=-7.0` 仅增 `≤0.09 mAh`、`beta_n=-6.5` 仅增 `1.3–5.6 mAh`）。
  - 180 路纯开发 6 锚点拟合 `59869` + 回归 `59870`（`151 passed`）+ 13 区间单核全闭环 `59871`/`59897`（`validation_cells_read=0, test_cells_read=0`）：**M1/M2/连续守恒 `13/13`（1,300 圈 max Li 残差 `1.604e-13 mol`、孔体积 `0 m³`）、饱和 `0/13`**；`p1_6` 实跑 `4/6`（MAE `4.69 vs 5.18 mAh`，`0/6` 越界先验），7 路既往饱和高衰减段 MAE `17.98 → 11.06 mAh`（`-38.5%`）、最大误差 `60.56 → 20.44 mAh`（`-66.2%`，`c69@400` `+60.56→+11.18 mAh`、`c29@300` `+21.76→+7.59 mAh`、`c69@200` `-2.71 mAh` 达标）。
- **下一步需 Dispatcher 审批**：批准用冻结 [model_7dd](results/CCCV/stage_a_wave3/model_7dd_fit/model_7dd/joule_mj1_cccv_interval_model.json) 在显式 `--allow-extended-7d-prior` 下开展 `val_new12`（12 区间，含 `c73` 两段 `+81.50/+39.11 mAh` 膝盖）+ `val6`（6 区间）前瞻跨芯盲评，同时保持 `test` `0/48` 封存。

## 固定边界

- 独立 `test`（12 芯 / 48 区间）`0/48` 严格封存；`configs/` 未改动；`release_ready=false, parameter_truth_available=false, verdict_emitted=false, exact_waveform_match=false`。
