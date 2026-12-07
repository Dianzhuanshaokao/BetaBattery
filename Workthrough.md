# 当前任务

Stage A CCCV 闭环开发与验证（验收见 [AGENTS.md](AGENTS.md#stage-a-cccv-闭环)）。已按 Dispatcher 授权完成 **Wave 5 并行方案 A + B**，并均获 Lead A（`gpt-6.2-sol xhigh`）跨家族终审签认 **`PASS_WITH_CAVEATS`**；同步按 [Issue #31 评论 #16](https://github.com/Dianzhuanshaokao/BetaBattery/issues/31#issuecomment-7473933030) 启动 **Wave 6（Phase II 零新增 DFN 求解三轨独立 worktree 离线研究）**。**独立 `test` 维持 `0/48` 严格封存，`configs/` 未改动，默认 `model/7D/` 保持 `7D-C`，GitHub Issue #31 暂保 `OPEN`。**

## 最新已签核里程碑（Wave 5A + 5B + Wave 6 Track C）

- **Scheme 5A — 冻结 `7D-E (K=20)` 18 区间前瞻跨芯盲评（`60046`/`60047`，Lead A `PASS_WITH_CAVEATS`）**：
  - 全 18 验证区间（`val6 + val_new12`，独立 `online_causal_cycle_20` 口径，不与 `open_loop_k0` 混并）：**完成/M1/M2/连续守恒/反混并全 `18/18`**（1,800 圈 max Li `9.384e-14 mol`、孔体积 `0.0 m³`、`Q[21]-Q[20] ∈ [-1.5197, -0.1733] mAh`、0 饱和、`test 0/48` 封存）。
  - 严格联合达标 **`11/18`（61.1%）**、`<10 mAh` **`16/18`（88.9%）**、MAE **`6.5186 mAh`**（较 `7D-D 11.83 / 7D-C 12.59 / 7D-B 14.41` 降 **-44.9%~-54.8%**）、中位 **`3.0723 mAh`**、RMSE **`11.4284 mAh`**、Max **`39.4944 mAh`**（`val6` **`5/6`、MAE `2.0354 mAh`**；`val_new12` **`6/12`、`10/12 <10 mAh`、MAE `8.7602 mAh`**）。
  - Lead A 误差归因：仅剩两路超 `10 mAh` 盲测（`c49@400 +21.30`、`c73@300 +39.49`）的前向实现残差仅 `+2.34 / +1.55 mAh`，90%–96% 误差来自 `K=20` Stage-1 对未见拐点衰减的低估。
- **Scheme 5B — 纯开发 `RPT100 → 200` 6×4 同域标定与 6 芯双留一闭环（`60121`/`60122` + `60150`/`60151`，Lead A `PASS_WITH_CAVEATS`）**：
  - 标定域 `log10(D_sei) ∈ [-18.25, -17.00]`（100% 位于注册 Li2025 先验 `[-20.0, -17.0]` 内，0 饱和、0 超先验）：36/36 完成、3,600/3,600 严格递减、max Li `≤9.123e-14 mol`、孔体积 `0.0 m³`；6 芯留一 Stage-2 `cubic_u` MAE **`0.1826 mAh`**（`λ=10⁻⁶`，5B-2 固定 `λ=10⁻⁸` 为 `0.1827 mAh`）、`alpha_20_net = 0.6859`。
  - 6 芯严格双留一闭环：**`open_loop_k0` 联合达标 `6/6`（MAE `1.7912 mAh`，Max `2.9687 mAh`）**；**`online_causal_cycle_20` 联合达标 `5/6`（`6/6 <10 mAh`，MAE `2.4173 mAh`，Max `6.0864 mAh`）**。
- **Wave 6（Phase II 离线研究进展）**：
  - **Track C（Hydrogen，P1 只读盘点）**：**`STOP / HOLD`**（PyBaMM 26.4.3 双相叠加 `"SEI on cracks"` 直接报错崩溃 + 缺配对 0.1C 充电/1C CC-CV/温度致双相不可辨识）。
  - **Track A（Luna，P0）** 与 **Track D+B（Opus 5.5，P0）**：在各自独立 worktree 中运行，完成后结合 Lead A 5B 接线三原则推进 `RPT100` schema v6 接线与下一阶段决策。

## 固定边界

- 独立 `test`（12 芯 / 48 区间）`0/48` 严格封存；已用于对比的 `val6/val_new12` 不再称全新盲测；`configs/` 未改动；默认 `model/7D/` 保持 `7D-C`；`release_ready=false, parameter_truth_available=false, verdict_emitted=false, exact_waveform_match=false`。
