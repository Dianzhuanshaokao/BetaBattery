# 当前任务

Stage A CCCV 闭环开发与验证（验收见 [AGENTS.md](AGENTS.md#stage-a-cccv-闭环)）。**Wave 5（5A 盲评 + 5B `RPT100` 标定/闭环/schema v6 接线）与 Wave 6（Issue #31 评论 #16 全部 4 轨零新 DFN 离线研究）已全部完成并通过跨家族审查**；`7D-E` schema v6（`4d13284`）已合入 `feat/cccv-engine`。**独立 `test`（12 芯 / 48 区间，尚无原生检查点）维持 `0/48` 严格封存，`configs/` 未改动，默认 `model/7D/` 保持 `7D-C`，GitHub Issue #31 暂保 `OPEN`，待 Dispatcher 拍板收口路径。**

## 已签核核心状态

- **Wave 5A — 冻结 `7D-E (K=20)` 18 区间前瞻跨芯盲评（`60046`/`60047`，Lead A `PASS_WITH_CAVEATS`）**：完成/M1/M2/连续守恒/反混并全 **`18/18`**（max Li `9.384e-14 mol`、孔体积 `0.0 m³`、0 饱和、`test 0/48` 封存）；严格联合 **`11/18`（61.1%）**、`<10 mAh` **`16/18`（88.9%）**、MAE **`6.5186 mAh`**（较 `7D-D 11.83 / 7D-C 12.59 / 7D-B 14.41` 降 **-44.9%~-54.8%**，`val6` `5/6`、MAE `2.0354 mAh`）；仅剩两路超 `10 mAh`（`c49@400 +21.30`、`c73@300 +39.49`）前向实现残差仅 `+2.34 / +1.55 mAh`，90%–96% 来自 `K=20` Stage-1 对未见拐点的低估。
- **Wave 5B — 纯开发 `RPT100 → 200` 标定、6 芯双留一闭环与 schema v6 接线（`60121`/`60122` + `60150`/`60151` Lead A `PASS_WITH_CAVEATS`；`4d13284` / `60200` `62 passed` / `60201` Opus 5.5 盲审 `APPROVE`）**：
  - 标定域 `log10(D_sei) ∈ [-18.25, -17.00]`（100% 注册 Li2025 先验内，0 饱和）：36/36 完成、3,600/3,600 单调、max Li `≤9.123e-14 mol`；6 芯 LOO `cubic_u` MAE **`0.1826 mAh`**（v6 `λ=10⁻⁸` 为 `0.1827 mAh`）、`alpha_20_net = 0.6859`。
  - 6 芯严格双留一闭环：**`open_loop_k0` 联合 `6/6`（MAE `1.7912 mAh`，Max `2.9687 mAh`）**；**`online_causal_cycle_20` 联合 `5/6`（`6/6 <10 mAh`，MAE `2.4173 mAh`）**。
  - `7D-E` schema v6（`4d13284`，仅改 4 文件）已合入：v5 向后兼容 fail-closed；`conditioned_rpt100_tail` 显式校验并写 `rpt100_start_mode="p1_capacity_bisected_tail"`；默认 `K=0`、`K=20` 显式互斥；全开发 v6 模型 SHA-256 `095aa7b0...`（`stage1/stage2` 与 Wave 4 v5 字节等价）。
- **Wave 6（Phase II 零新增 DFN 四轨离线审计全完成）**：
  - **Track A（Luna，1C 可逆观测暂态）**：**`HOLD`**（尾段条件化 11 芯 LOO 1C RMSE `49.34→23.30 mAh`，但仅 `7/11` 改善 `p=0.5488`、`J` 退化 `21.62→28.79 mAh`、`tau` 11/11 顶上界不可辨识）。
  - **Track B（Opus 5.5，有界 `g_phi`）**：**`STOP`**（30 上下文双 LOO MAE `36.80 vs 3.80 mAh`，`p=3.7e-9`，拐点需 5–12× 倍率跃升）。
  - **Track C（Hydrogen，双相 Gr–SiOx）**：**`STOP / HOLD`**（PyBaMM 26.4.3 与 `"SEI on cracks"` 崩溃冲突 + 缺配对 0.1C 充电/1C CC-CV/$T(t)$ 不可辨识）。
  - **Track D + 连续多区间 Rollout（Opus 5.5，`z_hetero`）**：**`STOP`**（170 区间 LOO `7de_k20` `4.519` vs `+z_hetero` `4.611 mAh`、`p=0.55`、`RPT100` `2.847→2.942 mAh`）；56 芯无中间真值连续 rollout 至 `RPT500` 基线：`7de_k20` `RPT100→500` MAE **`8.812 mAh`**、`RPT200→500` **`7.822 mAh`**（单区间 `5.281 mAh`；`+z_hetero` 退化至 `9.122 mAh`）。

## 待决事项（待 Dispatcher 拍板）

1. 是否冻结 `7D-E` schema v6 并授权**一次性独立 `test`（12 芯 / 48 区间，需先生成 12 芯原生检查点）终验**后关闭 Issue #31；或保持 `test 0/48` 封存按范围拆分关闭 #31；或在 `test` 前先做纯开发 Stage-1 拐点特征/视界探索。
2. 固定边界维持不变：`test 0/48` 封存（未授权前零触碰）、已用 `val6/val_new12` 不再称全新盲测、`configs/` 未改动、`model/7D/` 保持 `7D-C`、`release_ready=false, parameter_truth_available=false, verdict_emitted=false, exact_waveform_match=false`。
