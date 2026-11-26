# 当前任务

## Issue #30 Option C 科学攻关收口（2026-11-26）

范围保持 Joule LG MJ1 **405 个 RPT 端点、324 个相邻区间**（`test` 保持封存，0 次验收前向运行，`release_ready=false`；已注册先验 `configs/internal/joule_mj1_7d_prior_margins.json` 未改动）。在 P0–P2 收口（`7b1fade`）基础上，Option C 三条攻关轨道（**C1-A / C1-B / C2**）的代码交付、集群实算与跨家族对抗审查已全部完成（`codex/mscc-engine`，`1ea54db..4b4f59e`，7 组定向回归 **`149 passed, 1 skipped`**）。详细实算索引见 [MSCC 索引](results/MSCC/README.md#issue-30-高精度热加载与百圈验收)，有效交付见 [Achieve.md](Achieve.md)。

### 本阶段已核实定论

- **Track C1-A — Predictor `v5` 全 7D 机制分账代理与确定性 7D 盒反演（`1ea54db`、`4b4f59e`）**：
  - 按 PyBaMM 26.4.3 实际机制分账分别标定 `planar_sei`、`crack_sei`、`plating_net`、`LAM_n`/`LAM_p` 与干涸有效孔隙项，再经非负容量读出 + 两阶段 7D 盒反演（4,096 unscrambled Sobol + 128 角点 + 众数 → 16 起点 L-BFGS-B/SLSQP，中位耗时 `0.123 s`），输出 `jacobian_7d`、`identifiable_rank=1`、`active_bounds` 与先验主导诊断（`parameter_truth_available=false, verdict_emitted=false`）。
  - 9 芯严格整芯留一（零泄漏）：原 14 池（`n=285`）下 `ΔQ≥10 mAh`（`n=173`）MAE 由 v4 **`6.051` 降至 `2.517 mAh`**（`<5 mAh` `59.0% → 90.2%`），全量 MAE 由 `3.789` 降至 `1.921 mAh`；跨芯盲预测 32 条新正交运行得 **`32/32 (100.0%) < 5 mAh`**（MAE `1.139 mAh`）；合并 16 池（`n=317`，`317/317` 分账）全量 LOO MAE **`1.803 mAh`（`94.3% < 5 mAh`）**、`≥10 mAh`（`n=181`）MAE **`2.484 mAh`（`90.1%`）**。
  - 已完成 `v5_rpt` 冻结纯推理导出（24 个 `validation` 区间后验落盘，**尚未跑 P2D 验证前向**；预测未见 `cell_30 R400→500` 角点可达上界 `46.1 mAh` vs D4:A 实算 `45.81 mAh`）。
- **Track C1-B — 56 例 `c11` 7D 跳水可达性探测与正交 $2^4$ 开发池（`c10d38b`、`f37595b`，作业 `54176/54177/54178/54179` 全部 COMPLETED）**：
  - **24 例跳水可达性（`cell_9 R200→300 M` 实测 `95.48 mAh` / `cell_17 R400→500 D` 实测 `106.73 mAh`）**：盒内 10/10 完成，最高仅 `72.35 / 49.04 mAh`（`B0` 角点），确证注册先验盒内无法触达 `≥95/106 mAh`；盒外显式标记诊断（11/14 完成 + 3/14 真实 `protocol_infeasible`）表明，**唯一能单轴突破 `95/106 mAh` 的是 `D_sei = -16.5`（超上界 `+0.5 dec`）**：`154.26 / 121.19 mAh`（经 `planar + crack SEI` 联动及干涸效应，无单一机制单独破 66 mAh）；`r12` 协同达 `159.40 / 139.04 mAh`；`gamma0 = -4.602` 虽激活镀锂（`+47.42 / +32.68 mAh`）但总降幅仅 `75.47 / 53.68 mAh`；`beta_p/beta_n = -4.0` 在 3/4 算例中于第 18 / 11 / 6 圈触发真实 `2.5V` 截止（`cell_17 beta_p=-4.0` 完成为 `49.07 mAh`）。
  - **32 例盒内正交 $2^4$ 池（`cell_18 H` / `cell_8 D`，`32/32` 完成）**：`ΔQ_sim` 几乎完全由 **`D_sei (+11.32 / +16.57)`**、**`V_sei (-8.48 / -12.38)`** 与 **`D×V (-8.30 / -12.04 mAh)`** 主导；`gamma0`/`k_Li` 调控净镀锂（`+0.89/-2.07` 与 `+1.44/-2.41 mAh`），盒内 `LAM` 与 `k_cr` 几乎惰性（`≤0.13 mAh`）。
- **Track C2 — 11D `Model N8` 4 折整芯外层开发 CV 与选择器对照（`0bf70b6`，GPU `54166/54265` + CPU `54468/54469` 180/180 COMPLETED，400 唯一重载 0 崩溃）**：
  - 90 个**完全未见开发端点**严格 `<5 mAh` 实测：
    - `svd10 + in_domain_medoid`：`52/90 (57.8%)`，MAE `5.978`（中位数 `4.307`），`RPT300 11/24`（MAE `5.928`），off-subspace `3.765`。
    - `svd10 + density_top_half_medoid`：`51/90 (56.7%)`，MAE `5.630`（中位数 `4.026`），`RPT300 14/24`（MAE `4.564`）。
    - **`svd10 + capacity_weighted_medoid`（开发集最优，免 GPU 重训）**：**`52/90 (57.8%)`，MAE `5.372`（中位数 `4.147`），`RPT300 14/24`（MAE `4.836`），`RPT500 12/18`（MAE `4.431`），`phase2_mscc_chain 44/72 (61.1%)`**。
    - `svd16` 三选择器：`48/90 (MAE 8.039)` / `42/90 (8.464)` / `44/90 (8.003)`——虽降 off-subspace 残差 `40.9%`（`3.765 → 2.226`）且升 `mdh_multi_rpt`（`10/18 → 13/18`），但在 14–18 颗训练芯上严重过拟合 `phase2_mscc_chain` 与 `RPT500`。
- **跨家族对抗审查与加固（`ddc9e68`、`3871618`、`4b4f59e`）**：
  - Claude+DS 审 C1-A & C2 → **`APPROVE_WITH_MINOR_NOTES`**（0 Critical）；Lead A（GPT-6.2 Sol）三轮审查 C1-B 与安全加固：R1/R2 问题逐项闭合（`contextvars` 诊断作用域隔离、dry-run 与越界标签真值派生、开发集门禁前置、聚合前身份核验、冻结 roster 协议锁）；R3 唯一残留项（`_validate_candidate_run_identity` 核对 `adjacent_rpt_mscc_summary.json` 与 `continuation_summary.json` 区间键）已于 **`4b4f59e`** 修复并通过 7 组回归（`149 passed, 1 skipped`）及同款跨芯摘要替换对抗探针；按 `TEAM.md §3` 三轮上限移交人类拍板。

### 待人类决策（下一步可选方向）

1. **可选低成本冻结 `validation` 验证 A — `v5_rpt` 24 区间回放**（`c11` 24 × 1 核，约 `1.5 h`）：同口径对照 `v4_rpt`（`12/24`, MAE `12.773 / med 5.375 mAh`），复用已落盘的 24 份冻结 `v5_rpt` 后验。
2. **可选低成本冻结 `validation` 验证 B — `N8 (rank=10) + capacity_weighted_medoid` 33 端点重载**（`c11` 33 × 1 核，约 `2 min`，免 GPU 重训）：拟合 24 颗开发芯合成 $\widehat{Q}$ 代理后冻结检验 33 个验证端点，同口径对照 `in_domain_medoid`（`24/33`，`VAL RPT300 3/9`）。
3. **长期科学议题（须新立项/人类裁决）**：是否基于 C1-B 证据（`D_sei = -16.5` 为唯一单轴跳水通道）探索扩展 7D 先验/非线性跳水机制，或继续保持 `test` 封存并先完成上述两项冻结验证。

入口：[Issue #30](https://github.com/Dianzhuanshaokao/BetaBattery/issues/30) · [7D预测器CLI](scripts/joule_mj1_mscc_7d_conditional_predictor.py) · [C1-B探测CLI](scripts/joule_mj1_mscc_7d_diagnostic_probe.py) · [C2 4折CV CLI](scripts/joule_mj1_phase2_dev_cv.py) · [v5_rpt冻结规格](model/7D/joule_mj1_mscc_7d_conditional_dev_frozen_v5_rpt/predictor_spec.json) · [C1-B跳水汇总](results/MSCC/joule_mj1_mscc_capacity_acceptance/diagnostic/c1b_7d_rollover_probe/c1b_rollover_reachability_summary.json) · [C1-B正交效应](results/MSCC/joule_mj1_mscc_capacity_acceptance/diagnostic/c1a_orthogonal_7d_pool/orthogonal_2^4_effects.json) · [C2开发CV汇总](results/MSCC/joule_mj1_phase2_ablation/c2_dev_4fold_cv/c2_dev_4fold_cv_summary.json) · [MSCC索引](results/MSCC/README.md)
