# 当前任务

## Stage A 纠偏实算首波完成与下一步决策（[Issue #31](https://github.com/Dianzhuanshaokao/BetaBattery/issues/31) · 2026-11-29）

Stage A 名义 6 步两段 CCCV 筛选首波（Slurm `55738_[0-12]` + 聚合 `55751`）已全部完成并核验；`test=[22,43,66]` 保持 0 前向封存，`configs/` 零改动，`parameter_truth_available=false, verdict_emitted=false, exact_waveform_match=false`。详情见 [Issue #31](https://github.com/Dianzhuanshaokao/BetaBattery/issues/31)、[Achieve](Achieve.md) 与 [筛选汇总](results/MSCC/joule_mj1_cccv_stage_a_screen/summary/stage_a_screen_summary.json)。

### 已核实核心进展（`codex/mscc-engine@6d62082`）

1. **双工作树合入与全量回归**：Worker A 复合负极 PCHIP 力学接线（`68c85cb` → `22241e2`，保持 `FROZEN_GR_SIOX_VOLUME_SPEC=None`、`SUPPORTED_VOLUME_STRESS_MODES=("ai2020",)`）与 Worker B CCCV 反事实分叉/应力遥测/14 行批次入口（`7e7a5a4` → `d5c56cd` + 环境隔离 `6d62082`）经 Lead A 联合终审修补全部 5 处边界后合入；10 组全量回归 **`329 passed, 1 skipped`**，两临时 worktree 已清理。
2. **`55738_[0-12]`（13/13 `COMPLETED 0:0`、`10/10` 圈、`60/60` 事件、`10/10` 应力遥测）核心物理结论**：
   - **重现 `row_04` vs 旧 `step_c` 零漂移**：`Q0 = 3.054770294 Ah`, `Q10 = 3.040966325 Ah`, `Q0−Q10 = 13.803969 mAh`（三项差值均为 `0.0 mAh`）；6 个名义起点 `B2 draw0 (seed=0)` 中 `5/6` 严格 `< 5 mAh`（`-2.125` 至 `-4.842 mAh`，仅 `cell_60/R200` `-5.815 mAh`）；全 13 路残差 Li `≤ 1.75e-12 mol` / EC `≤ 3.14e-18 mol` / 体积 `≤ 4.24e-22 m³`。
   - **关键物理翻转**：回到 Joule 真实 6 步两段 CCCV 后，**两组同初态 `B0` 三联对照均已自然呈 `H > D > M`**（`cell_8/R400`: `15.482 > 13.804 > 13.131 mAh`；`cell_47/R300`: `12.360 > 10.367 > 9.638 mAh`），由 `CV1` 电位阶梯（`4.0/3.9/3.8 V`）驱动的 SEI + 裂纹 SEI + 干涸差值直接恢复排序；同时 2C `CC1` 使峰值压应力由 `M` `109–114 MPa` 跃升至 `D/H` `267–277 MPa`（压应力幂积分 `2.41–2.45×`）。
   - **L8/D 单因子对照（`row_10–12` vs `row_04` `13.804 mAh`）**：
     - ① `prior_mode` 7D：`0.893 mAh`（`-12.911 mAh`），实测 `cell_8 R400→500` 百圈均值 `3.55 mAh/10 圈` 完整落在注册 7D 先验盒内；
     - ② `+150 μL` 匹配储液：`4.390 mAh`（`-9.414 mAh`, `-68.2%`），湿润率保持 `0.98435` 零干涸，定量分离干涸（~68%）与化学/机械本底（~32%）；
     - ③ 盒内对称 `asymmetric_stress`（`log10 β_n = -8.0`）：`15.802 mAh`（`+1.998 mAh`），负极机械 LAM 增至 `3.10×`（`69.74 → 215.95 μmol`）；
     - ④ 行 `13`（`l8_ctrl4_gr_siox_composite`）保持 `pending_curve_freeze`（`Pegel 2022` 全文表未取得、`Willenberg 2020` 为 Samsung 35E）。

### 待人类拍板 / 下一步

1. **行 13 ④（`Gr–SiOx` 有效力学曲线冻结）**：是否与 Lead A 依据开放获取的 **Garrick 2024（Eqs. 3–6, Tables I–V, Eqs. 23–24）+ Sturm 2019（`3.5 wt% Si`, `x=1` → `f_SiO=6.272%`）** 离线冻结 `v_eff(θ)` PCHIP 节点并补跑行 `13` 及 `③+④` 交互对照（2 路 ~4 分钟）？
2. **Stage A 名义 CCCV 百圈验证与 7D 盒内辨识推进**：既然实测速率与 `H > D > M` 排序已在真实 CCCV + 注册 7D 盒内就位，是否优先将 6 个开发区间推进至 100 圈 + 完整两 mode RPT 盒内 7D 辨识/标定（`test=[22,43,66]` 继续封存）？

入口：[Issue #31](https://github.com/Dianzhuanshaokao/BetaBattery/issues/31) · [Achieve](Achieve.md) · [MSCC 索引](results/MSCC/README.md) · [14 行汇总 JSON](results/MSCC/joule_mj1_cccv_stage_a_screen/summary/stage_a_screen_summary.json)
