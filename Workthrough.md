# 当前任务

## Stage A 路线 A+B 并行实算收口与根因定位（[Issue #31](https://github.com/Dianzhuanshaokao/BetaBattery/issues/31) · 2026-11-29）

路线 A（冻结 `gr_siox_garrick2024_sturm2019` 复合负极力学曲线 + `L8/D` 2×2 实算：`55806_[13-14]` + `55807`）与路线 B（6 开发区间 × 48 路百圈盒内 7D 扫描与 LOO：`55809_[0-47]` + `55810` + `55811`）已全部 **`50/50 COMPLETED 0:0`** 完成；`test=[22,43,66]` 保持 0 前向封存，`configs/` 零改动，`parameter_truth_available=false, verdict_emitted=false, exact_waveform_match=false`。详情见 [Achieve](Achieve.md)、[路线 A 汇总](results/MSCC/joule_mj1_cccv_stage_a_gr_siox/summary/stage_a_screen_summary.json)、[路线 B 汇总](results/MSCC/joule_mj1_cccv_stage_a_7d_scan/summary/stage_a_7d_scan_summary.json) 与 [LOO 报告](results/MSCC/joule_mj1_cccv_stage_a_7d_scan/summary/stage_a_7d_loo_report.json)。

### 本轮已核实核心结论（`codex/mscc-engine@a2f78f4`，10 套件回归 `308 passed, 1 skipped`）

1. **路线 A — `gr_siox_garrick2024_sturm2019` 冻结与 `L8/D` 2×2（`55806_[13-14]`, `55807`, `10/10` 圈/`60/60` 事件/`10/10` 遥测）**：
   - 两 Lead 依据开放文献（Sturm 2019 §3.1 + Garrick 2024 表 II/IV/V + Garrick 2023 表 IV/式 34 + Qiao 2022 DOI `10.13208/j.electrochem.210812` + Schamel 2025 式 6）独立复算并冻结 201 节点单调 PCHIP 曲线（7 校验点差 `< 1e-12`，最小斜率 `0.0503`），修复区间 CLI 重建 `EquationDiagnosticSpec` 漏传 `volume_change_spec` 与 `replace` 模式切换 hook 脱节缺陷。
   - `row_13`（复合曲线 + `stress-driven`, `B0`）得 `Q0−Q10 = 15.593 mAh`（较 `row_04` `13.804 mAh` 增 **`+1.789 mAh`**），主因低锂化 SiOₓ 陡斜率把**拉应力幂积分放大 `2.63×`**（`72,800 → 191,714 s`，峰拉应力 `148.0 → 246.7 MPa`），驱动 `LAM_NE +67.2%`（`69.74 → 116.60 μmol`）与裂纹 SEI `+9.6%`（`171.7 → 188.2 μmol`）；`row_14`（复合曲线 + `asymmetric_stress β_n=10⁻⁸`）得 `17.278 mAh`（`LAM_NE 235.02 μmol`）。
   - **2×2 交互量 `I = Y_14 − Y_13 − Y_12 + Y_04`**：`Q0−Q10 = -0.312 mAh`、`LAM_NE = -27.78 μmol`（轻度亚加性、无爆炸耦合），`comp_pow = +15.0 s`（`+0.01%`）。

2. **路线 B — 48 路百圈盒内 7D 扫描与 LOO（`55809_[0-47]`, `55810`, `55811`, `48/48` 完成、`0` 导出检查点，最大残差 Li `6.45e-12 mol`/EC `3.47e-18 mol`/Vol `0`）**：
   - **完全可复现与协议排序**：`cell_8 B0`（`row_29`）与历史 `step_d` 四项容量指标差值均为 **`0.0`**；百圈同初态 `S` 三联在两组锚点均严格保持 **`H > D > M`**（`cell_8`: `68.17 > 60.76 > 58.20 mAh`；`cell_47`: `58.94 > 48.77 > 45.57 mAh`）。
   - **单轴灵敏度（百圈 vs `S`）**：`S_D−S`（`+0.25 dex`）`+28.1 ~ +59.6 mAh`、`S_V−S`（`+0.24 dex`）`-19.8 ~ -58.1 mAh`、`S_cr−S` `+16.5 ~ +80.5 mAh`、`S_lam−S` `+8.8 ~ +18.5 mAh`；同坐标 `S_lam` 下 `asymmetric_stress` 百圈增幅 `cell_8/D +32.58 mAh`（`LAM_NE 3.14×`）、`cell_47/M +15.65 mAh`（`2.13×`）。
   - **LOO 与跨芯离散根因定位**：共享盒内点 `S` 将全 6 芯开发 `MAE(|r_Δ|)` 从 `B0` `108.75` / `prior_mode` `47.21` 降至 **`19.90 mAh`**（剔除 `cell_77` 的 5 芯仅 **`9.78 mAh`**, `MAE(|e_100|) = 9.07 mAh`，其中 `c21 e_100 = +0.38`、`c47 e_100 = +4.41 mAh` 命中 `<5 mAh`）；但 6 折 LOO 与同协议 LOO 均为 `MAE(|r_Δ|) ≈ 30.0 mAh`（`<5 mAh` 命中 `0/6`，同区间可达 `2/6` `r_Δ` / `3/6` `e_100`）。**已定位直接物理根因**：Phase 2 上游检查点由各芯独立随机 7D 先验滚动生成，`c77/R200` 上游抽得 `ckpt_logV = -4.197`、初始平面 SEI 仅 `0.213 mmol`（`c33/c21` 为 `-4.513/-4.522`、`0.671 mmol`，差 `3.15×`）；按 §5.2 锂池守恒切至共享 `S`（`logV = -4.523`）时，`c77` 的 `L_SEI ∝ V_SEI·c_SEI` 瞬间缩薄导致首圈 SEI 速率飙至 `15.30 μmol`（为 `c21` `2.56 μmol` 的 `6.0×`），产生 `+70.52 mAh` 离群残差并将 3 折 LOO 拉偏至 `S_V`。

### 下一步待决方向

1. **统一上游检查点 7D 历史（根治 `c77` 类上游 `ckpt_logV / L_SEI` 异质性）**：从 `RPT0`（或一致的共享盒内 7D，例如 `S` 邻域）按各芯真实两段 CCCV 历史生成统一 7D 口径的 `RPT100/200/300/400` 原生检查点，再在该一致检查点集合上做连续盒内 7D 标定（`S` 附近细化 `D_SEI/V_SEI/β_n/k_cr`）与 6 折 LOO 验收；或
2. **条件于上游检查点 SEI 状态的区间 7D 预测器（Stage A CCCV 版 Predictor）**：若短期复用现有 Phase 2 检查点，需显式将检查点 `pSEI_mol0 / L_SEI` 纳入条件映射，避免把不同 `ckpt_logV` 生成的检查点强行共享同一 `V_SEI` 标定。
3. **验证与 `test` 边界**：在开发集 LOO 达标前，继续封存 `test=[22,43,66]`（0 前向）；确认方向后再对代表点补做完整两 mode RPT 导出检查点。

入口：[Issue #31](https://github.com/Dianzhuanshaokao/BetaBattery/issues/31) · [Achieve](Achieve.md) · [MSCC 索引](results/MSCC/README.md) · [路线 A 汇总](results/MSCC/joule_mj1_cccv_stage_a_gr_siox/summary/stage_a_screen_summary.json) · [路线 B 汇总](results/MSCC/joule_mj1_cccv_stage_a_7d_scan/summary/stage_a_7d_scan_summary.json) · [LOO 报告](results/MSCC/joule_mj1_cccv_stage_a_7d_scan/summary/stage_a_7d_loo_report.json)
