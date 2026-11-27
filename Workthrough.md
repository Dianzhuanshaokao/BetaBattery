# 当前任务

## Issue #30 方程级跳水与倍率排序诊断（E1 + E2 + E3 · 纯石墨负极 · 2026-11-27）

范围保持 Joule LG MJ1 **405 个 RPT 端点、324 个相邻区间**（`test` 保持封存，0 次验收前向运行，`release_ready=false`；已注册配置 `configs/cell_specs/lg_mj1_spec.py`、`configs/internal/joule_mj1_7d_prior_margins.json`、`configs/mscc_simulation.json`、`configs/internal/sbi_0p1c_real_split.json` 零改动；负极严格按**纯石墨力学**处理，零 SiOx/复合假设；`parameter_truth_available=false, verdict_emitted=false, exact_waveform_match=false`）。成果入口见 [Achieve.md](Achieve.md)，完整实算索引见 [MSCC 索引](results/MSCC/README.md#issue-30-高精度热加载与百圈验收)。

### 本阶段已核实定论

- **前置收口已落地主干 `codex/mscc-engine`**：
  - Track B（Layer-2 精确 $Q_{\text{eq}}$ + 41D `qeq_local_phys + cell_equal`，开发 4 折 CV `60/90`、验证 `28/33` MAE `3.168 mAh`）已合入主干 **`627473a`**（5 组回归 `104 passed, 1 skipped`）。
  - 23 个过期 worktree/分支与 `16.91 GiB`（`179,490` 文件）已取代 `results/` 产物已完成依赖核查与清理并提交 **`e02d5c1`**（文档零断链）。
- **三轨 72 项纯石墨负极方程级诊断（E1 + E2 + E3，全部 `development` 锚点 `cell_9/17/23`，单核百圈 `CPUcompute` 实测，经 Lead A 独立全量复算一致）**：
  - **执行与守恒**：固定分母 `72` 项中 **`67` 项完整完成百圈 + 101 点严格单调递减 + 完整终点名义 RPT**（E1 `22/24`、E2 `23/24`、E3 `22/24`），5 项 Anchor C（`cell_23 R200→300 H`）第 1 圈物理/协议失败均如实保留在固定分母；全部适用跨选项/机制迁移 `option_migration_pore_delta_m3 = 0.0 m³`（E2 `20/20`、E3 `18/18`）；全 72 项最大残差 Li `1.071e-11 mol`、EC `3.469e-18 mol`、体积/固体置换 `2.190e-21 m³`（远低于 `2e-9 mol / 1e-11 m³`）。
  - **E1 · 中间应力 LAM 与 `+150 μL` 无干涸对照（Slurm `54983`，[e1_summary.json](results/MSCC/joule_mj1_mscc_capacity_acceptance/diagnostic/e1_intermediate_lam/e1_summary.json)）**：
    - 倍率排序 **`0/6` 达标**（全为 `M > D > H`）；但 `+150 μL` 无干涸对照将锚点 B 的 `L100` 由 `50.38 / 49.04 / 44.35 mAh` 骤降至 `12.61 / 12.23 / 10.96 mAh`（差中之差 `D-M = +0.960`, `H-M = +4.383 mAh`），确证**约 75% 的 B0 衰减源于干涸缩域，且干涸将 `M > D > H` 反转放大了 `~4.4 mAh`**。
    - 唯一通过凸性加速曲率门槛的候选为 `B_D_bn-5.5_bp-8_r0`（`L100 = 192.10 mAh`，四段 `33.0 / 45.0 / 55.3 / 58.9 mAh`，`b4-b1 = +25.89 mAh`）；`β_n = -6.0`（`79.35 mAh`, `b4-b1 = +2.55 mAh`）已呈凸性加速但略低于 `0.15 b1`。
  - **E2 · 镀锂占孔解耦（`λ=0`）与纯石墨力学/LAM（Slurm `55035`，[e2_summary.json](results/MSCC/joule_mj1_mscc_capacity_acceptance/diagnostic/e2_plating_porosity_graphite_lam/e2_summary.json)）**：
    - **纯石墨 `asymmetric_stress`（`β_n = -6.56`，同时计入快充压缩切向应力）是全部 72 项中唯一将 `D > M` 翻正的机制**：锚点 B `M/D/H = 61.27 / 62.09 / 59.39 mAh`（`D-M = +0.821 mAh`，较 B0 `-1.34 mAh` 翻正 `+2.16 mAh`；`H-D = -2.695 mAh`，缩窄近半）；`stress_and_reaction` 仍 `M > D > H`；纯石墨 `ai2020`（`B/D`）稳定完成百圈（`51.58 mAh`, `b4-b1 = -2.21 mAh`）。
    - **镀锂去占孔（`λ=0`）反证原假设**：在 `r07`（10×$\gamma_0$）上将 `λ=1→0` 使 `L100` 反向增大 `+10.0~14.2 mAh`、`H-D` 从 `-5.7` 恶化至 `-6.9 mAh`，且使 A/B 12 项起点分支漂移 $d = Q_0 - Q_{\text{reload}}$ 多偏 `-3.18 ~ -5.83 mAh`（Lead A 已于 `CPUcompute` 同尾态控变量复核确证为真实孔容/干涸物理耦合，非交接缺陷）。
  - **E3 · 混合限速 SEI（`EC` / `VonKolzenberg2020`）与有限储液（`+25/+50 μL`）（Slurm `54982`，[e3_summary.json](results/MSCC/joule_mj1_mscc_capacity_acceptance/diagnostic/e3_mixed_sei_reservoir/e3_summary.json)）**：
    - 倍率排序 **`0/7` 达标**（`EC` 进一步恶化至 `D-M = -8.11, H-D = -7.60 mAh`），加速曲率 **`0/4` 达标**；10 项注液候选均记录到精确储液耗尽圈（`c25 / c44–55 / c57 / c99`）且同圈出现首次可访问面积下降并产生局部拐点（如 `B_D_r25` `3.2→4.8→11.9→11.2 mAh`），但百圈总量（`12.6–37.8 mAh`）低于 `66 mAh` 门槛；`VonKolzenberg2020` 严格 `100×6` 子步稳定性审计 **`8/9` 通过**（`VK_C_H_r0` 保持 `INCOMPLETE`）。
- **代码整合与跨家族审查状态**：
  - 统一整合分支 **`feat/mscc-e2-integration`**（worktree `/home/zxsun/BetaBattery/worktrees/e2-equation-diagnostic-integration`）整合了 E1/E3 共享桥、E2 纯石墨力学与镀锂占孔解耦及统一 CLI（23 文件，`configs/` 0 改动）。
  - 经 **Lead A（`gpt-6.2-sol / xhigh`）三轮对抗审查**（达 `TEAM.md §3` 三轮封顶）：全部 72 项科学实算与 `λ=0` 物理归因复算通过；R1/R2 发现的 6 类合同护栏问题及 R3 最终检出的 3 处 CLI 边界微绕过（`aggregate_preflight` `purpose` 校验、嵌套/顶层 `equation_diagnostic` 一致性、截短 CC 精确 `VoltageTermination + 4.2` 截断）均已在提交 **`a958b35`** 闭合，并在 `CPUcompute` 通过全量定向回归（`58 passed` + 前 6 组 `202 passed` = `260 passed`）及 72 项只读统一重核。**代码暂留独立 worktree，待人类裁决后合入 `codex/mscc-engine`。**

### 待人类决策

1. **代码合入与工作树收尾**：是否将 `feat/mscc-e2-integration@a958b35`（零 `configs/` 改动，全量 7 组回归通过，`test` 保持封存）合入 `codex/mscc-engine`，并清理 3 个已收口工作树（`worktrees/e2-equation-diagnostic-integration`、`t3-05e47d29-*`、`t3-0814a571-*`）及对应临时分支。
2. **Issue #30 下一阶段方程攻关方向**（基于 72 项已核实证据，请选定优先项）：
   - **方向 A（推荐）**：组合 **`asymmetric_stress`（纯石墨快充压应力 LAM，`β_n ∈ [-6.2, -5.8]`）× 有限储液/干涸分账拆解**（同步追踪耗尽前后可访问比例 $f(t)$ 与单位可访问容量 $Q/f$），检验能否在纯石墨力学框架下同时跨过 `H > D > M` 与 `L100 ≈ 95–107 mAh` 凸性跳水双门槛。
   - **方向 B**：探索**高倍率加速侧反应动力学**（如镀锂交换电流/过电势敏感度或热-电耦合温升效应），补足 `H` 相对 `D` 仍偏低 `2.70 mAh` 的倍率敏感度缺口。
3. **暂缓项重启与否**：是否继续暂缓原备选项 3（用已合入主干的 B2 冻结 11D 起点 `28/33` 替换 `n8_s44` 重测 `v5_rpt` 24 验证区间），或现在同步启动。

入口：[Issue #30](https://github.com/Dianzhuanshaokao/BetaBattery/issues/30) · [E1 汇总](results/MSCC/joule_mj1_mscc_capacity_acceptance/diagnostic/e1_intermediate_lam/e1_summary.json) · [E2 汇总](results/MSCC/joule_mj1_mscc_capacity_acceptance/diagnostic/e2_plating_porosity_graphite_lam/e2_summary.json) · [E3 汇总](results/MSCC/joule_mj1_mscc_capacity_acceptance/diagnostic/e3_mixed_sei_reservoir/e3_summary.json) · [B0 M/D/H 交叉](results/MSCC/joule_mj1_mscc_capacity_acceptance/diagnostic/c1b_mechanistic_audit/b0_mdh_cross_summary.json) · [C1-B 分账审计](results/MSCC/joule_mj1_mscc_capacity_acceptance/diagnostic/c1b_mechanistic_audit/c1b_ledger_decomposition.json) · [B2 验证 28/33](results/MSCC/joule_mj1_mscc_capacity_acceptance/endpoint_reload_summary_n8_qeq_capmedoid64_s0_hash_val.json) · [MSCC 索引](results/MSCC/README.md)
