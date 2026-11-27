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
- **代码整合、合入与环境收尾**：
  - `feat/mscc-e2-integration@a958b35` 已无冲突合入 `codex/mscc-engine`（合并 SHA **`7531ac15afcb7ca82388c67b0a955a029671d66b`**；零 `configs/` 改动，未触碰既有 `results/` 与 `test` 封存，未 push）。
  - 合并后既定回归 `PYTHONPATH=src:. /home/zxsun/miniconda3/envs/pp/bin/pytest -q tests/test_joule_mj1_adjacent_rpt_mscc.py tests/test_joule_mj1_dryout_bridge.py tests/test_joule_mj1_dryout_observables.py tests/test_joule_mj1_mscc_capacity_acceptance.py tests/test_joule_mj1_porosity.py tests/test_joule_mj1_wetted_domain.py tests/test_joule_mj1_wetted_domain_forward.py` 实测 **`260 passed, 202 warnings in 114.13s`**（覆盖 `equation_diagnostic=None` 与未设置 `metal_porosity_lambda` 默认路径）；补测 `test_joule_mj1_mscc.py` + `test_documentation_layout.py` **`41 passed in 4.90s`**。
  - 已核实 `feat/mscc-equation-diagnostics@4cf5322` 的「孔迁移审计」两处改动（`option_migration_pore_delta_m3` 聚合及单测）已在 `a958b35` 完整覆盖并进一步取消 fallback 硬化；`3e49f36` 已为 `a958b35` 祖先。已删除 3 个已收口工作树（`worktrees/e2-equation-diagnostic-integration`、`t3-05e47d29-2f7d46517fdcd5e3`、`t3-0814a571-c8f51ff9c3bc8403`）及 3 个临时分支（`feat/decouple-metal-porosity`、`feat/mscc-e2-integration`、`feat/mscc-equation-diagnostics`）。

### 当前推进与待办

1. **Direction A（纯石墨 `asymmetric_stress` × 有限储液 36 项网格，已完成 — [direction_a_summary.json](results/MSCC/joule_mj1_mscc_capacity_acceptance/diagnostic/direction_a_asym_stress_reservoir/direction_a_summary.json)）**：
   - **固定分母与执行（Slurm `55103_[0-32]` + 硬化聚合 `55170`）**：Anchor B（`cell_17 R400→500`）× `M/D/H` × `β_n ∈ {-6.56, -6.2, -6.0, -5.8}` × 额外储液 `{0, +25, +50} μL`（36 项网格中复用 E2 `β_n=-6.56, r=0` 3 项，新任务 **33** 项）。33 项均完成 100 圈及完整终点 RPT，严格 101 点分叉序列 **`32/33`**（`dirA_B_M_bnm6_r25_asym_stress` 第 31 圈独立分叉探针 `cycle_boundary_rejected` 致 `100/101` 点，按固定分母保留；其终点 RPT 净降 `87.925 mAh`）；全 36 项最大残差 Li `7.655e-12 mol`、EC `3.469e-18 mol`、体积/固体置换 `2.168e-21 m³`，`36/36` 通过守恒与跨选项迁移审计。
   - **双门槛、倍率排序与与 Issue #30 差距（经 Lead A 只读会商确认）**：
     - **`9/12` 三元组达成 `H > D > M`（`>0 mAh`），`8/12` 满足双差均 `>1 mAh`**（仅 `β_n=-6.56, r=+50 μL` 为 `D-M=+0.805, H-D=+0.661 mAh`）。
     - 严格双门槛（`H > D > M` 且 `L100 ∈ [95, 107] mAh` 且通过 E1 凸性门槛且三元组严格 101 点单调）命中 **`1/33`（`1/36`）**：`dirA_B_M_bnm6_r0_asym_stress`（`L100 = 105.571 mAh`, `b4-b1 = +8.14 mAh`, 三元组 `105.571 < 117.820 < 126.476 mAh`），但其终点 `2.871212 Ah` 较 `cell_17 R500` 实测 `2.879483 Ah` 偏低 **`-8.271 mAh`**（直接热加载约 `-1.872 mAh`、`Q0` 较实测 R400 低约 `9.429 mAh`）；原协议 `D/+25 μL` 终点误差约 `-2.370 mAh` 但同组 `M` 缺第 31 圈探针。四个 `β_n` 水平均在注册 `negative_lam_rate` 盒 `[-18, -8]`（众数 `-8.546775`）之外，属盒外机制可行性证据；压缩/拉伸双通道等系数（`10^β_n`）尚待与原方程在盒内配对及跨锚点 A/C 检验。
   - **交互符号与 $Q/f$ 拆解**：加储液相对 `r0` 对 `H - D` 呈**分段双号**：`+25 μL`（`M/D/H` 于 c45/46–47/52–53 耗尽）使 `H - D` 略降（`Δ(H-D) = -0.056 ~ -0.231 mAh`）；`+50 μL`（`D/H` 全程未耗尽）使 `H - D` 显著增大（`Δ(H-D) = +3.039 ~ +3.356 mAh`）。`Q/f` 百圈损失随 `β_n` 呈单调 `H > D > M` 且几乎不依赖储液量。
2. **下一轮待批准攻关方向（与 Lead A 共识，暂未拉起）**：
   - **盒内方程配对（`log10 β_n = -8`）+ 跨锚点 A/B/C 与低衰减 `<66 mAh` 对照**，同步并行核对 **B2 11D 起点 → 7D Predictor 接口对齐**；根据盒内是否可迁移再裁决是否重建 Predictor 或单独评审新 LAM 方程/先验。
3. **明确暂缓 / 不做项**：
   - **B2+v5**（用 B2 `28/33` 11D 起点替换 `n8_s44` 重测 `v5_rpt` 24 验证区间）：继续暂缓。
   - **方向 B**（高倍率侧反应、热-电耦合）：暂不启动；`test` 保持封存、已注册 `configs/` 零改动、零 SiOx。

入口：[Issue #30](https://github.com/Dianzhuanshaokao/BetaBattery/issues/30) · [E1 汇总](results/MSCC/joule_mj1_mscc_capacity_acceptance/diagnostic/e1_intermediate_lam/e1_summary.json) · [E2 汇总](results/MSCC/joule_mj1_mscc_capacity_acceptance/diagnostic/e2_plating_porosity_graphite_lam/e2_summary.json) · [E3 汇总](results/MSCC/joule_mj1_mscc_capacity_acceptance/diagnostic/e3_mixed_sei_reservoir/e3_summary.json) · [B0 M/D/H 交叉](results/MSCC/joule_mj1_mscc_capacity_acceptance/diagnostic/c1b_mechanistic_audit/b0_mdh_cross_summary.json) · [C1-B 分账审计](results/MSCC/joule_mj1_mscc_capacity_acceptance/diagnostic/c1b_mechanistic_audit/c1b_ledger_decomposition.json) · [B2 验证 28/33](results/MSCC/joule_mj1_mscc_capacity_acceptance/endpoint_reload_summary_n8_qeq_capmedoid64_s0_hash_val.json) · [MSCC 索引](results/MSCC/README.md)
