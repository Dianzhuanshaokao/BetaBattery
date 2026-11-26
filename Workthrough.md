# 当前任务

## Issue #30 双轨联合收口：热加载提精 · 衰减单调 · 跳水机理证伪（2026-11-27）

范围保持 Joule LG MJ1 **405 个 RPT 端点、324 个相邻区间**（`test` 保持封存，0 次验收前向运行，`release_ready=false`；已注册先验 `configs/internal/joule_mj1_7d_prior_margins.json` 与 `configs/mscc_simulation.json` 未改动；`parameter_truth_available=false, verdict_emitted=false`）。详细实算与路径索引见 [MSCC 索引](results/MSCC/README.md#issue-30-高精度热加载与百圈验收)，有效交付见 [Achieve.md](Achieve.md)。

### 本阶段已核实定论

- **热加载精度突破（Track B，免 GPU 重训，100% 开发集拟合，`val/test` 重叠 = 0）**：
  - 在固定 `Model N8`（`rank=10`，历史上曾用 9 颗 `validation` 芯早停）64 粒子抽样基础上，引入精确解析准静态平衡容量窗口 $Q_{\text{eq}} = q_{2.5} - q_{4.2}$ 与 41D 预解极化/输运特征（`qeq_local_phys + cell_equal`）。
  - **开发集 4 折整芯 CV（90 个完全未见开发端点，Slurm `54718/54725` `42/42` COMPLETED）**：严格 `<5 mAh` 由 `52/90 (57.8%, MAE 5.372)` 提升至 **`60/90 (66.7%, +8 例, MAE 4.755, med 3.532 mAh, 0 崩溃)`**（`RPT400 14→18/24`、`RPT500 12→14/18`、`mdh_multi_rpt 8→12/18`）。
  - **冻结 33 端点 `validation` 三方同口径对照**（`64` 粒子 + `per_endpoint_hash s=0`）：
    - `D1:B (in_domain_medoid)`：`24/33 (72.73%)`，MAE `3.327`（`n=32`），`1` 崩溃（`cell_26 R300`），`8` 超差，`RPT300 3/9`、`RPT500 5/6`。
    - `B1 (14D baseline_14d)`（`54685`）：`24/33 (72.73%)`，MAE `3.382`（`n=33`），**`0` 崩溃**（已消除 `cell_26 R300` 崩溃），`9` 超差，`RPT300 6/9`。
    - **`B2 (41D qeq_local_phys + cell_equal)`**（`54783`）：**`28/33 (84.85%, +4 例)`**，MAE **`3.168`**（med `2.648`, `n=32`），`1` 崩溃（`cell_7 R300`），超差减半至 **`4`**，**`RPT200 9/9`、`RPT300 6/9`、`RPT400 7/9`、`RPT500 6/6`**，`phase2_mscc_chain 21/24 (87.5%)`，`model_attribution_verified=true`、`selector_attribution_verified=true`。
  - **代码审查与合并状态**：Lead A（GPT-6.2 Sol xhigh）完成三轮跨家族对抗复核（达 `TEAM.md §3` 三轮上限）；R3 唯一残留项（`layer2-aggregate` 同端点同切 `protocol_source` + `observation_qv_path`）已在分支 **`fix/b2-surrogate-validation`**（worktree `/home/zxsun/.t3/worktrees/BetaBattery/t3-68f75e8e-c561fcf2acac74ae`）提交 **`43e4575`** 闭环（4 组回归 **`101 passed, 1 skipped`**，两项对抗替换探针均拒、90 端点干跑复算 `60/90`），**尚未合入 `codex/mscc-engine`，待人类裁决**。
- **7D 百圈预测与衰减单调性（Track A1，Slurm `54654_[0-23]` / `54769` / `54770` 全部 COMPLETED，零代码改动）**：
  - 冻结 `v5_rpt` 在 24 个 `validation` 区间与 `v4_rpt` 同口径对照（`n8_s44` 起点，48 键溯源投影完整，`release_ready=false`）：严格 `<5 mAh` 由 `12/24` 升至 **`13/24 (+1)`**，全量 MAE `12.773 → 12.238`、中位数 `5.375 → 4.464 mAh`；非跳水段 `<66 mAh`（21 段）由 `12/21`（MAE `7.074`, med `4.531`）改善至 **`13/21`（MAE `6.136`, med `4.046 mAh`）**；跳水尾段 `≥66 mAh`（3 段：`cell_12 R300→400`、`cell_73 R200→300`、`cell_73 R300→400`）仍为 **`0/3`（MAE `54.946`, med `30.663 mAh`）**。
  - **单调性与复测精度**：**`24/24` 全段 101/101 有限点严格单调递减**（`max_step_delta ∈ [-0.4151, -0.1643] mAh`，`max_upjump = 0.0`），双重复极差 **`0.0 mAh`**，第 100 圈读出与完整终点名义 RPT 差值 **`0.0 mAh`**。
- **跳水与退化方程核心证伪（Lead A + Lead B 联合调研 + Track A2，Slurm `54720_[0-3]` / `54724` 全部 COMPLETED）**：
  - 同锚点、同 11D 抽样、同注册箱内角点 `B0` 的 `M / D / H` 六组交叉实测（`cell_9 R200→300` & `cell_17 R400→500`，`6/6` 完成 100 圈且 `101/101` 严格单调）确证：现行 PyBaMM 26.4.3 方程下（即便已含 `exp(-FΔφ/RT)`），**两条锚点均产出 `ΔQ_sim: M > D > H`（与真机 Joule MJ1 `H > D > M` 完全相反）**：
    - `cell_9`：`M 72.35 mAh (233.35 h) > D 71.11 mAh (188.38 h) > H 66.05 mAh (161.96 h)`（干涸可访问面积项占 `53.82–58.88 mAh`）；
    - `cell_17`：`M 50.38 mAh (225.34 h) > D 49.04 mAh (180.36 h) > H 44.35 mAh (153.95 h)`（干涸项占 `33.70–38.10 mAh`）。
  - 分账归因：SEI、净镀锂与干涸均因循环时长（`233 vs 162 h`）压过过电势加速而呈 `M > D > H`；**唯一呈正确 `H > D > M` 顺序的通道是 `LAM_n + LAM_p`**，但在注册先验箱内因 $\beta_{\text{LAM}} \le 10^{-8}\ \text{s}^{-1}$（比 `OKane2022` 参考量级低 `28×`）被锁死在 `0.5–0.9 mAh`。同时 C1-B 12 行分账审计表明：`r06`（`D_sei=-16.5`）仍呈减速型（$\sqrt{t}$）且破坏 Cycle-0 测量分叉（`Q_0 - Q_reload` 扩宽 `-16.2 / -9.9 mAh`）；`r07`（`gamma0=-4.602`）产出的死锂通过 `MaterialVolumePorosity` + `dryout.py` 占孔反而部分抵消干涸；仅 `cell_17 r12`（`LAM_n` 主导）呈现 25 圈凸性加速衰减（`32.15 → 33.66 → 36.06 → 37.17 mAh`）。

### 待人类决策

1. **Track B 合入裁决**：是否将 `fix/b2-surrogate-validation@43e4575`（仅修改 8 个 11D/测试文件，不动 `configs/`、`7D` 与 `test` 封存状态）合入 `codex/mscc-engine` 并清理临时 worktree。
2. **退化方程级跳水攻关立项（Lead A + Lead B 共识排序，须人类授权开展盒外/方程诊断）**：
   - **优先项 1（推荐）**：在开发集锚点（`cell_9 / 17 / 54`）上检验中间应力 LAM 量级（$\log_{10}\beta \in \{-7.0, -6.56, -6.0, -5.5\}$）及 `NE LAM × 干涸` 同锚点 `M/D/H` 交叉，核验能否同时恢复 `H > D > M` 倍率顺序、凸性跳水与 `Q_0 - Q_reload` 稳定。
   - **备选/后续项 2**：镀锂占孔-干涸解耦 & SiOx-石墨复合负极体积应变本构。
   - **备选/后续项 3**：混合限速 SEI（反应-扩散耦合）或初始外储液量假设。
3. **可选组合验证**：是否用 B2 冻结 11D 起点（`28/33`）替换历史 `n8_s44` 起点重测 `v5_rpt` 24 验证区间，量化 11D 提精对百圈终点的联合增益。

入口：[Issue #30](https://github.com/Dianzhuanshaokao/BetaBattery/issues/30) · [v5 验证溯源](results/MSCC/joule_mj1_mscc_capacity_acceptance/n8_s44_holdout_validation_runs_v5_rpt/validation_acceptance_summary_provenance.json) · [v5 单调诊断](results/MSCC/joule_mj1_mscc_capacity_acceptance/n8_s44_holdout_validation_runs_v5_rpt/validation_replay_diagnostics.json) · [B0 M/D/H 交叉](results/MSCC/joule_mj1_mscc_capacity_acceptance/diagnostic/c1b_mechanistic_audit/b0_mdh_cross_summary.json) · [C1-B 分账审计](results/MSCC/joule_mj1_mscc_capacity_acceptance/diagnostic/c1b_mechanistic_audit/c1b_ledger_decomposition.json) · [B2 开发 CV](results/MSCC/joule_mj1_phase2_ablation/c2_dev_4fold_cv/layer2_qeq_diagnostic/layer2_qeq_dev_4fold_cv_summary.json) · [B2 验证 28/33](results/MSCC/joule_mj1_mscc_capacity_acceptance/endpoint_reload_summary_n8_qeq_capmedoid64_s0_hash_val.json) · [MSCC 索引](results/MSCC/README.md)
