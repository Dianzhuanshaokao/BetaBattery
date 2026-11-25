# 当前任务

## Issue #30：全电芯 11D、7D 与 MSCC 联合验收（2026-11-25 阶段收口与三方复核定论）

范围为 Joule LG MJ1 **405 个 RPT 端点、324 个相邻区间**。缺测、缺检查点、失败和阈值失败均保留在分母；整芯 `test` 保持封存；同区间拟合回放仅记为可行性证据。三方对抗复核定论已回复至 [Issue #30](https://github.com/Dianzhuanshaokao/BetaBattery/issues/30)，详细轨迹见 [MSCC 索引](results/MSCC/README.md#issue-30-高精度热加载与百圈验收)，有效能力见 [Achieve.md](Achieve.md)。

### 阶段收口与三方复核核实状态（主检出含 27 未提交文件；`a782845` 仅解析 13 键）

- **11D 热加载基线与选种审计**：`Model N8 (seed=44)`（[权重](model/11D/joule_mj1_phase2_n8_r1r2_atomic_svd10_s1)）在主检出当前代码下（`135` 可解析检查点：`98` `phase2_mscc_chains` + `24` `multi_rpt` M/D/H + `13` 旧 RPT200 M/D/H）得 Joule 实测 **`119/405`** 通过（`dev 90/90`、`val 29/33`，`0` 执行失败，`4` 超差 `5.09–7.44 mAh`，`266` 缺检查点，`4` 缺观测，`12 test` 封存；通过项来源为 `92 + 17 + 10`）；Phase 2 `val_replay` 为 Joule `8/9` + 合成 MSCC `21/24`。**审计纠偏**：`endpoint_evaluation.py:639` 每次调用重置 `torch.manual_seed(seed)` 致共享提案流；同权重 `N8` 在 33 validation 端点上 `seed=0` 为 `18/33`（均值 `-4.37 mAh`）、`seed=44` 为 `29/33`（均值 `+0.33 mAh`，`r=0.9524`，差值 `+4.70 ± 1.14 mAh`），`seed=44` 含验证选种偏差；合规基线仍为 `seed=0`，拟改确定性域内代表点须经人类裁决（D1）。
- **检查点来源混杂与历史暴露**：
  - `scripts/joule_mj1_mscc_chain_export.py:30-71,111-113,148-150` 证实现有 27 条 `phase2_mscc_chains`（108/108 段）使用了随机合成动作 `rng(7000+cell)`（与 324 注册动作全部不一致）并沿用旧名义 M/D/H `formal_seed7_corrected` 7D 查询。
  - `test` 保持 0 次验收前向运行、继续封存，但已透明登记历史暴露：`cell_22/RPT200` 做过 Phase 1 观测残差搜索，`cell_22/43/66` 各已有 4 个历史检查点（共 12 个）。
- **同区间拟合回放可行性证据（单列，不计入独立验证）**：[14 个区间](results/MSCC/joule_mj1_mscc_capacity_acceptance/n8_s44_fit_replay_runs)（9 `dev` + 5 `val`，覆盖 `{M,D,H} × {RPT200,300,400}` 全部 9/9 格，`terminal_observation_used=true`）经诊断评分四门全过（`-2.948 ~ +4.265 mAh`）；`cell_18 RPT300→400` 池最优 `+5.692 mAh`。
- **零泄漏 7D 条件预测器三版对照（同一 `validation` 24 区间，`terminal_observation_used=false`，前向 24/24 用注册动作，起点检查点混用 `16` 合成链 + `5` multi_rpt + `3` 旧 RPT200）**：
  - **v1**（`53815_[0-23]`，[模型](model/7D/joule_mj1_mscc_7d_conditional_dev_frozen_v1/predictor_spec.json) · [产物](results/MSCC/joule_mj1_mscc_capacity_acceptance/n8_s44_holdout_validation_runs)）：`24/24` 单调净降，**`10/24`** 四门全过，中位数/MAE **`7.48 / 12.84 mAh`**。
  - **v2**（`53839_[0-23]`，[模型](model/7D/joule_mj1_mscc_7d_conditional_dev_frozen_v2/predictor_spec.json) · [产物](results/MSCC/joule_mj1_mscc_capacity_acceptance/n8_s44_holdout_validation_runs_v2)）：`23/24` 完整轨迹，**`4/24`** 四门全过，中位数/MAE **`12.99 / 19.12 mAh`**。
  - **v3**（`53863_[0-23]`，[模型](model/7D/joule_mj1_mscc_7d_conditional_dev_frozen_v3/predictor_spec.json) · [285 粒子清单](model/7D/joule_mj1_mscc_7d_conditional_dev_frozen_v3/training_particles_manifest.json) · [产物](results/MSCC/joule_mj1_mscc_capacity_acceptance/n8_s44_holdout_validation_runs_v3)）：`24/24` 单调净降、26 份 JSON 逐字节复现，**`9/24`** 四门全过（全量 **`9/324`**），中位数/MAE **`7.59 / 13.50 mAh`**。**误差标签纠偏**：`0.561 mAh` 为 `|Q0_act - Q0_pred|`（读 v1 第 0 圈缓存），真实起点 `MAE(|Q_reload - Q_obs_start|) = 2.623 mAh`、`MAE(|Q0_act - Q_obs_start|) = 3.522 mAh`，无缓存 Ridge 回退 LOO MAE `5.46 mAh`。15 例失败中 **7 例 B 主导**（dev 171 段加截至起点 `Retention.csv` + `0.1C` PIOV 最优 LOO MAE `9.01 mAh`、`38.6%` `<5 mAh`；Kim et al. *Joule* 2026 Eq.6 容量水平 MAPE `0.81% ≈ 24.7 mAh`）、**8 例 C 主导**（`C = req - act` 与 `planar_sei_mol` `r=+0.750 / ρ=+0.769`，24 例 `theta0` 挤在先验顶 5.7%，285 粒子最大采样衰减 `70.58 mAh`；真 P2D 全 7D 角点可达性待测）。

### 待办（P0/P1 工程治理）与待人类裁决（D1–D5）

1. **P0（立即可执行，零新算力）**：按逻辑拆分审阅并提交主检出 27 个未提交文件（清理 `*.bak-20261123-team`，不入 Git `results/`/权重），使仓库回到可复现基线；`worktrees/issue-30-mscc-capacity-drift` 独立审阅不混入主树。
2. **P1（最小门控修复，不削弱标准）**：修复 `run_one_endpoint_reload:2056`（走 `_roster_cell_split`）、`aggregate_endpoint_acceptance:2215`（指定目录优先）、全量 405/324 投影出精确 60/48 验证键供 `_require_test_release_artifacts` 核验、检查点新增 `checkpoint_provenance_class`，及 `test_joule_mj1_mscc_7d_precheck.py:458` 环境变量感知路径。
3. **待人类裁决（详见 Issue #30 评论，D1–D5）**：① D1 11D 沿用 `seed=0` vs dev 预注册确定性域内代表点；② D2 405/324 全键硬门 vs 保留总账并分层放行（11D 与同协议合成 MSCC 坚守 `<5 mAh`，RPT100 单列链原点、4 芯缺测豁免、跨协议 Joule 增分布指标）；③ D3 误差 B 仅用 RPT vs 允许截至起点 `Retention.csv` 子任务；④ D4 少数锚点（含 `cell_73 R300→400`）真 P2D 全 7D 角点对照 + 原生 $L_{\mathrm{SEI}}$ 响应面修复及后续 173 链预算；⑤ D5 `test` 历史暴露（`cell_22/43/66`）分账披露 vs 重构切分。

入口：[Issue #30](https://github.com/Dianzhuanshaokao/BetaBattery/issues/30) · [验收CLI](scripts/joule_mj1_mscc_capacity_acceptance.py) · [7D预测器CLI](scripts/joule_mj1_mscc_7d_conditional_predictor.py) · [N8_s44 405端点汇总](results/MSCC/joule_mj1_mscc_capacity_acceptance/endpoint_reload_summary_n8_s44.json) · [v3冻结模型](model/7D/joule_mj1_mscc_7d_conditional_dev_frozen_v3/predictor_spec.json) · [v3验证产物](results/MSCC/joule_mj1_mscc_capacity_acceptance/n8_s44_holdout_validation_runs_v3) · [MSCC汇总索引](results/MSCC/README.md)
