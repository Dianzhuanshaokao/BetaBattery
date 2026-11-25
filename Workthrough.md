# 当前任务

## Issue #30：P0–P2 执行收口与跨家族终审通过（2026-11-26）

范围保持 Joule LG MJ1 **405 个 RPT 端点、324 个相邻区间**（`test` 继续封存，0 次验收前向运行，`release_ready=false`）。依据人类裁决（**D1:B / D2:B / D3:B / D4:A / D5:A**），P0–P2 全部工程修复与集群验证已收口，经 Lead A（Codex GPT-6.2 Sol）三轮对抗审查通过（`APPROVE_WITH_MINOR_NOTES`，`82 passed`），最终结论已同步至 [Issue #30](https://github.com/Dianzhuanshaokao/BetaBattery/issues/30)。详细实算索引见 [MSCC 索引](results/MSCC/README.md#issue-30-高精度热加载与百圈验收)，有效交付见 [Achieve.md](Achieve.md)。

### 本阶段已核实定论（分支 `codex/mscc-engine`，基线至 `9b6523e`）

- **P0 / P1 仓库与门禁治理（`c1b1ed3..9b6523e`，`82 passed`）**：
  - 主检出 27 个历史未提交文件已拆组提交并清理临时备份（`results/` 与中间模型权重不入 Git；`worktrees/issue-30-mscc-capacity-drift` 未混入主树；临时 `scratch/` 脚本已全部删除）。
  - 严守 `405/324` 总账与严格 `<5 mAh` 门槛：修复 `run_one_endpoint_reload` 规范 `cell_split` 校验、`aggregate_endpoint_acceptance` 指定目录优先、精确 `60/48` 验证键投影与强制逐行模型归属核验（防止旧模型成果归属新模型）、Phase 2 回放按规范 `cell_id` 触发 `test` 门禁并精确核对 33 登记验证键、D2:B 只读分层统计（`rpt100` 链原点、`[67,74,75,78]` 缺测单列、`tail_ge66` 按实测区间降幅定义）、D5:A 历史暴露（`cell_22/43/66` vs 9 零接触芯）与 `inputs.json` 全身份校验检查点溯源。
- **D1:B 确定性域内 11D 中位点（`92c1065` / `2bae28a`，`53933` + `53961`）**：
  - 仅在 `development` 90 个可用端点选优：`n8_medoid64_s0_hash`（64 个域内粒子标准化中位点，每端点 1 次 P2D 回放、零残差搜索）获 **`88/90`（97.8%，`0` 崩溃，MAE `1.767`、均值偏差 `+0.027 mAh`）**，显著优于 `n8_draw_s0_fixed`（`74/90`，MAE `3.783`，偏差 `-3.783 mAh`）与 `n8_draw_s0_hash`（`76/90` 落盘，含 3 例 `IDA_CONV_FAIL` 崩溃）。
  - 冻结该规则执行唯一一次 `validation` 33 端点验证（`53961`）：**`24/33`（72.7%，投影 60 键台账 `24/60`）** 通过 `<5 mAh`（较注册 `seed=0` 的 `18/33` 提升 `+6` 例），32 例有限误差 MAE **`3.327` / 中位数 `2.450` / 均值 `+0.159 ± 4.164 mAh`**（消除 `-4.37 mAh` 负偏），`8` 例超差（`5.22–8.88 mAh`）、`1` 例 `execution_failed`（`cell_26_rpt_300` `IDA_CONV_FAIL`，按合同保留）。
- **D4:A 真实 P2D 7D 角点可达性探测（`53909`，12/12 COMPLETED）**：
  - 在 3 个关键锚点上测试已注册 Li2025 7D 先验盒角点 `[-17.0, -4.522879, -5.60206, -8.60206, -8.0, -8.0, -20.0]`：`cell_73 R300→400 M` 仿真仅降 **`58.48 mAh`** vs 实测 **`144.94 mAh`**（缺口 **`-86.46 mAh`**）；`cell_30 R400→500 H` `45.81` vs `47.30 mAh`；`cell_18 R300→400 H` `43.18` vs `48.25 mAh`。将 `theta2..6` 全部从先验众数推至角点，三锚点增量合计仅 **`+0.277 / +0.581 / +0.354 mAh`**。证实**已测试起点与注册先验角点存在结构性可达缺口**（未作 7D 全盒全局寻优证明），暂不投入 ~17.3k 圈补建 173 条缺失链。
- **P2-C Predictor v4 原生 PDE 标度代理 + 2D SEI 盒反演 + D3:B 严格截断 Retention（`1665660` / `4cdf1da` / `68d5dc7`，`54032` 48/48 COMPLETED）**：
  - 采用 PyBaMM 原生 PDE 标度拟合代理（`L0 = ratio·(0.64/ε_s,n)·10^V`、面积前置因子 `ε_s,n/0.64`；dev 9 芯 LOO 选中 `planar_sei_mol` 代理，`<5 mAh` 命中率由 v3 `34.1%` 升至 **`59.0%`**，MAE `6.051 mAh`）+ `201×201` 2D SEI 盒反演 + `export-frozen` 纯推理子命令。
  - **同口径 24 个 `validation` 区间实测（基于 `4cdf1da`、沿用 `n8_s44` 起点与 v1 Cycle-0 缓存、跨协议 `exact_waveform_match=false`；48 键投影来源为 `16 phase2_mscc_chain + 5 mdh_multi_rpt + 3 mdh_rpt200_legacy + 24 unavailable`）**：
    - **`v4_rpt`（纯 RPT 默认基线）**：**`12/24`（50.0%）** 四门全过（超越 v1 `10/24`、v2 `4/24`、v3 `9/24`），全量 MAE/中位数 **`12.773 / 5.375 mAh`**；`<66 mAh` 非 rollover（21 段）**`12/21`（57.1%）、中位数 `4.531 mAh`**；`≥66 mAh` rollover（3 段）`0/3`、MAE `52.665 mAh`；ErrB 与 v3 逐位一致，ErrC 绝对中位数由 `4.553` 降至 **`3.751 mAh`**（Cycle-0 实测有至多 `0.950 mAh` 变化）；`1` 例反演饱和（`cell_30 R400→500`，可达上界 `48.76 mAh`）。
    - **`v4_ret`（D3:B 严格截断 `cycle <= start_rpt_cycle` 对照）**：`9/24`（37.5%），全量 MAE 降至 **`12.500 mAh`**、`≥66 mAh` MAE 降至 **`48.688 mAh`**，但 `<66 mAh` 仅 `9/21`（中位数 `5.589 mAh`）。终审后 `68d5dc7` 已改为折内严格嵌套 `shrinkage_weight` 与 `alpha` 并取消分折前填补（57 芯 171 区间嵌套 LOO：`10.581` vs 纯 RPT `11.239 mAh`）。

### 待人类决策（下一步可选方向）

1. **保持 `test` 封存并阶段性收口 Issue #30**：保留 `v4_rpt` 为当前 `n8_s44` 条件下的纯 RPT 开发基线，记录 D4:A 角点可达缺口与 D1:B 验证泛化离散度（`24/33`）。
2. **可选低成本联合验证（24 核约 2.5h）**：将同一组 24 个 `validation` 区间固定使用 `v4_rpt` 冻结 7D 预测器、起点替换为零验证挑种的冻结 **`n8_medoid64_s0_hash`**，实测 11D+7D 端到端无挑种组合表现。
3. **长期科学议题（须新立项/人类裁决）**：若需突破 `≥66 mAh` rollover 与高倍率 H 协议不可达缺口，须跳出现行 25°C 等温 Li2025 7D 先验盒，独立研究跳水机理（如镀锂/裂纹非线性触发与先验重标定）或提升 N8 未见电芯容量泛化。

入口：[Issue #30](https://github.com/Dianzhuanshaokao/BetaBattery/issues/30) · [验收CLI](scripts/joule_mj1_mscc_capacity_acceptance.py) · [7D预测器CLI](scripts/joule_mj1_mscc_7d_conditional_predictor.py) · [D1:B 冻结验证汇总](results/MSCC/joule_mj1_mscc_capacity_acceptance/endpoint_reload_summary_n8_medoid64_s0_hash_val.json) · [D4:A 角点可达性汇总](results/MSCC/joule_mj1_mscc_capacity_acceptance/diagnostic/d4a_7d_corner_reachability/aggregate_d4a_summary.json) · [v4_rpt 冻结规格](model/7D/joule_mj1_mscc_7d_conditional_dev_frozen_v4_rpt/predictor_spec.json) · [v4_rpt 验证汇总](results/MSCC/joule_mj1_mscc_capacity_acceptance/n8_s44_holdout_validation_runs_v4_rpt/validation_acceptance_summary_provenance.json) · [v4_ret 验证汇总](results/MSCC/joule_mj1_mscc_capacity_acceptance/n8_s44_holdout_validation_runs_v4_ret/validation_acceptance_summary_provenance.json) · [MSCC索引](results/MSCC/README.md)
