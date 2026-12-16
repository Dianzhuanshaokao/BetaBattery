# CCCV 与数字孪生结果索引


## Issue #37 非线性退化机理（已收束并关闭）

Dev51 实测诊断为 15 芯 clear sustained acceleration / 10 芯证据不足 / 26 芯未见明显加速（RPT 边界首圈回容 204/204 为正，中位 +27.60 mAh）。阶段二将现有 CCCV 逐圈 wetting/dryout 边界迁移与 EC 外账接入同参双支路：Cell55 RPT200→M cycles 201–300 的 P0 原生单支路衰减 **29.956086 mAh/100 圈**（官方归档 29.96 mAh/100 圈），P1 一致性/守恒全通（最大容量差 6.46e-6 mAh、整芯 Li 残差 5.16e-14 mol、EC 差 4.88e-13 mol）；官方尺度下 P3 局部 LAM r=4 相对匹配均匀基线末值 −2.03e-5 mAh、P2 固定接触电阻相对初始压降匹配均匀基线额外衰减 +0.0316 mAh/100 圈且减速，两者均无正反馈/膝点。阶段三使用 Stage A 原生 RPT400 checkpoint（DHMMM，401–500 M）做最后晚期配对：401–403 P0/P1 一致性/守恒/rest/reload 全通（容量差 2.415e-6 mAh、Li 残差 1.554e-14 mol、EC 差 6.757e-13 mol）；100 圈 U0/T1/P3/matched uniform 均衰减 20.578571 mAh，P3−matched final −1.288e-5 mAh（relative cycle401 −1.505e-5），局部 LAM B/A=4.000494、share 偏差 2.09e-6→2.12e-4、wetting 偏差 ≤9.81e-8、析锂过电位 0.3177→0.3262 V（无新增析锂），仍为极弱负反馈/无拐点（仅晚期敏感性）。但 Cell55 实测 1C 401–500 衰减 101.793 mAh、稳健 knee 427.5（early/late −0.4568/−0.9375 mAh/cycle，extra 35.09 mAh，ΔBIC 628.6）、RPT400 jump +25.617 mAh/half-life12 圈；模型基线仅衰减 20.579 mAh、略减速无膝点、RPT jump −2.402 mAh，未能重现实测晚期膝点/RPT 瞬态。结论：已测试条件下局部 LAM/固定接触空间异质性不是 MJ1 knee 主因；当前等温 11D+7D+官方边界基线仍不能解释实测晚期衰减，需按 #38 优先 Track A（非等温/可逆析锂）与 Track B（干净 Dev51 11D+7D 辨识）。结果与图索引见 [Issue #37 结果索引](issue37_nonlinear_degradation/README.md)；GitHub #37 已关闭（阶段三图嵌入评论，既有 gist commit `26e05d8cf288d30f0a8675c43dbe96ff0aebf80b`），#38 已补充结论评论。质量标志 `release_ready=false, parameter_truth_available=false, verdict_emitted=false, exact_waveform_match=false`。

## Issue #36 单核优化与多进程吞吐基准

在 PyBaMM 26.4.3 + CasADi + IDAKLU 方程、网格与分量容差完全不变的前提下完成单核剖析、单变量复用消融与 16 物理核多进程独立轨迹扩展评测（运行时缓存已强制启用并移除旧速度基线开关；历史消融基线结果保留于归档报告。评测严格仅用非留出纯开发集电芯 `cell_8/33/47/60`，零读取 `test48` / 留出六芯 / `sac`）：

- **Step 1 单核基线（`62357`，`c8`）**：构建+设置+交接占 93.1%（A）/ 94.4%（B），积分仅占 6.36% / 3.99%。[Round 1 基线报告](issue36_perf/round1_baseline/baseline_report.md)
- **Step 2 单变量消融（`62365`，`c8`）**：A Cycles 2–10 中位 `5.304 → 2.247 → 1.977 s`（**2.68×**），完整 RPT400 `111.606 → 79.194 → 68.416 s`（**1.63×**），全量物理/守恒/D401/切换/分叉/排序配对差均为 `0.0`。[Round 2 消融报告](issue36_perf/round2_ablation/ablation_report.md)
- **Step 3 多进程扩展（`62371`，`c6` 32 物理核）**：16 条纯开发集轨迹 × 6 阶段全通过（`16/16`、跨并发 IEEE-754 float64 位级一致），`baseline_p1` `58.62` → `optimized_p1` `120.20` → `optimized_p16` **`1,541.63 轨/小时`**（效率 `80.2%`，相对未优化单核 **26.3×**）；附 `c8` SMT-2 争用诊断对照（`62370`）。[Round 3 扩展报告](issue36_perf/round3_scaling/scaling_report.md) · [SMT 诊断归档](issue36_perf/round3_scaling_job62370_smt_diagnostic/scaling_report.md)

## Issue #33 第五轮实测精度

第五轮对照未证明固定 RPT100 11D 投影可修复 `cell_8` RPT400 误差；清洁 Dev51 endpoint-conditional 11D 仍是待验证候选。零静置 H/D 四臂结果触发预冻结停止规则，结论限于 `controlled_unified_D_post_treatment_rpt_interaction_only`。相关归档：[RPT400 起点投影与 sham 控制](issue33_digital_twin/round5/round5_round2_controls_report.md)、[匹配 sham 结果](issue33_digital_twin/round5/round2_cell8_sham/contrast2_matched_result.json)、[Dev51 边界签名](issue33_digital_twin/round5/round2_dev51_signature/dev51_boundary_signature_report.md)、[overhang 遥测与 smoke](issue33_digital_twin/round5/round3_overhang/overhang_telemetry_and_smoke_report.md)、[Dev51 Round 3 拟合](issue33_digital_twin/round5/round3_dev51/dev51_round3_report.md)、[Track 2A 来源审计](issue33_digital_twin/round5/round5_track2a_audit/track2a_source_lineage_report.md)、[H/D 四臂对照](issue33_digital_twin/round5/round5_hd_contrast/hd_four_arm_contrast_report.md)。

用户已批准 Path 1：`test48` 本阶段零新增读取或使用（Stage A Wave 9 已一次性使用并冻结）；六个预登记芯 `9/13/69/80/77/21` 本阶段仅做 R5 元数据存在性预检，未拟合、选模、前向模拟或评分。六芯评分与未执行的配对 overhang smoke 已退役。质量标志仍为 `parameter_truth_available=false`、`verdict_emitted=false`、`release_ready=false`、`exact_waveform_match=false`。

## Issue #33 第四轮连续 CCCV 研究

第四轮归档八个同起点单圈动作、M/A5 十圈及参数与起点敏感性、A5 百圈与完整原生 RPT 重载、同前态 RPT 边界配对，以及真实数据 A0/A1/A2 与 OPE 资格。 [科学证据与判定](issue33_digital_twin/round4/summary.md) · [独立复核](issue33_digital_twin/round4/independent_review.md)

## Issue #33 第三轮科学复算

[第三轮复算摘要](issue33_digital_twin/round3/summary.md)归档观测身份与时点验证、训练折支持域、递推与固定窗口模型对照、已归档物理轨迹与有效参数，以及 RPT200 单段策略和寿命里程碑。入口见[支持域](../../scripts/joule_mj1_support_diagnosis.py)、[健康状态](../../scripts/joule_mj1_health_transition_study.py)、[物理证据](../../scripts/joule_mj1_physics_evidence.py)和[单段策略](../../scripts/joule_mj1_short_horizon_study.py)。

作业 `60492` 完成 `cell_8` RPT200→300 原生 M 续接，补齐同链同动作 J 与 E10、斜率、曲率和隔离 0.1C 量测的单芯诊断。 [补证与复现](issue33_digital_twin/round3/physics/native_forward/summary.md)

## Issue #33 第二轮整改复算

开发集上下文、调用链验收、匹配观测预算的开环对照、策略支持域、分组区间校准与旧 DFN 逐圈 1C 配对集中归档在 [第二轮复算摘要](issue33_digital_twin/round2/summary.md)。第一轮原始报告保存在下列入口。历史 Track D 的 3.27 mAh 使用每段真实起点特征与 K50 Stage1 名义回放，评估预算与 RPT200 起点的连续 K0 前推不同。

## Issue #33 数字孪生阶段证据

本节汇总 A–E 的代码交付、实测验证范围与未满足条件。结果报告位于主工作树的 `results/CCCV/issue33_digital_twin/`；该目录按仓库约定默认忽略，不随本文档提交。开发集报告不构成独立外部评价，反事实模拟排序不代表实芯策略优劣。

| Track | 代码入口 / 报告 | 已交付及可追溯证据 | 阶段状态 |
| --- | --- | --- | --- |
| A — 通用观测与状态接口 | [观测/状态合同](../../src/cccv_simulation/twin_observation.py) | `TwinObservationHistory`、`TwinBeliefState`、`TwinActionPlan` 与 `TwinTransitionResult` 分离观测历史、当前状态、候选动作和转移上下文；`ObservationSource` / `AssimilationMode` 区分真实、模拟和无新观测。`assimilate_observation()` 只接受真实同化模式，拒绝模拟 Q–V/retention；`build_transition_context()` 按观测时点截断历史并要求明确拟执行动作。 | 接口已交付；按芯/时点的因果边界写入类型和校验。接口层不自行求解 DFN 或宣称参数真值。 |
| B — 反事实分叉与多区间前推 | [CCCV 引擎](../../src/cccv_simulation/cccv_engine.py)、[同起点 M/D/H 冒烟](issue33_digital_twin/track_b_physical_smoke/summary.md)、[200 圈物理验证](issue33_digital_twin/track_b_full_rollout/summary.md) | `fork_counterfactual()`、`run_counterfactual_interval()`、`run_simulated_rpt()` 支持显式 M/D/H 动作及带来源标记的续接检查点。`60377` 完成 `cell_8` 的 M→H 主链 200/200 圈，RPT200/300 各 38/38 批、144/144 步。两模式检查点保存成功。第 201 圈重载对照的原生场最大绝对差为 0。 | 父状态隔离，两个检查点均被名义校验拒绝。老化主链全电芯锂守恒残差最大 `5.146e-14 mol`，物理孔体积守恒残差为 `0 m³`。完整链覆盖一颗开发芯与一条动作序列。 |
| C — 动作条件化退化预测 | [预测器与指标](../../src/identification_7d/action_conditioned_degradation.py)、[Track C 报告](issue33_digital_twin/track_c_degradation/summary.md)、[分组校准复算脚本](issue33_digital_twin/track_c_degradation/evaluate_grouped_intervals.py) | dev57 的 1C 轨迹指标与离线审计逐项复算一致；这证明指标计算一致，不是未来轨迹预测准确性。Ridge+ExtraTrees 预测候选在 170 个 RPT200–400 区间上做外层 5 折整芯留出，内层拟合/校准也按芯互斥：K=0/20/50 MAE **7.78/4.80/3.69 mAh**，80% 覆盖 **84.1/84.1/82.4%**、90% 覆盖 **97.6/95.9/92.4%**。候选指标与 Track D 同化前评分均经 `pp` 复算并与归档值精确比对。 | 这是 dev57 内的端到端按芯交叉验证估计，不是独立外部评价；覆盖率是区间级经验值，同芯多区间仍相关。不可据此声称实芯任意动作反事实已验证。历史 B4 K=50 报告的名义 90% 覆盖 90.6% 复用了可能包含当前评价芯的跨折校准残差，只保留为探索性诊断。 |
| D — 早期寿命与控制衔接 | [Track D 报告](issue33_digital_twin/track_d_early_rul/summary.md)、[dev57 离线审计](issue33_digital_twin/offline_audit/summary.md) | 同化前 RPT200→500 终点评分：K=0 MAE/90%覆盖/均宽 **23.42 mAh/83.9%/90.8 mAh**；每 RPT 真实更新 **2.49/96.4%/35.3**；K20→50 **3.27/100.0%/44.7**。80% SOH 右删失率：0.1C 名义容量 **98.2%（1/57 达标）**、0.1C 相对 RPT100 **100%（0/56）**、1C 名义容量 **87.7%（7/57）**。 | 记录只到 500 圈，80% EOL 实测标签不足，禁止把域外外推当寿命真值。M/D/H 政策排名来自冻结模型的模拟：报告奖励下 `seq_HDH` 均值最高（0.201，72.7 min 充电时间代理、84.49% SOH@500、96.4% 约束满足）；`always_D` 0.069，`always_H` −0.019，`always_M` −1.035。奖励和排名仅是模型预测，不是实芯寿命收益；25°C 等温模型不是热安全证明。 |
| E — 工程一致性 | [模型与归档入口](../../model/README.md)、[项目 README](../../README.md#数字孪生-api-与证据边界) | 默认 7D-C。实验 7D-E v7 的 RPT100 K=0 与冻结 v6 等价，RPT100 使用独立的 P1 起点语义。严格模式在评分前校验 cohort 权限。 | `b0/e0` 坐标偏移纳入解析测试，公式变更待科学裁决。 |

代码集成回归为八组 **292 passed in 30.28 s**。`compileall`、文档测试与 `git diff --check` 通过。完整依据见 [Achieve.md](../../Achieve.md)。

### 因果与来源规则

- 名义 CCCV 续接仍按已执行历史及名义检查点来源校验。反事实分支必须给出候选 M/D/H 动作；模拟 RPT/检查点标记为 `counterfactual_simulated`，名义续接入口拒绝它们。
- 真实观察同化只使用 `real_observation` 来源，且不读取预测时点之后的观察/动作。无新真实观察的前推与模拟 rollout 保持独立来源，不把模拟容量写成实测标签。
- 当前证据字段为 `parameter_truth_available=false`、`verdict_emitted=false`、`release_ready=false`、`exact_waveform_match=false`。正式发布与关单待 Dispatcher 签认。

## Stage A CCCV（Issue #31）

同芯相邻 RPT 的同一次运行按[项目合同](../../AGENTS.md#stage-a-cccv-闭环)评分。M1 比较 11D 映射后模拟起点与实测起点，M2 检查百圈容量严格递减，M3 比较模拟终点与实测终点。M1、M3 的绝对误差均须小于 5 mAh。

## 已有证据

| 运行 | M1 | M2 | M3 | 证据范围 |
| --- | ---: | ---: | ---: | --- |
| [P1 六芯留一](../MSCC/joule_mj1_cccv_stage_a_uniform_native/p1_02_stage2/summary/stage2_summary.json) | 6/6 | 6/6 | 4/6 | RPT100 容量锚定及候选搜索的开发结果。M2 按该次报告口径，终点 MAE 2.985 mAh。 |
| [Phase 3 冻结开发运行](../MSCC/joule_mj1_stage_a_closed_loop/verify_summary.json) | 12/12 | 12/12 | 9/12 | 12 条区间均实际串接了条件 11D、CCCV 7D-B 和终点 RPT。联合 9/12，两组为 5/6、4/6，冻结整批验收未通过。 |
| [Phase 4 36 区间闭环与盲测对照](stage_a_7dc_closed_loop/summary.md) | 36/36 | 36/36 | 7D-C 11/24 / 7D-B 3/12(盲测) | 作业 `59733`/`59779`，Lead A 终审 `PASS_WITH_CAVEATS`。36/36 M1/M2/守恒全通，`test` 0/48 封存；18 验证区间 7D-C 全面优于 7D-B（联合 8/18 vs 7/18，MAE 12.59 vs 14.41 mAh）；官方 `verify=failed`。 |
| [Wave 3 纯开发 7D-D 13 区间闭环](stage_a_wave3/dev_7dd_closed_loop/summary.md) | 13/13 | 13/13 | 5/13 (p1_6 4/6) | 作业 `59871`/`59897`，严格纯开发（`val=0/test=0`），Opus 5.5 复核 `PASS`。1,300 圈守恒全通、饱和 `0/13`；7 路既往饱和膝盖段 MAE `17.98→11.06 mAh`（最大 `60.56→20.44 mAh`）。 |
| [Scheme 3A 7D-D 18 区间前瞻盲评](stage_a_wave3/val18_7dd_blind/summary.md) | 18/18 | 18/18 | 6/18 (`<10 mAh` 13/18) | 作业 `59898`/`59899`，Lead A 终审 `PASS_WITH_CAVEATS`。1,800 圈守恒全通（max Li `8.335e-14 mol`）、饱和 `0/18`、`test` `0/48` 封存；`val_all18` MAE `11.83` / RMSE `18.94` / max `59.49 mAh` 均优于 7D-C/7D-B，`7D-C` 严格 `<5 mAh` 仍为 `8/18` 领先。 |
| [Wave 4 纯开发 7D-E (K=20) 15 区间闭环](stage_a_wave4/dev_7de_closed_loop/summary.md) | 15/15 | 15/15 | 8/15 (`<10 mAh` 13/15) | 作业 `60023`/`60024`/`60025`（`7bb6afd`），独立口径 `online_causal_cycle_20`（严格 `val=0/test=0/roster=false`），Lead A 终审 `PASS_WITH_CAVEATS`。1,500 圈守恒全通（max Li `8.088e-14 mol`、孔体积 `0`）、反混并 `15/15`；全 15 区间 MAE `5.43 mAh`（同区间 13 路 `8.12→5.96 mAh`）、极端压力 `c13@400` 5 步缓降 `+1.16 mAh` 与 `c9@200` 拐点 `+2.83 mAh` 双过。 |
| [Wave 5 5A 冻结 7D-E (K=20) 18 区间前瞻盲评](stage_a_wave5/val18_7de_blind/summary.md) | 18/18 | 18/18 | 11/18 (`<10 mAh` 16/18) | 作业 `60046`/`60047`（`8e9e00e`），`online_causal_cycle_20` 独立口径，Lead A 终审 `PASS_WITH_CAVEATS`。1,800 圈守恒全通（max Li `9.384e-14 mol`、孔体积 `0`）、0 饱和、反混并 `18/18`、`test 0/48` 封存；`val_all18` MAE `6.52` / 中位 `3.07` / RMSE `11.43` / Max `39.49 mAh`（`val6` `5/6`、MAE `2.04 mAh`），全面大幅领先 7D-D/C/B。 |
| [Wave 5 5B 纯开发 RPT100→200 6 芯双留一闭环](stage_a_wave5/rpt100_dev6_closed_loop/summary.md) | 6/6 (P1) | 12/12 | K=0 6/6 / K=20 5/6 | 作业 `60121`/`60122`（6×4 锚点池，`cubic_u` LOO `0.18 mAh`，`alpha_20=0.6859`）+ `60150`/`60151`（12 路双留一闭环），Lead A 终审 `PASS_WITH_CAVEATS`。100% 注册 Li2025 先验 `[-20,-17]` 内、3,600 圈守恒与单调全通；`open_loop_k0` 联合 `6/6`（MAE `1.79 mAh`），`online_causal_cycle_20` 联合 `5/6`（MAE `2.42 mAh`）。 |
| [Wave 7 纯开发 7D-E v7 (dual K20→50 + 抛物线 SEI) 15 区间闭环](stage_a_wave7/dev15_dual_k20_k50_b0fix/summary.md) | 15/15 | 15/15 | 9/15 (`<10 mAh` 13/15) | 作业 `60241`（全开发 v7 + 18 折 LOO）+ `60260`（`b0` 对齐复跑）+ `60280`（`65 passed`），Lead A 终审 **`APPROVE`**（`93b7bed`）。1,500 圈守恒全通（max Li `8.299e-14 mol`、孔体积 `0`）、3 向反混并全通；DFN 实现偏差均值 `+0.0087 mAh`（MAE `1.70 mAh`）；MAE **`5.01 mAh`**（优于 Wave 4 `8/15` / `5.43 mAh` 及 Wave 3 `5/13` / `8.12 mAh`）。 |
| [Wave 8 冻结 7D-E v7 (dual K20→50) 复用 val18 五臂对照](stage_a_wave8/val18_7de_v7_dual_k20_k50/summary.md) | 18/18 | 18/18 | **13/18** (`<10 mAh` **17/18**) | 作业 `60281`/`60299`（`93b7bed` / 模型 SHA `6d367570...`），显式披露复用验证集，Lead A 终审 **`PASS_WITH_CAVEATS`**。1,800 圈守恒全通（max Li `6.095e-14 mol`、孔体积 `0`）、0 饱和、3 向反混并 `18/18`、`test 0/48` 封存；DFN 偏差 `+1.00 mAh`（MAE `1.17 mAh`）；`val6` **`6/6`（MAE `1.99`）**，`val_all18` MAE **`3.70`** / RMSE **`5.84`** / P90 **`6.93`** / Max **`19.29 mAh`**（Wilcoxon vs `K=20`: `p=0.0104`）。 |
| [Wave 9 一次性预登记独立 test48 终验（T1+T2）](stage_a_wave9/test48_final_evaluation/summary.md) | T1 33/33 (11D) / T2 11/11 (P1) | 44/44 | **34/44** (`34/48`; `<10 mAh` **41/44**) | 作业 `60300`（11 芯原生检查点）+ `60311`（T1 `33/33` `dual K20→50`）+ `60312`（T2 `11/11` `RPT100 K=0`），Lead A 终审 **`PASS_WITH_CAVEATS`**（支持关闭 #31）。4,400/4,400 严格单调、守恒 `44/44`（max Li `9.270e-14 mol`、孔体积 `0`）、3 向反混并 `44/44`；T1 联合 **`24/33`（`24/36`）**、MAE **`3.32 mAh`**（DFN 偏差 `+0.47 mAh`）；T2 联合 **`10/11`（`10/12`）**、MAE **`2.01 mAh`**（0 越界先验）；`cell_74` 4 条诚实保留分母 48。 |
| [c29 四锚点开发对照](../MSCC/joule_mj1_stage_a_nonlinear_m3/c29_shape_comparison/shape_scoring_summary.json) | 4/4 | 4/4 | 0/4 | 同一个 RPT200 起点的四个显式 7D 锚点。另一个锁定 11D 对照在 M1 停步。 |

Phase 3 的三个终点超差都发生在 M1、M2 已通过的区间。c60 的 RPT200→300 为 −6.41 mAh，c12 的 RPT300→400 为 +24.13 mAh，c26 的 RPT300→400 为 −8.70 mAh。[逐区间结果与 7D-B 拟合证据](../MSCC/joule_mj1_stage_a_closed_loop/README.md)

**c29 的 M1 通过。** 映射后的模拟起点为 3.118672 Ah，实测为 3.120641 Ah，误差 −1.969 mAh。3.180018 Ah 来自同一满充检查点未应用该次 11D 映射的原生模拟对照，两次模拟之差 −61.345 mAh 仅供诊断。c29 的 1C 形状使用更正件，M3 仍为 0/4。[M1 原始记录](../MSCC/joule_mj1_stage_a_nonlinear_m3/c29_shape_comparison/c29_rpt201_projection_protocol_contrast/m1_gate.json) · [原生模拟对照](../MSCC/joule_mj1_stage_a_nonlinear_m3/c29_shape_comparison/c29_rpt200_short_contrast/B1/rpt_200/rpt_protocol_record.json) · [1C 形状更正](../MSCC/joule_mj1_stage_a_nonlinear_m3/c29_shape_comparison/shape_scoring_1c_verified.json)

**Wave 1 离线诊断（零新求解，跨家族盲审 `PASS_WITH_CAVEATS`，0 P0 / 0 P1）。**
- 7D-B 开发集误差分解：57 dev 芯 / 170 区间 Stage-1 LOO MAE 11.74 mAh（最大 77.64 mAh），18 折双 LOO 等芯 MAE 11.83 mAh（Stage-1 主导 13.67 vs 截断 2.17 vs Stage-2 代理 2.11 mAh）；协议切换与 Stage-2 归一化 `log10(D_sei)` 两候选均恶化双 LOO，均不进入 Wave 2C（含探索期读取共享 `roster.json` 的 P2 程序性披露）。[7D-B 误差诊断](stage_a_diagnostics/seven_d_error_audit/summary.md)
- 1C 分段与原始松弛窗对齐：完整复现 Issue #31 评论 #10 全部基准；57 dev 芯 228 段实测中位 $J=+27.83$、$E_{10}=12.66$ mAh；18 芯 × 6 RPT 确认 `0..901` 行有效时钟、行 `902..1501` 缺钟、RPT500 缺 SOC 表；可核实组 2 慢松弛尾段（`600–1798 s`，量程 ~2.0–3.5 mV）压降与实测 $J$ 在控制 RPT 阶段后仍强相关（偏相关 `r=0.916–0.921`）；冻结 Wave 2A/2B 配对为 `c29@RPT200` + `c14@RPT300`。 [1C 与松弛窗诊断](stage_a_diagnostics/one_c_and_relaxation_audit/summary.md)

**Wave 2A v4 数值收敛通过（Lead A 签认 `numerical_convergence_verified=true`）。**
- 经 v1（`59631`）→ v2（`59646`/`59654`，5/8 通过）→ v3（`59656`/`59659`，7/8 通过）→ v4（`59660`/`59661`，单路 `c29_arm2` 补齐）闭环收口，最终 **`gate_passed=true`、`8/8` 有效、`296/296` 严格 `< 1.0 mAh`、最大差 `0.204324 mAh`**（c29/c14 152→500 细网 `Arm3−Arm1` `0.2043 / 0.1770 mAh`；`Arm2−Arm1` `1.08e-4 / 8.19e-5 mAh`；双芯 `Arm4−Arm1` `0.0 mAh`；最大 Li 残差 `3.345e-14 mol`、孔体积 `0`）。通用引擎修复已跨家族终审合入 `feat/cccv-engine @ 3c8b5ae`（`122 passed`）。[v4 冻结合同](stage_a_wave2/wave2a_v4_frozen_contract.json) · [v4 评估摘要](stage_a_wave2/wave2a_v4/summary.md)

**Wave 2B（`11/12` 预算）与纯开发集 7D 升级诊断完成。**
- Wave 2B（`59666` + `59684`）：在 `c29@RPT200` + `c14@RPT300` 证实标准 11D 热加载偏移仅 `-4.3 / -8.4 mAh`，后验分散度主导 1C CC/CV 劈裂，但均无法复现 1C 实测边界回升 $J$ 与早段弯曲（`curv10_mid 0.085–0.756` vs 实测 `4.57–5.69 mAh`）。[Wave 2B 摘要](stage_a_wave2/wave2b/summary.md)
- 纯开发 57 芯 7D 预测上限审计（零 `validation`/`test` 读取）：`F_phys_compact` 将 Stage-1 整芯 LOO MAE 由 `11.74` 压至 `7.36 mAh`（`102/170 < 5 mAh`），Stage-2 `quad_u + u*(is_D, is_H, log L_SEI)` 将 4 锚点代理 LOO MAE 由 `2.67` 压至 `1.23 mAh`。[dev 7D 审计](stage_a_diagnostics/dev_7d_predictability_audit/summary.md)
- Stage-2 高衰减 7D 先验轴百圈探针（`59667_[0-5]`，`c29@RPT300` 6/6 完成、M2 101/101 严格递减）：证实注册先验内 `k_pl/beta_p/k_cr` 在 `D_sei=-17.0` 之上仅增 `≤0.13 mAh`，确认 1D `D_sei` 为现行注册先验最大有效衰减轴。[高衰减轴探针](stage_a_diagnostics/stage2_high_fade_axis_probe/summary.md)

**Phase 4 36 区间 M1–M2–M3 闭环验证与 `7D-C` vs `7D-B` 盲测对照（Lead A 终审 `PASS_WITH_CAVEATS`）。**
- 纯开发 57 芯 `7D-C`（`F_curated23 + ExtraTrees + quad_u`，Opus 5.5 盲审 `APPROVE_WITH_CAVEATS`，零 `validation`/`test` 读取）将 Stage-1 LOO MAE 由 `11.741` 压至 `6.757 mAh`（`-42.4%`），Stage-2 四锚点代理 MAE 由 `2.67` 压至 `1.081 mAh`（`-59.5%`）。[7D-C 拟合报告](stage_a_7dc_closed_loop/seven_d_fit_report_7dc.json) · [7D-C 归档模型](stage_a_7dc_closed_loop/model_7dc/joule_mj1_cccv_interval_model.json)
- 实跑验证（`59733` 36 路 `0:0`、`59735` 回归 `149 passed`、`59779` 评估）：**M1 36/36（最大 `|e0|=3.5301 mAh`）、M2 36/36（100/100 步严格递减）、连续守恒 36/36（最大 Li 残差 `1.112e-13 mol`、孔体积 `0`）、`test` `0/48` 封存**。18 条跨芯验证（`val6 + val_new12`）7D-C 全面优于 7D-B（联合 `8/18 vs 7/18`、`<10 mAh` `13/18 vs 11/18`、MAE `12.59 vs 14.41 mAh`；两臂均非饱和 14 条为 `7.41 vs 9.34 mAh`；共享 `c73` 两条 `D_sei=-17.0` 饱和段精准同为 `+81.50/+39.11 mAh`）。官方 `verify=failed`（`p1_6+val6` 7D-C 7/12 vs Phase 3 7D-B 9/12），后续经 Dispatcher 1B 批准已提升 `7D-C` 至 `model/7D/`（`a12dd09`），Issue #31 保持 `OPEN`。[封存清单](stage_a_7dc_closed_loop/phase4_sealed_manifest.json) · [官方 verify](stage_a_7dc_closed_loop/verify_7dc_summary.json) · [头对头汇总](stage_a_7dc_closed_loop/phase4_head_to_head_summary.json) · [Phase 4 摘要](stage_a_7dc_closed_loop/summary.md)

**Wave 3 方案 2A 纯开发 `7D-D` 扩展先验突破（Opus 5.5 代码盲审 `APPROVE` + `59897` 整改复核 `PASS`，衔接 Lead A 原始复算）。**
- 物理探针 `59780`（16/16 `0:0`）证实 1D 扩展 `log10(D_sei) ∈ [-17.75, -16.25]` 是唯一无干涸、M2 100% 严格单调解锁 `-100 ~ -250 mAh` 膝盖衰减的路径；Track 3B（Opus 5.5）确认 Stage-1 保持 `F_curated23 | resid | ExtraTrees`。[高衰减探针](stage_a_wave3/high_fade_physics_probe/summary.md) · [Stage-1 研究](stage_a_wave3/dev_stage1_wave3_study/summary.md)
- 180 路 6 锚点池（`59799` 60/60 上锚点 + 120 路硬链接）拟合 `7D-D`（`59869` / `59870` `151 passed`，`--allow-extended-7d-prior` 默认 fail-closed，零改动 `configs/`）：6 锚点代理 LOO MAE `1.793 mAh`（先验内 4 锚点 `1.254 mAh`），30 上下文双 LOO MAE `8.934 / 等芯 8.237 mAh`（上饱和 `7/30 → 0/30`）。[7D-D 拟合报告](stage_a_wave3/model_7dd_fit/seven_d_fit_report_7dd.json) · [冻结 7D-D 模型](stage_a_wave3/model_7dd_fit/model_7dd/joule_mj1_cccv_interval_model.json)
- 13 区间单核纯开发全闭环（`59871`/`59897`，严格 `val=0 / test=0 / roster_json_read=false`）：**M1/M2/守恒 13/13**（1,300 圈 max Li 残差 `1.604e-13 mol`、孔体积 `0.0 m³`）、饱和 `0/13`；`p1_6` 实跑 `4/6`（MAE `4.69 vs 5.18 mAh`），7 路既往饱和膝盖段 MAE `17.98→11.06 mAh`（`-38.5%`）、最大误差 `60.56→20.44 mAh`（`-66.2%`）。冻结 `7D-D` 已完成 Scheme 3A 18 区间前瞻盲评。[封存清单](stage_a_wave3/dev_7dd_closed_loop/phase5_7dd_dev_manifest.json) · [Wave 3 闭环摘要](stage_a_wave3/dev_7dd_closed_loop/summary.md)

**Wave 4 方案 4C 纯开发 `7D-E (K=20)` 在线同化与 `RPT100` Stage-1（Opus 5.5 代码盲审 `APPROVE` + Lead A 终审 `PASS_WITH_CAVEATS`）。**
- 可行性探针：Track 4A（`59946`，57 芯 LOO）证实 `K=20`（`Ridge+ExtraTrees` 残差叠加）将 `RPT200–400` Stage-1 MAE 由 `6.757` 压至 `4.594 mAh`（`<5 mAh` `119/170`），`RPT100` 零伪造 `RPT0` 达 `3.099/3.1025 mAh`（`49/56`）；Track 4B（`59947`/`59955`）证实 `cycle 20→21` 原生 `D_sei` 更新守恒全通并确定 `alpha_20=0.7725` 与 `≤0.12 dex/cycle` 向下缓降。[Track 4A 研究](stage_a_wave4/online_assimilation_and_rpt100_study/summary.md) · [Track 4B 物理探针](stage_a_wave4/mid_interval_assimilation_probe/summary.md)
- 纯开发拟合与 15 区间闭环（`60006`/`60023`/`60024`/`60025`，`7bb6afd`，严格 `val=0 / test=0 / roster_json_read=false`）：30 上下文严格双 LOO MAE `8.934→4.975 mAh`（`-44.3%`）；15 区间单核实跑达成 **完成/M1/M2/守恒/反混并 15/15**（1,500 圈 max Li `8.088e-14 mol`、孔体积 `0`；`Q[21]-Q[20] ∈ [-1.6125, -0.1441] mAh`）、严格 M3 与联合达标 **`8/15`**（`<10 mAh` **`13/15`**，MAE **`5.4315 mAh`**）、同区间 13 路对照 `7D-D (K=0)` MAE `8.1209→5.9603 mAh`、`dev12_stress2` 双过（`c13@400` 5 步缓降 `+1.16 mAh`、`c9@200` 拐点 `+2.83 mAh`）。[7D-E 拟合报告](stage_a_wave4/model_7de_fit/seven_d_fit_report_7de.json) · [封存清单](stage_a_wave4/dev_7de_closed_loop/phase6_7de_dev15_manifest.json) · [Wave 4 闭环摘要](stage_a_wave4/dev_7de_closed_loop/summary.md)

**Wave 5（5A 跨芯盲评 + 5B 纯开发 `RPT100` 标定/闭环/v6 接线）与 Wave 6（Phase II 零新 DFN 四轨离线审计）。**
- Scheme 5A（`60046`/`60047`，Lead A `PASS_WITH_CAVEATS`）：冻结全开发 `7D-E (K=20)` 在 `val6 + val_new12` 达成完成/M1/M2/守恒/反混并 `18/18`、联合 `11/18`、`<10 mAh` `16/18`、MAE `6.52 mAh`（`val6` `5/6`、MAE `2.04 mAh`），`test 0/48` 严格封存。[5A 封存清单](stage_a_wave5/val18_7de_blind/val18_7de_sealed_manifest.json) · [5A 四臂汇总](stage_a_wave5/val18_7de_blind/summary.md)
- Scheme 5B（`60121`/`60122` + `60150`/`60151` Lead A `PASS_WITH_CAVEATS`；`4d13284` / `60200` `62 passed` / `60201` Opus 5.5 `APPROVE`）：P1 6 芯 × 4 注册先验锚点 `[-18.25, -17.00]` 达成 `cubic_u` LOO `0.1826 mAh`、`alpha_20_net=0.6859`；6 芯双留一闭环 `open_loop_k0` **`6/6`（MAE `1.79 mAh`）**、`online_causal_cycle_20` **`5/6`（MAE `2.42 mAh`）**；`7D-E` schema v6（`conditioned_rpt100_tail` 显式入口、默认 `K=0`、v5 fail-closed）与全开发 v6 模型（SHA-256 `095aa7b0...`）均已合入归档。[5B 锚点池](stage_a_wave5/rpt100_stage2_anchor_pool/summary.md) · [5B 闭环汇总](stage_a_wave5/rpt100_dev6_closed_loop/summary.md) · [v6 拟合报告](stage_a_wave5/model_7de_v6_fit/seven_d_fit_report_7de_v6.json)
- Wave 6 四轨离线审计（全部严格纯开发、零新增 DFN 求解）：**Track A（Luna）`HOLD`**（尾段条件化 11 芯 LOO 1C RMSE `49.34→23.30 mAh`，但 `7/11` `p=0.5488`、`J` 退化、`tau` 11/11 顶上界）；**Track B（Opus 5.5）`STOP`**（有界 `g_phi` 双 LOO `36.80 vs 3.80 mAh`，`p=3.7e-9`）；**Track C（Hydrogen）`STOP / HOLD`**（PyBaMM 26.4.3 双相与 `"SEI on cracks"` 崩溃冲突 + 缺观测不可辨识）；**Track D（Opus 5.5）`STOP`**（5 维 `z_hetero` 170 区间 LOO `4.611 vs 4.519 mAh`，`p=0.55`），并给出 56 芯无中间真值连续多区间 rollout 基线（`7de_k20` `RPT100→500` MAE **`8.812 mAh`**、`RPT200→500` **`7.822 mAh`**）。[Track A](stage_a_wave6/track_a_reversible_obs/summary.md) · [Track D+B](stage_a_wave6/track_bd_diagnostic_and_rollout/summary.md) · [Track C](stage_a_wave6/track_c_composite_anode_audit/summary.md)

## 运行与归档

- 新 CCCV 与 Issue #33 数字孪生结果写入本目录（Issue #33 归档位于 `results/CCCV/issue33_digital_twin/`）。默认起点检查点路径为 `CCCV/cell_<id>/rpt_<cycle>/endpoint_full_charge/endpoint_checkpoint.json`。存于旧目录的 CCCV 原生检查点用 `--checkpoint-path` 显式指定。
- 区间入口 `--seven-d-mode cccv_model` 默认使用条件 11D、容量代理与 **CCCV 7D-C**（注册先验）；实验性 `7D-E` v6/v7、11D 权重及 Wave 9 归档路径、SHA-256 与复现命令见 [模型与归档索引](../../model/README.md)。
- 全量总账仍为 405 个端点、324 个区间，保留缺测、排除和失败。独立 `test` 48 区间已按 Dispatcher 授权于 Wave 9 完成一次性预登记终验（`34/48` M3 `<5 mAh`、`41/48 <10 mAh`、`cell_74` 4 条保留于固定分母）并冻结为已消耗测试集（不再用于新模型选模）；`release_ready=false, parameter_truth_available=false, verdict_emitted=false, exact_waveform_match=false`。留出终点仅用于评分。

## Issue #39 双支路连续历史配对与 Weibull 局部失联研究

- 分支/工作树：`feat/heterogeneous-model`。核心结果（机制层，非 clean 正式标定/预测）：
  - Cell54 合成参考（DDHHH，synthetic_reference_mechanism）与 Cell81 合成参考（DHHHH，synthetic_reference_mechanism）RPT100 检查点 cycles101–339 + RPT200/300 连续 5 臂×239 圈；Cell55 历史 RPT100（DHMMM，historical_mechanism lineage-limited）同窗口。
  - 平均系数效应 `L(U3)-L(U0)` = +0.012924 / +0.012947 / +0.076181 mAh；空间增量 `L(T3)-L(U3)` = −2.55e-6 / +3.01e-6 / +1.445e-4 mAh；T1−U0 同参一致性 ≤1.54e-5 mAh；无加速膝点，弱负反馈。
  - 静置零电流数值修复：仅 #39 连续 twin RPT 设 `branch_current_atol_a=1e-10 A`（物理静置电流 0 A）；Cell81 rest600 一致性全通过（job 62456）。
  - Weibull 机械 LAM 驱动离线审计：全臂非负/窗口内无 gap，T3/U3 总驱动比 1.0000080/1.0000102/1.0000658；cycles1–100 缺口条件化；无正式 Dc 标定/预测。
- 工件与图索引：`results/CCCV/issue39_heterogeneity/continuous_pairing_analysis_t3u3_101_339/issue39_continuous_pairing_report.md`、`continuous_pairing_combined_summary.json`、`continuous_pairing_timeseries.csv`、各臂 PNG；Weibull JSON `results/CCCV/issue39_heterogeneity/weibull_mechanism_cell*_101_339.json`；一致性报告 `reference_baseline_cell81_consistency_101_103_rest_atol/consistency_report.json`。图已同步 GitHub #39 评论（gist commit `3d9bcc73c4b4b64cc89b895c2a3b6e6f743455ee`）。

## Issue #39 续接与 Weibull 固定 k 驱动更新（2026-12-16）

- Cell55 历史机制层 cycles101–458 连续续接（jobs 62517–62521，预检62497）：平均系数效应 +0.108223 mAh；空间增量 L(T3)-L(U3)=+3.017e-4 mAh（0.279%）；RPT400 0.1C 空间−1.94e-4/平均−0.0991 mAh；post-knee 428–458 斜率−0.205 vs pre-knee−0.371 mAh/cyc（无膝点/加速）；弱负反馈，不扩展 λ=10/30/100。报告与图：`results/CCCV/issue39_heterogeneity/cell55_rpt100_101_458_merged_analysis/issue39_cell55_101_458_continuation_report.md`。
- Weibull 驱动修正：旧 raw branch_lam 求和非固定共同 k 暴露；已改为 Delta_E=sum(Delta_lam_b/k_b)（mol·s），保留 raw 字段；`weibull_fixed_k_driver_audit.md`、`weibull_mechanism_fixed_k_cell*_101_339.json`、`continuous_pairing_analysis_t3u3_101_339/weibull_offline_dc_sensitivity.{json,csv,png}`。
- Clean Dev51 11D 初态：仅 #38 Round1 clean 11D theta 可用，无 clean 7D/holdout；新建 `clean_dev51_cell_conditioned_11d_prior7d_mechanism` tier 与3份 RPT100 baseline（62501–62503），连续轨迹62504 Cell54完整101–500；62505/62506原失败经诊断/预检后分别由62543（421–500）、62544部分（243–406）→62552 adaptive（407–500）续接完成，三芯最终完整101–500（各400行、守恒/审计通过）。驱动筛查 `clean11d_weibull_driver_screen.{json,csv,png}`（总暴露44977.266/43184.255/46345.551 mol·s）、离线共享网格 `clean11d_weibull_dc_sensitivity.{json,csv,png}`、线性/阶段积分验证 `weibull_fixed_k_linearity_validation.json`、共享阈值可辨识性 `weibull_shared_threshold_identifiability.json`（不兼容）、`clean_cell_conditioned_input_audit.md`；不做正式共享Dc/整芯留出分类/DFN耦合。
- Clean 7D早期条件化研究工具（纯离线、未执行正式标定）：`clean7d_early_conditioning_contract.json`、`clean7d_early_synthetic_recovery.json`、`clean7d_early_approval_request.md`、`clean7d_early_conditioning_report.md`；明确授权缺口（RPT200/early cycles、自由轴/口径、holdout评分、clean manifest、DFN预算）与可执行工具；Issue39相关测试26 passed。
