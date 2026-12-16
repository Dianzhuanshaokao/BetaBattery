# 结果目录说明（先看这里）

本目录只放仿真结果、代表性图片、报告和 README，不放代码；脚本统一放在仓库根目录的 `results_scripts/`（保持与本目录对应的相对路径）。
2026-12-17 按"主线相关"清理过一轮：阶段 A 旧 wave（wave3/4/5/7、7dc）、MSCC 旧池/旧扫描、7D pilot 等已删除，需要时可用 git 历史（标签 `pre-governance-20261216` 及之后的提交）恢复。

## 一、顶层目录分别是什么

| 目录 | 一句话作用 | 论文里对应 |
| --- | --- | --- |
| `11D/` | 11 维等效电化学参数（0.1C 起点 Q–V 的 SBI 辨识）：训练数据集、训练产物、401 条曲线闭环辨识 | 图 1（11D 重放） |
| `7D/` | 7 维退化参数（相邻 RPT 区间 100 圈）的仿真数据、区间后验与模型候选 | 图 2（7D 区间闭环） |
| `MSCC/` | 多阶段恒流（MSCC）1000 圈充电仿真引擎运行结果及配套的端点 SBI 池 | 图 3（MSCC 引擎） |
| `CCCV/` | 按 GitHub issue 编号归档的专题结果：数字孪生（#33）、加速仿真（#36）、非线性衰减（#37）、非均质老化（#39） | — |
| `kaiti_sensitivity/` | 开题报告图 5 的单参数扰动敏感度（11D 与 7D 两组 OAT 前向） | 图 5（参数敏感度） |
| `parameter_shap/` | 开题报告图 5/图 7 的 SHAP 参数贡献分析数据 | 图 5、图 7 |

其他可能见到的目录：`CCCV/issue33_digital_twin/`（数字孪生各轮证据与报告）、`CCCV/issue36_perf/`（加速仿真基准报告）、`CCCV/issue37_nonlinear_degradation/`（#37 双支路小试，已关闭）、`CCCV/issue39_heterogeneity/` 与 `issue39_first_round/`、`issue39_development/`（#39 非均质老化机制）。

## 二、各目录内部怎么读

### `11D/`（11 维参数辨识）

| 子目录 | 作用 |
| --- | --- |
| `simulations/registered_recipe/simulation/` | 50,000 条登记先验候选的 DFN 正向仿真（`dataset/` 是冻结后的训练集；`shards/` 是逐片原始输出，体积最大） |
| `training/` | 200 epoch 训练产物（`estimator.pt`、`estimator_spec.json`、`training_report.json`） |
| `closed_loop/` | 401 条 0.1C 曲线闭环辨识（`metrics.csv`、`simulated_qv.npz`、`posterior_summary.npz`）——图 1 数据来源 |
| `real_identification/` | 单条实测曲线（cell 1 / RPT100）的 11D 反演叠加图 `overlay.png` |
| `inputs/`、`splits/`、`source_semantics/`、`posterior_evaluation/`、`closed_loop_reproduction/` | 输入审计、57/12/12 电芯切分、RPT 语义审计、后验评估、闭环复现记录 |

### `7D/`（7 维退化参数，相邻 RPT 区间）

| 子目录 | 作用 |
| --- | --- |
| `interval_campaign/formal_seed7_8_per_interval_corrected/` | 81 芯 × 4 区间（每区间 8 个候选）的 7D 区间仿真数据集；`interval_index.json` 是总索引，`dataset.npz` 是冻结训练集，`candidates/` 是逐候选原始前向记录（约 43G，主要是原始轨迹，训练只用 dataset.npz） |
| `interval_posterior/formal_seed7_corrected/` | 上述数据集上的 7D 区间后验闭环结果：`summary.details.json`（图 2 数据来源）、`selection/`（选出的代表候选 spec，端点 SBI 配置会读取）、`candidates/`（原始前向记录，约 5.4G） |
| `degradation_priors/` | 7D 退化参数先验与来源审计（Li2025 参数桥接、单电芯机理检查等） |
| `parameter_identifiability/` | 7D 参数可辨识性诊断图与数据（`joule_mj1_7d_identifiability.*`、`inverse_recovery_*.csv`） |
| `source_audit/` | 放电数据来源审计 |

### `MSCC/`（1000 圈 MSCC 引擎与端点 SBI）

| 子目录 | 作用 |
| --- | --- |
| `47013/` | cell 1 / RPT200 连续 1000 圈 MSCC 运行结果（`inputs.json`、`preparation.json`、逐圈行为 JSON、`summary.json`）——图 3 数据来源 |
| `joule_mj1_cccv_stage_a_uniform_native/` | 阶段 A 共用 11D/7D 组合运行：`p1_02/` 与 `p1_02_stage2/`（P1 六芯 M1/M2/M3 汇总）、`stage_a_m1/conditional_11d_r1r2/`（现行唯一 11D 模型的 M1 证据与训练池）、`stage_a_cccv_18cells/`（18 芯 100 圈 CCCV 运行，供 #37/#39 与端点 SBI 使用） |
| `endpoint_shared_prior_1000_spatial_product/` | 端点 SBI 的 12 芯 × 1000 候选先验池（每芯一个独立数据集） |
| `endpoint_shared_native/` | 端点 SBI 使用的 12 芯 RPT200 满充原生状态 bundle |

### `CCCV/`（专题结果）

| 子目录 | 作用 |
| --- | --- |
| `issue33_digital_twin/` | #33 数字孪生：`track_b_*` 反事实分叉与 200 圈前推、`track_c_degradation` 动作条件化退化预测、`track_d_early_rul` 早期寿命、`round2/`–`round5/` 各轮整改与实测精度对照、`offline_audit/` 离线审计 |
| `issue36_perf/` | #36 加速仿真基准：`round1_baseline/`、`round2_ablation/`、`round3_scaling/`、`round3_scaling_job62370_smt_diagnostic/`、`ledger/`（运行脚本） |
| `issue37_nonlinear_degradation/` | #37 非线性衰减双支路小试（已关闭，作为 #39 历史证据） |
| `issue39_heterogeneity/`、`issue39_first_round/`、`issue39_development/` | #39 非均质老化机制的机制报告、代表图、配对分析、原始失败记录 |

## 三、结果与论文图的对应

开题报告图 1–图 5 的取数位置见 `图/数据/README.md`：11D → `results/11D/closed_loop/`；7D → `results/7D/interval_posterior/formal_seed7_corrected/summary.details.json`；MSCC → `results/MSCC/47013/`；敏感度 → `results/kaiti_sensitivity/`；SHAP → `results/parameter_shap/`。

## 四、约定

- 新结果按用途命名并写入对应顶层目录，不再新增 `wave/stage` 顶层目录。
- 本目录不放 `.py/.sh/.sbatch` 等代码文件，脚本放 `results_scripts/`。
- 正式结论索引在 [CCCV 结果索引](CCCV/README.md)、[MSCC 结果索引](MSCC/README.md)、[7D 说明](7D/README.md)、[11D 说明](11D/README.md)。
