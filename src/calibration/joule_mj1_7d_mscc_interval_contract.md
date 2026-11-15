# Joule MJ1 实测 MSCC 工况 + 终点 RPT 观测 7D 区间特征合同（设计草案）

> **状态声明**：`status = precheck_complete_track_b_frozen_track_a_verified`。`TwinEstimator.update` 粒子似然、`negative_electrode_potential_v` / `21D` 合同迁移、30–50 样本可辨识性预检脚手架（[joule_mj1_mscc_7d_precheck.py](joule_mj1_mscc_7d_precheck.py)）及实测 P2D 预检对比（5 圈 `47606` 与单核并行 100 圈 `47609/47610`，均 `39/40` 完成）均已产出并触发 §5.2 Track B 冻结门控，同时 Track A SEI 2D 实景 P2D 锚点 32 粒子 100 圈同化闭环（`47650_[0-31] + 47651`）已验证；**MSCC 专属全局 7D 区间数据集与共享模型权重（`model/7D/joule_mj1_7d_mscc_interval_model/`）依据 §5.2 保持冻结未产出**，**不替代或覆盖** [M/D/H 共享 7D 区间模型](../../model/7D/joule_mj1_7d_interval_model_corrected/artifact.json)。

---

## 1. 定位与边界

### 1.1 适用范围与根约束继承

本合同规范“接入真实物理电芯 MSCC 工况过程数据与终点 RPT 观测，进行 7D 退化参数区间识别”的数据摄取、可观测 Schema、防泄露边界、双轨推理/训练衔接与小样本预检门控。所有条款严格继承 [根规范](../../AGENTS.md)、[校准规范](AGENTS.md)、[数据规范](../../data/AGENTS.md) 与 [Joule LG_MJ1 数据规范](../../data/LG_MJ1/AGENTS.md)：

- **物理与协议基准**：仅限 Joule LG_MJ1 25 °C（`298.15 K`）、额定容量 `3.5 Ah`（`SOC_CAPACITY_AH = 3.5`）。所有外部 SOC、Q–V 归一化与 C-rate 换算均以 `3.5 Ah` 为固定分母，禁止按退化后容量自归一化或将 RPT100 等效初态标为新鲜 BOL。
- **电流符号约定**：对外统一为**充电正、放电负**（`current_sign = "charge_positive_discharge_negative"`）；与 PyBaMM 内部“放电正”符号边界交接时须显式转换（如 [joule_mj1_mscc.py](../degradation/joule_mj1_mscc.py) 中 `protocol_current_a()` 执行 `-pybamm_current_a`）。
- **缺测与异常保留**：5 维观测顺序固定为 `[SOH, R, LLI, LAM_NE, LAM_PE]` 并配逐通道布尔掩码。Joule 来源缺失的通道（`unavailable_channels = ("LLI", "LAM_NE", "LAM_PE")`）**严禁补零、插值、前向保持或跨来源借用 VITO 标签**；异常或排除区间保留在预期分母与清单中，不因残差或曲线观感筛选剔除。
- **禁止伪造信号与跨源混用**：缺少实测电流/时间/Step 时不重建“实测时钟”，不构造额外静置时间（MSCC `extra_rest_s = 0.0`）、未知 OCV 首行或合成实验噪声；不将 Joule 数据与 VITO（如 1C/30s 脉冲）混源或跨源复用电芯编号。
- **科学边界标志**：实测电芯无 11D/7D 参数真值，任何本合同派生工件均须显式保留 `parameter_truth_available = false`、`source_matched = false`、`verdict_emitted = false`、`real_data_training = false` 与 `scientific_acceptance = false`。

### 1.2 当前代码/文档差异对账（实现前须对齐）

审计 `codex/mscc-engine` 现行代码后，本合同以源码实际符号为准，明确登记以下既有文档与实现的差异，供后续落地同步收敛：

| 项目 | 现行源码实际状态 | 旧文档不一致之处 | 本合同处理 |
| --- | --- | --- | --- |
| 引擎结果类 | [joule_mj1_mscc.py](../degradation/joule_mj1_mscc.py) 仅定义 `JouleMj1MSCCEngine`、`EngineResult`、`AccessibleDomainBoundary`，不存在 `CycleResult`（`PhysicalCycleResult` 仅见于 `eol_backend.py`） | 部分旧设计提及 `CycleResult` | 统一引用 `EngineResult` 与 `trajectory[*]["step_result"]` |
| 终点热加载入口 | `from_rpt_endpoint` 为 `JouleMj1MSCCEngine` 的 `@classmethod`；[JouleMj1MSCCEnv](../rl/joule_mj1_mscc_env.py) 在 `reset()` 中检测 `_preparation_mode == "endpoint_0p5c"` 或 `prepare_from_rpt_endpoint()` | [Workthrough.md](../../Workthrough.md) 曾写作 `JouleMj1MSCCEnv.from_rpt_endpoint` | 合同绑定 `JouleMj1MSCCEngine.from_rpt_endpoint` 与环境适配逻辑 |
| MSCC 充电 CV 截止 | `MSCC_PROTOCOL` 为 10→20→40→60→80% SOC 四段 CC，达到 80% SOC 或提前达 `4.2 V` 即转 `4.2 V` CV 至 `0.175 A`（`current_below_0p05c`），**无 90% SOC 截止** | [transition_model/AGENTS.md](../transition_model/AGENTS.md) 与 [lifecycle/AGENTS.md](../lifecycle/AGENTS.md) 仍留有旧 `90% SOC` 截止描述 | 以 [根规范 §5.1](../../AGENTS.md#51-基础引擎) 与 `MSCC_PROTOCOL` 为准 |
| 7D 区间权重盘上状态 | [model/7D/joule_mj1_7d_interval_model_corrected/](../../model/7D/joule_mj1_7d_interval_model_corrected/artifact.json) 已存在于盘上（仅覆盖 M/D/H 名义协议） | [calibration/AGENTS.md](AGENTS.md) 第 25 行仍保留“没有区间训练权重”历史表述 | 明确 M/D/H 权重已存在但仅限 M/D/H，不得直接用于 MSCC |
| Twin 更新与 21D/特权字段 | [TwinEstimator.update](../twin/posterior.py) 已重建为真实 RPT 粒子似然加权+系统重采样+单调锚点钳位；[contracts.py](../lifecycle/contracts.py)、[env.py](../rl/env.py)、[deep_ensemble.py](../transition_model/deep_ensemble.py) 与 `rul_prediction/features.py` 已迁移至 `negative_electrode_potential_v` 与 `21D` 合同并拒绝未迁移 `eta_plating`/`22D` | 原草案登记时代码尚为 Kalman + EMA 占位及旧 `eta_plating`/22D 布局 | 前置接口已对齐并通过 [test_twin_posterior.py](../../tests/test_twin_posterior.py) 与 [test_lifecycle_contracts.py](../../tests/test_lifecycle_contracts.py)；实测全寿命数据与权重仍待后续产出 |

---

## 2. 与现有 433D M/D/H 区间链对比

### 2.1 既有 433D 特征轴与已训练模型现状

[joule_mj1_7d_interval_dataset.py](joule_mj1_7d_interval_dataset.py) 定义的 `FEATURE_NAMES`（`FEATURE_DIMENSION = 433`）及 [artifact.json](../../model/7D/joule_mj1_7d_interval_model_corrected/artifact.json) 的结构如下：

| 切片索引 | 维度 | 字段定义（`FEATURE_NAMES`） | 训练输入来源（`collect_interval_candidates`） | 实测查询来源（`build_interval_query_features`） |
| --- | --- | --- | --- | --- |
| `[0:200]` | 200 | `start_qv_{000..099}_{q_ah_over_3p5,v_minus_2p5_over_1p7}` | 实测起点 0.1C CC-CV Q–V（float32 `(100,2)` 行主序展平） | 实测起点 0.1C CC-CV Q–V |
| `[200:400]` | 200 | `simulated_end_qv_{000..099}_{q_ah_over_3p5,v_minus_2p5_over_1p7}` | 仿真终点 0.1C CC-CV Q–V | 实测终点 0.1C CC-CV Q–V |
| `[400:402]` | 2 | `start_capacity_ah`, `simulated_end_capacity_ah` | 实测起点容量 + 仿真终点容量（Ah） | 实测起点容量 + 实测终点容量（Ah） |
| `[402:413]` | 11 | `start_11d_{log10_D_s_n,log10_D_s_p,log10_k_n,log10_k_p,D_e,sigma_e,log10_R_f,eps_s_n,eps_s_p,theta_n_init,theta_p_init}` | 起点 RPT 11D posterior mean | 起点 RPT 11D posterior mean |
| `[413:424]` | 11 | `simulated_end_11d_{...}`（同上 11 维坐标） | 由仿真终点 Q–V 经 `summarize_simulated_endpoint_11d` 计算的 11D posterior mean | 由实测终点 Q–V 经 11D SBI 计算的 `posterior_summary_mean_at_observed_end_rpt` |
| `[424:433]` | 9 | `protocol_` + `PROTOCOL_PARAMETER_NAMES`：`charge_stage_1_{c_rate,cutoff_voltage_v,cv_cutoff_c_rate}`, `charge_stage_2_{...}`, `discharge_stage_1_{...}` | M/D/H 名义两段充 + 一段放数值参数 | 同左（仅限 M/D/H） |

既有共享权重 [model/7D/joule_mj1_7d_interval_model_corrected/](../../model/7D/joule_mj1_7d_interval_model_corrected/artifact.json) 采用 `SNPE_C_round0_conditional_nll` + NSF，在 `2540` 行合成样本（按整芯切分：`development` 1805 行 / 57 芯、`validation` 359 行 / 12 芯、`test` 376 行 / 12 芯）上训练，于 `best_epoch = 8`（共跑 `28` epoch）取得 `best_validation_nll = 5.0792`、`test_nll = 5.0738`。

### 2.2 固定 `x_scaler.npz` 常量与 M/D/H 权重不能直接推理 MSCC 的原因

[IntervalFeatureScaler.fit](joule_mj1_7d_interval_model.py#L81-L91) 对训练集零方差列强制置 `scale = 1.0`。核查 [x_scaler.npz](../../model/7D/joule_mj1_7d_interval_model_corrected/x_scaler.npz) 可知，433 维中有 **9 个维度**满足 `scale == 1.0`：

1. 起点/终点 Q–V 首点容量 `[0]` `start_qv_000_q_ah_over_3p5` 与 `[200]` `simulated_end_qv_000_q_ah_over_3p5`（恒为 `mean = 0.0`）；
2. `PROTOCOL_PARAMETER_NAMES` 后 **7 个协议维度 `[426:433]`**：在所有 M `(0.5 C, 3.8 V)`、D `(2.0 C, 3.9 V)`、H `(2.0 C, 4.0 V)` 区间中，仅有 `[424]` `charge_stage_1_c_rate` 与 `[425]` `charge_stage_1_cutoff_voltage_v` 变化，其余 7 维恒定为 `charge_stage_1_cv_cutoff_c_rate = 0.1`、`charge_stage_2_c_rate = 0.5`、`charge_stage_2_cutoff_voltage_v = 4.2`、`charge_stage_2_cv_cutoff_c_rate = 0.05`、`discharge_stage_1_c_rate = 1.0`、`discharge_stage_1_cutoff_voltage_v = 2.5`、`discharge_stage_1_cv_cutoff_c_rate = 0.1`（`x_scaler.npz` 以 `float32` 均值存储，`scale = 1.0`）。

因此，M/D/H 权重**不可直接推理 MSCC 区间**，根本原因有三点：

- **结构性协议失配与标准化裁剪畸变**：MSCC 为“10→20→40→60→80% SOC 四段变倍率 `[C1,C2,C3,C4]` + 4.2 V 提前截断转 CV 至 `0.175 A` + 1C 恒流回 10% SOC（无 2.5 V CV 尾段）”的可变动作序列，无法无损嵌入 9 维固定 M/D/H 两段充放槽位；任何强行映射都会使 7 个 `scale = 1.0` 的常量协议列产生未校准偏移，并被 `IntervalPosterior._condition` 强制裁剪至 `[-8.0, 8.0]`（`max_standardized = 8.0`）。
- **协变量偏移（Covariate Shift）**：同一组 7D 参数在逐圈可变的 4D MSCC 高倍率/局部高 SOC 脉冲充电与 10–80% 浅循环窗口下，其 SEI/析锂/裂纹/干涸耦合轨迹与 100 圈固定 M/D/H 0–100% 全充放截然不同，仅靠两端 0.1C RPT Q–V 的条件流密度 `q(theta_7d | x_MDH)` 会产生严重偏置。
- **过程遥测与终点特征维度缺口**：433D 输入完全不含 MSCC 逐圈动作序列 `[C1..C4]`、4.2 V 提前转 CV 频次/触发阶段、CC/CV 时长分配与每圈端电压斜率，也未接入 RPT 脉冲内阻 `R` 元数据。

---

## 3. 实测 MSCC + 终点 RPT 数据摄取与可观测 Schema

本节定义 MSCC 区间样本的逻辑观测包 `MsccIntervalObservation`（支持实测物理电芯记录与合成 MSCC P2D 区间在同一可观测接口上对齐，严禁混入内部真值）。

### 3.1 (a) 区间 Provenance 与起点上下文（分离实测起点与上游推理/隐态假设）

必须将“物理电芯在起点 RPT 实测到的量”与“上游 11D 后验/迁移假设”拆分为两个独立子结构：

| 子结构 | 字段名 | 类型 / 形状 | 单位 / 语义 | 约束与边界 |
| --- | --- | --- | --- | --- |
| **区间 Provenance** | `cell_id` | `int` | 来源内电芯编号 | 正整数；来源隔离，不得跨 Joule/VITO 关联 |
| | `dataset_source` | `str` | 数据源标识 | 区分 `joule_mj1_real_mscc` 与 `joule_mj1_synthetic_mscc`；`source_matched = false` |
| | `split` | `str` | 整芯划分标签 | `development \| validation \| test \| unassigned_external`；遵循整芯分组 |
| | `start_rpt_cycle`, `end_rpt_cycle` | `int \| null` | 起止名义 RPT 圈号 | 若为非 100 圈标准实测区间允许为 `null`，改由 `interval_cycle_count` 标识 |
| | `interval_cycle_count` | `int` | 区间实际执行圈数 `N` | `N > 0`；不含 RPT 自身充放圈与准备步骤 |
| | `temperature_k`, `nominal_capacity_ah` | `float`, `float` | `298.15` (`K`), `3.5` (`Ah`) | 固定参考边界；不得替换为实测退化容量 |
| | `current_sign_convention` | `str` | 电流极性 | 固定 `"charge_positive_discharge_negative"` |
| | `chronology_verified` | `bool` | 时序核验标记 | 仅当连续实测时间戳完整可信时为 `true`，否则 `false` |
| | `parameter_truth_available`, `verdict_emitted` | `bool`, `bool` | 评价门标志 | 恒为 `false`, `false` |
| **实测起点 RPT (`start_rpt_obs`)** | `start_qv`, `start_qv_mask` | `float32(100,2)`, `bool` | `[Q_Ah/3.5, (V_V-2.5)/1.7]` | 按 [sbi_0p1c_observation.py](sbi_0p1c_observation.py) `encode_qv` 编码；不可编码时置 `mask=false` 并记原因 |
| | `start_capacity_ah`, `start_nominal_soh` | `float \| null` | `Ah`, `1` (`Q/3.5`) | 0.1C 完整 CC-CV 放电净容量及额定 SOH |
| | `start_5d_obs`, `start_5d_mask` | `float64[5]`, `bool[5]` | `[SOH, R, LLI, LAM_NE, LAM_PE]` | `mask=false` 时对应值为 `NaN/null`，禁止补零/插值 |
| | `start_pulse_r` | `dict \| null` | 结构化脉冲阻组 | 须保留 `rate_c`, `prep_c_rate`, `actual_soc_pct`, `nominal_soc_pct`, `rest1_s`, `rest2_s`, `pulse_duration_s`, `resistance_ohm`, `mask`, `source`, `pulse_sample_elapsed_time_verified`, `actual_soc_available` |
| **上游 11D/隐态 Provenance (`upstream_model_context`)** | `start_11d_coordinates` | `float64[11] \| null` | 11D 采样坐标（非实测真值） | 顺序同 `ELEVEN_D_COORDINATE_NAMES` |
| | `start_11d_source`, `eleven_d_draw_index` | `str`, `int \| null` | 后验摘要/抽样来源 | 如 `"posterior_summary_mean_at_start_rpt"` 或抽样序号 |
| | `upstream_checkpoint_path` | `str \| null` | 上游满充端点检查点 | `start_rpt_cycle >= 200` 热加载时引用 `endpoint_checkpoint.json`（见 [joule_mj1_adjacent_rpt_mscc.py](../degradation/joule_mj1_adjacent_rpt_mscc.py)）；RPT100 无上游热加载 |
| | `preparation_mode` | `str` | 准备协议模式 | `"full_0p1c_0p5c"`（`prepare()`）或 `"endpoint_0p5c"`（`from_rpt_endpoint()` + `prepare_from_rpt_endpoint()`） |
| | `sei_reference_thickness_m` | `float \| null` | `m` | 续接不刷新 `L_SEI,ref` |
| | `hidden_state_hypotheses_id` | `str` | 迁移假设标识 | 显式标注 `"explicit_transfer_hypotheses_not_measured_state"` |

### 3.2 (b) 逐圈与汇总 MSCC 过程可观测量（映射至 `JouleMj1MSCCEngine` / `JouleMj1MSCCEnv`）

实测物理电芯在每个 MSCC 循环 `k = 1..N` 中仅能采集外部电化学与热电偶遥测，与 [joule_mj1_mscc.py](../degradation/joule_mj1_mscc.py) 的 `EngineResult`、`trajectory[*]["step_result"]` 及 [joule_mj1_mscc_env.py](../rl/joule_mj1_mscc_env.py) 的 5 维环境观测精确对应：

1. **准备段独立记账（不混入 MSCC 循环时长与动作统计）**：
   - `preparation_mode`、`preparation_completed`（`bool`）、`preparation_terminal_reason`（对应 `prepared_at_10pct_soc` 或 `4.2v_reached_before_preparation_10pct_soc`）、`preparation_time_s`（`s`，区分 `0.1C` 低压零点准备与 `0.5C → 10% SOC` 耗时）、`zero_anchor_discharge_capacity_ah`（`Ah`）。
2. **逐圈过程可观测量 `cycle_records[k]`**：
   - **动作与边界**：`cycle_index`（`int` ≥ 1）、`action_executed_c_rates`（`float32[4]` `[C1, C2, C3, C4]`，对应 `MSCC_SOC_TARGETS = (0.2, 0.4, 0.6, 0.8)`，受限于 `MSCC_ACTION_BOUNDS = ((0.5,2.0), (0.5,2.0), (0.5,1.5), (0.5,1.0))`；若存在 SafetyShield 另记 `action_proposed_c_rates`）。
   - **状态与终止原因**：`status`（引擎侧 `RESULT_STATUSES`：`completed | protocol_infeasible | solver_failure | physical_state_rejected | boundary_rejected`；实测侧映射为 `completed | protocol_infeasible | telemetry_incomplete | aborted`）、`terminal_reason`（如 `mscc_charge_and_return_discharge_complete`、`2.5v_reached_before_return_to_10pct_soc`）、`terminated` / `truncated`（`bool`，与 `JouleMj1MSCCEnv` 语义一致：仅 `protocol_infeasible` 置 `terminated=True`，不宣称 EOL）。
   - **分段时序（`s`）**：`mscc_charge_time_s`（`charge_time_s`）、`cc_stage_times_s[4]`（对应 `cc_10_20`, `cc_20_40`, `cc_40_60`, `cc_60_80` 阶段时间；未进入的后续段记 `0.0` 并由触发阶段标明）、`cv_time_s`（`4.2 V` 恒压至 `0.175 A` 时长；未触发 CV 时为 `0.0`）、`return_discharge_time_s`（`1.0 C` 放电回 `10% SOC` 时长）。
   - **4.2 V 提前截断转 CV 事件**：`early_cv_triggered`（`bool`，是否在达到 80% SOC 前触发 `4.2 V`）、`early_cv_stage_index`（`int | null`，`1..4` 表示在第几段 CC 提前触顶转 CV；达 80% SOC 后转 CV 或未达 4.2 V 则为 `null`）。
   - **电量、SOC、端电压、电流与温度（3.5 Ah 基准，充电为正）**：
     - `cc_charge_ah`, `cv_charge_ah`, `total_charge_ah`, `return_discharge_ah`, `net_cycle_charge_ah`（`Ah`）；
     - `soc_end_of_charge`, `soc_end_of_cycle`（`1`，按 `(anchor - Q_dis)/3.5` 定义，对应 `EngineResult.observation["soc_fraction"]`）；
     - `v_stage_end_v[4]`（`V`，未执行段置 `NaN` + 掩码）、`v_peak_v`（`V`）、`v_end_return_v`（`V`，对应 `EngineResult.observation["terminal_voltage_v"]`）、`i_end_cv_a`（`A`，充电为正，对应 `protocol_current_a()` 后值；注意 `step_result["current_a"]` 原始为 PyBaMM 放电正符号，转换时须取负）；
     - `temperature_min_k`, `temperature_max_k`, `temperature_end_k`（`K`，等温引擎恒为 `298.15 K`，物理电芯按实测温度传感器记录）。
   - **遥测缺测掩码 `telemetry_mask`**：包含 `action_valid`, `timing_valid`, `early_cv_valid`, `charge_ah_valid`, `return_discharge_valid`, `voltage_valid`, `temperature_valid` 七项布尔位；缺测字段置 `null/NaN` 而不补零。
3. **区间汇总 MSCC 过程特征 `mscc_summary`（定长条件向量候选，跨任意 `N` 圈可扩展）**：
   - **计数与截断比例**：`cycle_count_expected`、`cycle_count_completed`、`early_cv_trigger_count`、`early_cv_trigger_fraction`（`[0,1]`）、`early_cv_stage_counts[4]`（各段提前触发次数）。
   - **过程标量统计量**（仅在 `telemetry_mask` 为真且 `status == "completed"` 的圈上计算）：`mscc_charge_time_s`、`cv_time_s`、`cv_time_fraction`、`return_discharge_time_s`、`total_charge_ah`、`return_discharge_ah`、`v_peak_v`、`v_end_return_v` 的首圈值、末圈值、均值、标准差及**线性演化斜率**（单位 `/cycle`，有效圈 `< 2` 时斜率置 `null` 并标 `slope_mask = false`）。
   - **动作序列摘要**：`action_mean_c_rates[4]`、`action_std_c_rates[4]`、`action_min_c_rates[4]`、`action_max_c_rates[4]`、`action_total_variation[4]`（`sum(|a_{k+1} - a_k|) / max(N-1, 1)`，刻画变动作策略激励强度）。
   - **完整性掩码**：`interval_telemetry_valid_fraction`、`missing_telemetry_mask`（逐统计块布尔掩码）。

### 3.3 (c) 终点 RPT 观测 (`end_rpt_obs`) 与掩码差分

- **完整 0.1C CC-CV Q–V 与容量**：
  - `end_qv` (`float32(100,2)`, `[Q_Ah/3.5, (V_V-2.5)/1.7]`, `encode_qv`) 与 `end_qv_mask` (`bool`)；
  - `end_capacity_ah` (`float | null`, `Ah`)、`end_nominal_soh` (`end_capacity_ah / 3.5`)、`end_soh_vs_start` (`end_capacity_ah / start_capacity_ah`)、`end_rpt_0p1c_charge_time_s` / `end_rpt_0p1c_discharge_time_s`（对应 `run_0p1c_capacity_qv_diagnostic` 或实测 RPT 日志，缺测留 `null` + mask）。
- **5D 退化观测与逐通道掩码**：
  - 固定顺序 `["SOH", "R", "LLI", "LAM_NE", "LAM_PE"]`，存 `end_5d_obs: float64[5]` 与 `end_5d_mask: bool[5]`。Joule 现行样本中 `LLI`/`LAM_NE`/`LAM_PE` 对应 `mask = false`；未来若测得独立增量/DVA 来源（且不覆盖 `eps_s/theta`），仅通过显式校验且打开对应掩码进入似然，不得补零。
- **脉冲内阻 `end_pulse_r` 元数据**：
  - 必须显式绑定 `(rate_c, prep_c_rate, actual_soc_pct, nominal_soc_pct, rest1_s, rest2_s, pulse_duration_s, resistance_ohm, mask, source)` 与 `pulse_sample_elapsed_time_verified`、`actual_soc_available`（见 [joule_mj1_ageing_observation.py](../degradation/joule_mj1_ageing_observation.py)）。严禁将 Joule `2C/10s` 与 VITO `1C/30s` 或无权重 17 点均值混为同一阻值标量。
- **双端掩码差分（仅当起止掩码同为 `true` 且口径匹配时计算）**：
  - `delta_capacity_ah`、`delta_nominal_soh`、`delta_qv_v`（`end_qv[:,1] - start_qv[:,1]`）、`delta_pulse_r_ohm`（仅同 `(prep_c_rate, SOC)` 配对）、`delta_5d_mask = start_5d_mask & end_5d_mask`。
- **训练隔离标记**：`observed_end_observation.use_for_training_features = false`（实测终点不得直接掺入合成训练集特征或用于筛选候选）。

### 3.4 (d) 显式禁止的 Oracle Leakage 清单

无论在 Track A 似然评估还是 Track B 条件模型推理（`build_interval_query_features` 等价入口）中，**严禁以下 P2D 仿真内部量或事后真值作为实测推理特征或条件输入**：

1. **仿真/真值端 11D 与 7D 标签**：
   - `simulated_end_11d_*`（仅合成训练集的 `summarize_simulated_endpoint_11d` 输出可用仿真终点 Q–V 计算；实测推理只可用实测终点 Q–V 经 11D SBI 推断的 `observed_end_11d`，严禁传入仿真 oracle `end_11d` 或假设的真实 11D）；
   - `theta_log10`（真实物理电芯不存在 7D 真值，不得由拟合优度倒推伪标签回灌）。
2. **P2D 内部空间状态与特权场**：
   - 活性物质体积分数场 `eps_s_n(x)` / `eps_s_p(x)`、固相颗粒浓度 `c_s(x,r)`、内部化学计量比 `theta_n(x)` / `theta_p(x)`、液相浓度/电势场 `c_e(x)` / `phi_e(x)`；
   - [lifecycle/AGENTS.md](../lifecycle/AGENTS.md) 定义的 `PrivilegedObservations[6]`（`negative_electrode_potential_v`, `delta_l_sei`, `cs_surf_ne`, `cs_surf_pe`, `delta_phi_e`, `delta_temp_core_surf`）。
3. **副反应、干涸边界与全锂账本内部量**：
   - `EngineResult.degradation` 内的 `loss_increments_mol`（`planar_sei_lithium_loss_mol`, `crack_sei_lithium_loss_mol`, `plating_lithium_loss_mol`, `negative_lam_lithium_loss_mol`, `positive_lam_lithium_loss_mol`）及 `mechanical_lam_increment_mol`；
   - `trajectory[*]` 内的 `dryout_observables`（`pore_volume_m3`, `liquid_filled_pore_volume_m3`, `dry_pore_volume_m3`, `accessible_domain_fraction`, `lithium_balance_diagnostics_mol`, `minimum_concentration_mol_m3`, `minimum_local_concentration_mol_m3`）、`whole_cell_lithium_balance_residual_mol`、`AccessibleDomainBoundary`、`WettedDomainHandoff` 与 `SolidLithiumInventory`。
4. **事后残差选优与跨划分泄露**：
   - 严禁根据真实电芯终点残差挑选“最优候选”收集回训练集（保持 `residual_filtering = false`）；
   - 严禁将 `validation`/`test` 电芯或实测终点曲线用于拟合 `IntervalFeatureScaler` 或构造训练行。

---

## 4. 双轨 7D 识别与后续衔接路线

为兼顾近期小批量实测验证与远期大规模 RL/代理共生成，7D 识别按双轨演进，两轨共享第 3 节的可观测 Schema 与第 3.4 节防泄露合同，**当前均处于设计态，未授权训练或数值执行**。

### 4.1 Track A：小批量实测阶段（热加载/相邻 RPT 回放 + `src/twin/` 粒子似然更新）

在实测 MSCC 电芯数量有限、尚不具备重训大型条件流模型预算的阶段，不训练新 `.pt` 网络，直接复用已交付的真实 P2D 引擎做粒子/集合重放似然更新：

- **起点与动作回放**：给定起点 RPT（`start_rpt_cycle >= 200` 可复用 [joule_mj1_adjacent_rpt_mscc.py](../degradation/joule_mj1_adjacent_rpt_mscc.py) 的 `validate_checkpoint_for_adjacent_rpt` + `run_endpoint_continuation` 热加载流程与 `JouleMj1MSCCEngine.from_rpt_endpoint`；RPT100 或无上游检查点时从显式 11D 状态调用 `prepare()`），对一组从 [configs/joule_mj1_7d_prior.json](../../configs/joule_mj1_7d_prior.json) 采样的 7D 粒子 $\{\theta_{7\text{D}}^{(i)}\}_{i=1}^M$（可联合 11D 起点不确定性），沿实测执行的动作序列 $\{a_k = [C_1,C_2,C_3,C_4]_k\}_{k=1}^N$ 运行 MSCC 前向与终点 `run_0p1c_capacity_qv_diagnostic()`（及可选 `run_nominal_rpt_pulse`）。
- **粒子似然与权重更新（仅在真实 RPT 检查点触发）**：
  - 依据可观测对比向量计算对数似然：包括终点完整 0.1C `(100,2)` Q–V 曲线、`end_capacity_ah`、`end_5d_obs`（严格乘 `end_5d_mask`；`LLI/LAM` 缺测时不贡献似然项）、匹配 `(rate, SOC, rest, source)` 的 `end_pulse_r`，以及第 3.2 节汇总的外部 MSCC 过程观测量（如 4.2 V 提前截断圈次、CC/CV 充电时长、每圈端电压）；
  - 未达真实 RPT 检查点前，**禁止将任何代理预测或单圈过程拟合当作观测来收窄参数后验或 `belief_std[9]`**（严格执行 [src/twin/AGENTS.md](../twin/AGENTS.md) §4：“代理预测不是观测，不得递归收窄 posterior”）；
  - 真实 RPT 到达后仅由真实测量残差更新粒子权重并重算 `p2d_state[9]`、`belief_state[10]` 与 `belief_std[9]`；`LLI/LAM` 锚点受单调非降约束，不校正到上次确认 RPT 锚点之下。
- **现行代码缺口**：[src/twin/posterior.py](../twin/posterior.py) 中 `TwinEstimator.update` 目前仅为对角 Kalman + `ResidualModel` 占位实现，落实 Track A 时须按本节重建粒子似然更新器与可复现 lineage/seed 序列化。

### 4.2 Track B：摊销阶段（与 Transition / RL 大规模 P2D 轨迹共生成）

当后续 Transition Model 与 RL 阶段的大规模 P2D MSCC 轨迹生成预算获批时，同步收集合成 MSCC 区间样本并训练独立的条件 7D 区间模型：

- **独立权重与隔离命名**：新模型发布至独立路径 `model/7D/joule_mj1_7d_mscc_interval_model/`（遵循 [model/README.md](../../model/README.md) 约定），**绝对不覆盖或混入** M/D/H 专用权重 [model/7D/joule_mj1_7d_interval_model_corrected/](../../model/7D/joule_mj1_7d_interval_model_corrected/artifact.json)；所有权重新训练由独立 Slurm 作业执行并保留完整 `artifact.json`、`x_scaler.npz` 与划分清单。
- **与 `transition_model` 21D 轨迹共生成及切分对齐**：
  - 遵循 [src/transition_model/AGENTS.md](../transition_model/AGENTS.md) 与 [src/rl/AGENTS.md](../rl/AGENTS.md) 的 **70/15/15 父轨迹 / 整电芯切分**（反事实分叉严格跟随父电芯/父轨迹所属 split，严禁跨 split 泄露）；
  - 每条共生成轨迹除输出 `transition_model` 所需的 `p2d_state[9]`、`action_proposed[4]`/`action_executed[4]` 与 21D 目标 $[\Delta p2d\_state_9, diagnostics_3, risks_3, privileged_6]$ 外，在区段起止节点同步生成 0.1C RPT 诊断观测与第 3.2 节 MSCC 外部过程汇总特征；**只有第 3 节定义的外部可观测量进入 7D 模型特征 `x`**，21D 中的 `privileged_6` 与内部退化账本严禁进入 7D 模型输入 `x`。
- **物理因果顺序、离线联合训练与在线 RPT 门控三区分（紧接上述特征提取规则）**：
  - **物理因果链**：MSCC 引擎先由当前 11D 辨识给出有效参数摘要并从上游历史热续接还原原生场/储液状态（若存在 Fresh 均匀简化假设，该偏差严格归属 11D 状态辨识范围、不由 7D 参数吸收覆盖）；随后在该接续初态与上游历史上辨识 7D 退化参数；最后给定 `[C1..C4]` 协议执行 7D 前向 MSCC 推演。
  - **离线 MJ1 联合训练**：在既有 MJ1 数据集上，Track B 可使用上游真实历史状态联合训练条件 11D 辨识器，并以接续 MSCC/区间前向终点的可观测残差指导 7D 辨识器与目标电芯少量样本微调；训练阶段 `end_11d` 必须由同源仿真终点 Q–V 计算，不得混入实测泄露。
  - **在线实测电芯更新律**：对新电芯做在线推演时，MSCC 周期内**严禁**根据单圈预测或部分过程数据刷新 11D/7D 辨识模型；只能在**最新一次完整 RPT 完成后**，用该次真实 RPT 的终点 0.1C Q–V 与锚点同步更新 11D 摘要（`end_11d`）及 7D 后验。
- **兼容可变动作的特征编码候选**：
  - 保留既有有效区间锚点骨架：`start_qv` (200D) + `end_qv` (200D) + `start_capacity_ah`/`end_capacity_ah` (2D) + `start_11d` (11D) + `end_11d` (11D，离线 Track B 训练严格来自仿真终点 Q–V 的 11D SBI 摘要；实测在线推演仅在完整 RPT 完成后由实测终点 Q–V 的 11D SBI 摘要刷新)；
  - 以**可变动作与 MSCC 过程特征块**替代 M/D/H 的 9D 固定协议块（不再使用 `PROTOCOL_PARAMETER_NAMES`）：编码 `[C1..C4]` 均值/标准差/极值/总变差、`cycle_count_completed`、`early_cv_trigger_fraction` 与 `early_cv_stage_counts[4]`、`mscc_charge_time_s`/`cv_time_s`/`return_discharge_time_s`/`v_peak_v`/`v_end_return_v` 统计与斜率、可选（带严格 `(rate, SOC, rest, source)` 核验与掩码的）起止脉冲 `R` 特征及显式 `missing_telemetry_mask`；
  - 标准化器 `IntervalFeatureScaler` **仅在 `development` split 上等权拟合后冻结**，不引入 `validation`/`test` 或实测查询拟合，不在训练期对异常输入静默 `clip` 掩盖；若实测 query 中出现训练期恒定字段发生变化（如不同额定标称协议），须显式报错/标注 `unsupported`，不得静默删差推理。

---

## 5. 低成本小样本可辨识性预检协议（30–50 样本门控）

在批准大规模 Track B（`model/7D/joule_mj1_7d_mscc_interval_model/`）或高通量 P2D MSCC 数据工厂预算之前，必须先通过一项独立审批的小样本（`30–50` 样本）可辨识性预检门控。**40 样本 5 圈（`47606`，[5c摘要](../../results/MSCC/mscc_7d_precheck_40/precheck_summary.json)）与单核并行 100 圈（`47609/47610`，[100c摘要](../../results/MSCC/mscc_7d_precheck_40_100c/precheck_summary.json)）两轮真实 P2D 预检均已完成（均 `39/40` 完成、`sensitivity_ruler_only=true`、`parameter_truth_available=false`、`verdict_emitted=false`）**：即使在 100 圈 RPT 长度下，仅 SEI 两维达到 `SNR ≈ 1..1.55`，其余 5 个非 SEI 退化维仍 >99.95% 先验主导且 `positive_lam_rate=0`（详见 [results/MSCC/README.md](../../results/MSCC/README.md)）。依据 §5.2 判据，Track B 7D 训练集继续保持冻结（No-Go）。

### 5.1 预检实验矩阵（30–50 组 `(start_state, theta_7d, [C1..C4])`）

1. **样本规模与分层设计**：总计 `30–50` 次有限预算 P2D 区间前向（例如 40 次基础网格/LHS + 必要基准对照），在 `configs/internal/joule_mj1_7d_prior_margins.json` 与 `configs/internal/sbi_0p1c_real_split.json` 的 `development` 电芯中构造：
   - **起点多样性（`start_state`）**：覆盖代表性老化区间起点（如 RPT100/200/300/400 有效 11D 后验状态）；
   - **7D 参数扰动（`theta_7d`）**：以 [7D 先验边际](../../configs/internal/joule_mj1_7d_prior_margins.json) 众数为锚，叠加局部逐维差分与覆盖先验范围的 LHS 样本，重点覆盖历史弱辨识坐标——正极 LAM (`positive_lam_rate`)、负极 LAM (`negative_lam_rate`)、负极开裂率 (`negative_cracking_rate_factor`)、析锂速率 (`plating_rate_constant`)、死锂衰减 (`dead_lithium_decay_constant`)，以及 SEI/干涸耦合维（`sei_lithium_diffusivity`, `inner_outer_sei_partial_molar_volume`）；
   - **MSCC 动作覆盖（`[C1..C4]`）**：至少包含四类激励轨迹——温和基线（如 `[1.0, 1.0, 0.75, 0.5]`）、前段高倍率触发 4.2 V 提前截断型（`C1/C2` 接近 `2.0 C`）、后段高倍率析锂/极化敏感型（`C3/C4` 接近 `1.5/1.0 C`）、以及圈间动态切换动作序列，并与等圈数 M/D/H 基线对照。

### 5.2 评估指标与准入/退回判据

所有分析**严格限制在第 3 节实测外部可观测子集** $y_{\text{obs}}$ 上完成（含 `LLI/LAM` 置掩码 `false` 的条件，以及区分“仅终点 RPT”与“MSCC 过程遥测 + 4.2 V CV 截断 + 终点 RPT”两组观测集）：

1. **经验 Fisher 信息与响应信噪比（SNR）**：
   - 在 `log10` 先验单位下计算逐坐标雅可比 $J_{:,j} = \partial y_{\text{obs}} / \partial \tilde{\theta}_j$（$\tilde{\theta}_j = (\theta_j - \mu_{\text{prior},j}) / \sigma_{\text{prior},j}$），并按合理设备/工况分辨率尺度 $\Sigma_{\text{obs}}$ 构造 Fisher 信息矩阵 $F = J^\top \Sigma_{\text{obs}}^{-1} J$（不得虚构仪器噪声校准为真实观测误差模型，仅作无量纲灵敏度标尺）；
   - 对比 **MSCC + 4.2 V CV 截断** 与 **M/D/H 名义区间** 在弱辨识坐标（`negative_lam_rate`, `positive_lam_rate`, `negative_cracking_rate_factor`, `plating_rate_constant`, `dead_lithium_decay_constant`）上的单维 SNR $\sqrt{F_{jj}}$、条件后验标准差下界（Cramér–Rao 收缩比 $\sigma_{\text{CR},j}/\sigma_{\text{prior},j}$）及跨维共线性（$|r_{jk}|$）。
2. **4.2 V CV 截断信息增益 vs 信息删失审计**：
   - 统计不同 `[C1..C4]` 激励下的 `early_cv_triggered` 比例、`solver_failure` / `physical_state_rejected` / `boundary_rejected` 失败率，评估“提前 4.2 V 转 CV”到底是通过触发时刻/CV 占比增强了对 `R_f`/析锂/干涸的区分度，还是因高倍率早截断抹平了末段特征导致信息删失。
3. **Go / No-Go 决策门控**：
   - **若预检显示弱坐标 SNR 仍低于可辨识阈值或与 SEI/干涸存在高度共线性**：禁止盲目放大 Track B 7D 训练集规模；明确登记这些坐标在 MSCC 实测观测下仍为先验主导（后验必须保留完整不确定度，严禁静默冻结或宣称已辨识），并优先在 Track A 中通过粒子滤波保留多模态/宽分布，或调整信息最强的动作激励设计后再重检；
   - **仅当预检同时满足**：(a) 数值可完成率满足预设可行域门槛，(b) 关键 7D 维度 Fisher 条件数与响应 SNR 相对于 M/D/H 呈实质性改善且共线性可控，(c) 所选观测特征在不引入第 3.4 节任何 oracle 字段的前提下稳定可提取时，才建议向主会话/用户申请 Track B 大规模 P2D 共生成与 `model/7D/joule_mj1_7d_mscc_interval_model/` 训练预算。
