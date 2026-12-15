# 成果与验证

## Stage A CCCV（Issue #31，成果冻结保留）

- **Wave 9 一次性独立 test48 终验**：44/44 可运行区间完成，M2 严格递减 4,400/4,400，守恒与反混并均 44/44；固定分母 48 下 M3 `<5 mAh` 为 34/48、`<10 mAh` 为 41/48，可运行区间 MAE 2.9898 mAh。T1（RPT200–400）与 T2（RPT100→200）使用不同的 11D/P1 起点与 7D-E 口径，不能合并解释为统一的百圈开环性能；4 条 `cell_74` 排除项保留在分母。
- Stage A 的 M1/M2/M3 定义与旧运行结果见[项目合同](AGENTS.md#stage-a-cccv-闭环)和[CCCV 结果索引](results/CCCV/README.md)。Wave 9 test48 已消耗并冻结，不能再用于新模型选择。默认 7D-C、11D 条件映射及 405 端点/324 区间总账保留；`release_ready=false, parameter_truth_available=false, verdict_emitted=false, exact_waveform_match=false`。

## Issue #33 第一轮验收快照 `059c836`

| Track | 已交付证据 | 验收状态与限制 |
| --- | --- | --- |
| A — 观测与状态 API | [观测/状态合同](src/cccv_simulation/twin_observation.py)，分离观测历史、信念状态、候选动作与状态转移上下文；保留旧读取适配器。 | 接口与因果切片已交付。真实同化拒绝模拟 Q–V/retention，状态上下文按观测时点截断。 |
| B — 反事实分叉与多区间前推 | [原生 CCCV 引擎](src/cccv_simulation/cccv_engine.py)、[同起点 M/D/H 冒烟](results/CCCV/issue33_digital_twin/track_b_physical_smoke/summary.md)、[200 圈物理验证](results/CCCV/issue33_digital_twin/track_b_full_rollout/summary.md)。 | `60377` 完成 M→H 主链 200/200 圈，两次模拟 RPT 各 38 批、144 步。RPT200 重载及第 201 圈续接的原生场最大绝对差为 0。父状态隔离。证据覆盖一颗开发芯和一条完整动作序列。 |
| C — 动作条件化退化预测 | [纯 dev57 审计](results/CCCV/issue33_digital_twin/offline_audit/summary.md)、[Track C 报告与复算器](results/CCCV/issue33_digital_twin/track_c_degradation/summary.md)。 | 170 个 RPT200–400 区间、57 芯外层五折按芯留出，内层训练/校准芯组互斥。Ridge+ExtraTrees 候选 MAE：K=0/20/50 为 7.78/4.80/3.69 mAh。1C 轨迹指标与既有审计精确复算一致，只验证指标实现；候选预测评分是 dev57 内端到端按芯交叉验证，不是独立外部验证。历史 B4 K=50 的 90.6% 名义 90% 覆盖因跨折校准复用仅作探索性诊断。 |
| D — 早期寿命与控制衔接 | [Track D 报告](results/CCCV/issue33_digital_twin/track_d_early_rul/summary.md)，含多区间传播和 M/D/H 模拟排序。 | Retention 观测止于 500 圈；80% SOH 达标/右删失率在 0.1C 名义容量口径为 1/57、98.2%，在 1C 名义口径为 7/57、87.7%，不足以监督 80% EOL RUL。RPT200→500 的同化前评分、策略奖励排序都只是 dev 模型结果；无实芯寿命收益或热安全结论。 |
| E — 工程一致性 | [Issue #33 阶段验收索引](results/CCCV/README.md#issue-33-数字孪生阶段证据)、[模型与归档入口](model/README.md)。 | 7D-E v7 的 RPT100 K=0 与冻结 v6 等价。严格模式在评分前检查 cohort 权限，Wave 9 分臂复算写入独立临时目录。`b0/e0` 坐标偏移纳入解析回归测试。 |

八组集成回归为 **292 passed in 30.28 s**。`compileall` 与 `git diff --check` 通过。完整运行产物存于本机 `results/CCCV/issue33_digital_twin/`。[Issue #33 证据索引](results/CCCV/README.md#issue-33-数字孪生阶段证据)

独立跨家族整改复核与新物理证据终核均为 `PASS_WITH_CAVEATS`。第一轮评估及适用范围见 [Issue #33 阶段验收证据](https://github.com/Dianzhuanshaokao/BetaBattery/issues/33#6-阶段验收证据)。

## Issue #33 第二轮证据

- 控制环境与多区间递推共用完整已执行前缀。真实 K20/K50 只用绑定于同芯同轨的有效窗口，代理推进清除旧原生引用并保留模拟前缀。独立名义回放沿用前三个预测节点的 36 个历史指标，策略的 1,736 次拒绝使用各自 56 芯的完整分母。八组相关回归 **315 项通过**。[第二轮验收证据](results/CCCV/issue33_digital_twin/round2/summary.md)
- 真实观测绑定电芯、轨迹、实际执行窗口和截止时点。原生分叉保留真实锚点及账本，并按被接纳的原生状态更新圈号与模型时间。独立复审的核心回归为 198 项通过。物理状态证据由既有作业 60377、RPT200 检查点只读加载及本轮 mock 调用链构成。[复审记录](Workthrough.md)
- 同预算 56 芯开环对照中，RPT500 的整芯留出 MAE 为 7D-E Stage1 **28.31 mAh**、Ridge+ExtraTrees **30.73 mAh**。RPT500 完整动作前缀的训练侧支持为 0/56。生产策略同时启用完整前缀和特征域闸门时，56 芯的三段枚举均无可选方案。[开发集复算](results/CCCV/issue33_digital_twin/round2/summary.md)
- 既有 15 个区间、12 颗开发芯的 1C 仿真与实测配对，按芯等权逐圈 RMSE **27.75 mAh**，E10 绝对误差 **20.41 mAh**。J 缺同链模拟的 RPT 前读数，配对分母为 0。0.1C 名义 80% SOH 的唯一越阈为区间删失 `(400, 500]`，其余 56 芯右删失。[逐圈与删失证据](results/CCCV/issue33_digital_twin/round2/summary.md)

## Issue #33 第三轮已验证证据

- RPT 真观测绑定初始状态身份，并核对已有的起点实测容量。K 窗口按发布时间和已经执行的状态限定；策略排名要求显式决策资格，预测容量损失、实测容量损失、同化修正和锂闭合残差分别记账。八组回归 **318 项通过**，旧名义回放指标、策略拒绝账本和删失结果逐项复现。[第三轮实验摘要](results/CCCV/issue33_digital_twin/round3/summary.md)
- 同折 56 芯 RPT200 开环，RPT500 的低维递推 MAE 为 **38.40 mAh**，整芯留出 7D-E Stage1 为 **28.31 mAh**。加入更早动作的平均强度或改用直接多步 Ridge 均无增益。完整前缀训练侧支持为 0/56，数值用于诊断。[健康状态对照与复算](results/CCCV/issue33_digital_twin/round3/summary.md#s2--自主递推与直接固定窗口预测)
- 57 芯的完整五段协议各只出现一次。三段仅用完整前缀可保留 624/1,512 条，加上特征域后为 0/1,512。冻结 Q–V/1C 表示造成额外偏移，实际路径的事实特征域外为 33/168，递推为 118/168，只刷新诊断块的事后对照降至 51/168。[支持域诊断](results/CCCV/issue33_digital_twin/round3/summary.md#s1--严格支持域与候选窗口)
- 归档 15 段 1C 实测与仿真按芯等权 RMSE **27.75 mAh**，E10 误差 **20.41 mAh**，配对图并列 1,515 个隔离 0.1C 模拟探针和实测 RPT 端点。有效 D_SEI 在既有固定上下文的采样锚点上可插值，跨状态和跨动作映射尚缺证据。J 仍无同链同动作配对。[物理证据与最小补证建议](results/CCCV/issue33_digital_twin/round3/summary.md#s3--现有物理轨迹及有效-d_sei)
- 相同 RPT200 起点和观测预算下，56 芯中 48 芯可在严格门内比较 M/D/H 单段动作，51 芯至少有一个动作，5 芯弃权。80% 和 85% SOH 在该固定窗口无新增越阈。可行性结论限开发集单段代理和事实动作评分，尚缺实芯反事实、安全性与完整 RUL 证据。[单段与删失复算](results/CCCV/issue33_digital_twin/round3/summary.md#s4--rpt200-单段控制代理)
- R/S4 与 S1/S2 已独立复核，判定均为 `PASS_WITH_CAVEATS`。离线入口和物理图表均有复算记录。 [第三轮实验摘要](results/CCCV/issue33_digital_twin/round3/summary.md)
- 已批准的单核作业 `60492` 从 60377 保存的 `cell_8` RPT200 续 M，100 圈与双模式 RPT300 完成，运行 10 分 34 秒。首个同链同动作 J 实测 **+21.34 mAh**、模拟 **−4.13 mAh**，1C RMSE **13.32 mAh**，E10 误差 **15.88 mAh**。固定参数模型未复现这次容量恢复。 [原生 M 续接验收](results/CCCV/issue33_digital_twin/round3/physics/native_forward/summary.md)

## Issue #33 第四轮数值研究证据

- 独立复核 `a62ae78` 的工程证据为 `PASS_WITH_CAVEATS`，复跑 119 项通过。`60492` 的 0.1C 起终点偏差为 −17.049/−12.275 mAh、未平移 1C RMSE 为 13.316 mAh，实测精度待第五轮解决。 [独立复核](results/CCCV/issue33_digital_twin/round4/independent_review.md) · [阶段评论](https://github.com/Dianzhuanshaokao/BetaBattery/issues/33#issuecomment-7668234679)
- 八个 C1/V1 单圈动作、三具名动作等价、三原生起点的 M/A5 敏感性已实跑。`60498` A5 百圈、双模式 RPT300、重载与第 301 圈获接纳。与相同原生态 M 模拟相比，A5 平均充电时间低 **42.34 min/圈**，RPT300 的 0.1C 容量低 **0.940 mAh**。十圈健康损失排序随 D_SEI 翻转。 [第四轮原生证据](results/CCCV/issue33_digital_twin/round4/summary.md)
- RPT400 同前态、同 D401 配对的 J 为完整 RPT **−2.503 mAh**、跳过 RPT **−0.254 mAh**，时间与精确 SOC 未配平。真实数据控制门 168/168 一致，57 芯保留事实标签，A2 在同域事实风险高于 A1，OPE HOLD。 [RPT 对照](results/CCCV/issue33_digital_twin/round4/physical_accuracy/coupled_comparison.md) · [真实数据锚](results/CCCV/issue33_digital_twin/round4/real_data_anchor/summary.md)

## Issue #33 第五轮实测精度与科学边界

- **RPT400 起点投影对照（62323）**：固定 RPT100 11D 投影把 `cell_8` RPT400 0.1C 容量绝对误差由未锚定的 `5.50 mAh` 增至 `25.33 mAh`（`+19.83 mAh`）。干净 Dev51 endpoint-conditional 11D 仍是未经验证的候选，尚不能称为修复。[对照报告](results/CCCV/issue33_digital_twin/round5/round5_round2_controls_report.md)
- **等时、负极化学计量匹配的 RPT/sham 对照（62324、62334）**：62324 在 `44.68 h` 静置中观测到 `−8.1424×10⁻⁵ mol` 可逆镀锂剥离（约 `+2.18 mAh`），用于设定剥离补偿。62334 匹配 sham 静置 `44.71 h`、总时长 `44.745 h`；时间残差 `−2.91×10⁻¹¹ s`、`neg_sto` 残差 `−1.24×10⁻⁷`。`J_rpt=−2.503 mAh`、`J_sham=−1.152 mAh`，RPT−sham 为 `−1.351 mAh`。[匹配结果](results/CCCV/issue33_digital_twin/round5/round2_cell8_sham/contrast2_matched_result.json)
- **Dev51 边界签名与独立早期 1C 诊断**：正式签名覆盖 `204/204` 个窗口，封存列未读；`J_obs>0` 比例为 `100%`，中位数 `+27.60 mAh`，同动作 `M→M / D→D / H→H` 中位数分别为 `+21.99 / +24.43 / +38.87 mAh`。另一个 `203/204` 窗口的 `Q_1C(k+1)−Q_0.1C` 诊断中位数为 `+0.37 mAh`（`50.7%` 为正），`H→M PERM_STEP=+32.34 mAh`；结果提示 H 相对 M/D 约多 `17 mAh` 的慢可逆容量差压低，不作为已验证机制。[边界签名报告](results/CCCV/issue33_digital_twin/round5/round2_dev51_signature/dev51_boundary_signature_report.md)
- **可选负极 overhang 遥测与敏感性诊断（62349）**：`anode_overhang=None` 默认保持。M 的零静置 RPT 驱动方向不成立：线性 `theta_n(M)=0.4487`，低于 RPT400 有效值 `0.506–0.563`；本地 `anode_ocp_mj1` 下 RPT400 `U_eff=0.0978–0.1026 V`，也低于 M/D/H。D401–D405 因 `skipped_no_feasible_pair` 未运行，并依 Path 1 退役。独立非线性 OCP 离线敏感性扫描为 `1,602` 点（18 k × 89 个 0–22 h 静置时长）；335 个筛选后可行点的 H/D 均不高于 `1.035`，Dev51 为 `1.308–1.591`。[遥测与 smoke 报告](results/CCCV/issue33_digital_twin/round5/round3_overhang/overhang_telemetry_and_smoke_report.md)
- **零静置 H/D × RPT/sham 四臂对照（62359）**：sham 配平、守恒及四步 0.1C 隔离探针门均通过（Li 残差 `≤6.04×10⁻¹⁴ mol`、孔隙残差 `0`、sham 时间残差 `0 s`，`neg_sto` 残差 `−1.29×10⁻⁸ / −2.44×10⁻⁸`）。H 的 RPT/sham `J=−2.381/−1.064 mAh`，D 为 `−2.448/−1.128 mAh`；`dd_J_total=+0.003292 mAh`，低于预冻结 RPT400 停止阈值 `5.4605 mAh`（Dev51 RPT200–400 参考带 `5.4605–12.6415 mAh`，跨端点中位数 `10.3980 mAh`）。`D1−0.1C=−12.10 mAh`，停止规则触发：`native_model_explains_hd_gap=false`、`dominant_component=none_falsified`。判定仅限 `controlled_unified_D_post_treatment_rpt_interaction_only`。[四臂对照报告](results/CCCV/issue33_digital_twin/round5/round5_hd_contrast/hd_four_arm_contrast_report.md)
- **Track 2A Dev51 来源审计与冻结清单（零 Slurm）**：7D Stage 1 的 Dev51 排除核验为真，`152/153` 区间有效，11 芯验证 MAE `10.04 mAh`。12 个旧 11D 池及默认 `model/11D`、`model/7D` 均带有上游封存芯 lineage，故可复用干净 11D 池为 `0` 并 fail-closed。冻结的 Dev51 `RPT100→200` 试点为 `3×128`（`55M/71D/54H`）、后续 `6/3/3` 划分，并登记 8 个 7D 先验向量（seed `20261214`）。[Dev51 拟合报告](results/CCCV/issue33_digital_twin/round5/round3_dev51/dev51_round3_report.md) · [来源 lineage 审计](results/CCCV/issue33_digital_twin/round5/round5_track2a_audit/track2a_source_lineage_report.md)
- **Path 1 与数据边界**：用户已批准路线 1。此阶段没有再次读取或使用 `test48`（该集已在 Stage A Wave 9 一次性使用并冻结）；预登记六芯 `9/13/69/80/77/21` 未用于拟合、选模、前向模拟或评分，仅在 R5 做过元数据存在性预检，并披露旧 Stage A 上游训练 lineage。六芯评分及未执行的配对 overhang smoke 均退役。质量标志保持 `parameter_truth_available=false, verdict_emitted=false, release_ready=false, exact_waveform_match=false`。

## 尚未满足的阶段条件

- 现有结论限于冻结的 25°C 等温 11D+7D P2D 基线及已测路径；非等温、未记录静置和可逆镀锂动力学属于后续物理扩展，当前证据不支持完整解释 H/D 差异。六芯评分与 overhang 配对 smoke 已按 Path 1 从本阶段退役。
- 后续独立事项可先做干净 Dev51 `3×128` 11D 试点，再决定是否提出新的六芯评分；当前没有经验证的 11D 精度修复。未见数据泛化、实芯策略收益和 80% EOL 预测仍缺直接证据，后者受 500 圈观测窗口及右删失限制。
- 正式合并与关单待最终跨家族复核和 Leader 收据。`parameter_truth_available=false`、`verdict_emitted=false`、`release_ready=false`、`exact_waveform_match=false`。

## Issue #36 数值等价的单核优化与多进程吞吐评估

- **代码入口与安全默认值**：新增 [运行时缓存模块](src/cccv_simulation/step_runtime_cache.py)、[非侵入式性能剖析器](src/cccv_simulation/perf_profiler.py) 及 [单核基线 CLI](scripts/joule_mj1_perf_benchmark.py)、[单变量消融 CLI](scripts/joule_mj1_perf_ablation.py)、[多进程扩展 CLI](scripts/joule_mj1_perf_scaling.py)。在 [ageing_forward.py](src/cccv_simulation/ageing_forward.py)、[wetted_domain_forward.py](src/cccv_simulation/wetted_domain_forward.py)、[cccv_engine.py](src/cccv_simulation/cccv_engine.py) 与 [rpt_protocol.py](src/cccv_simulation/rpt_protocol.py) 中强制启用轨迹/RPT 独占缓存（已移除关闭开关与旧速度基线回退；所有标准构造器/CLI 始终使用缓存），保持 PyBaMM 26.4.3 + CasADi + IDAKLU 方程、网格、分量容差、逐批 `clear()` / fresh `y0` 映射 / Li 与孔体积守恒审计及 `fork()` 缓存隔离不变。
- **Step 1 单核基线拆解（Slurm `62357`，`c8` 单核单线程）**：`cell_8` RPT200 尾态 10 圈 `M`（A）与反事实 D400 后完整双模式 RPT400（B）墙钟分别为 `52.00 s`（Cycles 2–10 中位 `5.235 s`）与 `111.31 s`，**构建 + 求解器设置 + 交接占 93.1%（A）/ 94.4%（B）**，IDAKLU 积分仅占 **6.36% / 3.99%**（未归因墙钟 `<1.63%`，与归档容量差 `0.0 Ah`），故暂不引入 Rust/SPG，优先消除重复构建与设置开销。[Round 1 基线报告](results/CCCV/issue36_perf/round1_baseline/baseline_report.md)
- **Step 2 单变量消融与全量物理/守恒验证（Slurm `62365`，`c8` 单核单线程）**：三臂配对结果（`baseline` → `only_step_runtime_reuse` → `step_runtime_plus_audit_reuse`）：A Cycles 2–10 中位耗时 `5.304 → 2.247 → 1.977 s`（**2.68×**，10 圈总墙钟 `52.767 → 23.083 s`），完整 RPT400 `111.606 → 79.194 → 68.416 s`（**1.63×**），完整 solver setup `60→6`（A）/ `110→44`（B），参数处理 `70→7` / `148→45`，未归因墙钟 `<0.11%`。配对数值差在 A（10 圈）、B（38 批 / 10,196 项物理字段）、D401 活态/重载续接、`M→H→D→M` + CONTINUOUS 切换、预热 `fork()` 隔离与 M/D/H 排序（`H>M>D`）上全部为 **`0.0`**（Li 闭合残差 `≤3.37×10⁻¹⁴ mol`，孔体积残差 `0`）。[Round 2 消融报告](results/CCCV/issue36_perf/round2_ablation/ablation_report.md)
- **Step 3 多进程独立轨迹扩展（Slurm `62371`，`c6` 32 物理核，每进程单线程）**：固定 16 条纯开发集轨迹（`[8,33,47,60] × [M,D,H,A5]`，每条 10 圈 60 事件，零留出 6 芯 / `test48` / `sac` 读取），全部 6 阶段达成 **16/16 有效（0% 失败）**、独立物理核绑定全通、跨并发 `P=2/4/8/16` 与 `optimized_p1` 达到 **IEEE-754 float64 位级一致**、`baseline_p1` vs `optimized_p1` 终态原生向量最大差 `0.0`：
  - 有效吞吐：`baseline_p1` `58.62` → `optimized_p1` `120.20`（**2.05×**）→ `optimized_p2/p4/p8/p16` **`243.46 / 468.66 / 887.37 / 1,541.63 轨/小时`**（相对未优化单核 **26.3×**），每核时吞吐 `120.20 → 121.73 / 117.17 / 110.92 / 96.35 轨/核·小时`，扩展效率 **`101.3% / 97.5% / 92.3% / 80.2%`**；`P=16` 阶段墙钟 `37.36 s`、最慢任务 `36.77 s`（拖尾比 `1.020`）、并发 RSS 上界 `17,274 MiB`（单进程 `VmHWM` 中位 `967 MiB`）、I/O 并集占比 `17.95%`。[Round 3 扩展报告](results/CCCV/issue36_perf/round3_scaling/scaling_report.md)
  - 集群 SMT 诊断证据（Slurm `62370`，`c8`）：实测 `slurm.conf` 将 SMT-2 节点标为 `ThreadsPerCore=1`，导致朴素 `--ntasks=16` 仅分配 9 个物理核并使 `P=2` 效率跌至 `64.8%`、`P=16` 降至 `1,094.7 轨/小时`（`56.9%`）；经物理核去重与直接 `Popen` 绑核修复后 `P=16` 吞吐提升 `+40.8%`。[SMT 诊断归档](results/CCCV/issue36_perf/round3_scaling_job62370_smt_diagnostic/scaling_report.md)
- **回归与边界**：合入 `feat/digital-twin` 后 9 套 CCCV/湿润域/端点续接/overhang/性能回归测试 **279 passed, 0 failed**。限制：未改动物理模型与积分器，运行时缓存强制启用、不保留旧速度基线回退；无 SMT 争用结论限定于本作业并发 rank 之间；仍保持 `parameter_truth_available=false, verdict_emitted=false, release_ready=false, exact_waveform_match=false`。

## Issue #37 非线性退化机理（首轮+夜间授权阶段）

- **Dev51 实测诊断**（仅 51 Dev51，封存列未读）：同协议 101–500 圈 1C 容量单斜率 vs 连续分段线性（k=5 主口径，k=0/10 敏感性；ΔBIC≥10、后段更负≥0.20 mAh/圈、拐点后≥30 观测、额外损失≥5 mAh、knee 位移≤25 圈）：**15 芯明确持续加速**（4,14,17,18,19,25,36,37,39,52,53,54,55,58,75），**10 芯证据不足**，**26 芯未见明显加速**。RPT 边界 `Q[b+1]-Q[b]` 204/204 为正（中位 +27.60 mAh，半衰期 7 圈）；换协议核心台阶中位 +15.91 mAh；80% EOL 另计：0.1C RPT **0/51**，1C/Q1 **4/51**（17@494,53@474,54@423,71@456），对应 0.1C RPT500 仍 81–84%。[报告与图表](results/CCCV/issue37_nonlinear_degradation/measured_diagnosis/report.md)。
- **最小双支路耦合与 P0/P1 一致性**（cell55 RPT200 checkpoint，DHMMM，cycle201 M；CasADi/IDAKLU 联立，fraction 0.8/0.2，未改正式基线）：P0 cycle201 对齐归档官方 `m_cycle_201.json`（时长差 5.4e-5 s，容量差 2.0e-5 mAh）；P1 同参双支路 vs P0：最大相位时长差 4.0e-5 s、容量差 8.9e-6 mAh、电压差 1.5e-13 V、份额误差 3.7e-11、总锂差 2.17e-13 mol、孔体积差 1.28e-18 m3；rest 与重载续接差 0。见[一致性报告](results/CCCV/issue37_nonlinear_degradation/twin_consistency/report.md)。
- **P3 r=1 vs 4 配对（230 圈 cycles 201–430）**：U0/T1/P3 r=4（k_A=0.625k0,k_B=2.5k0，面积加权 1.0 k0）1C 容量衰减 6.976241/6.976239/6.976344 mAh；P3−U0 最大 |ΔQ| 1.04e-4 mAh、末值 −1.03e-4 mAh；局部 negative LAM 面积归一化损失比 B/A=4.001，支路活性材料变化 A −6.73e-5 / B −2.69e-4（加权平均与 U0 −1.08e-4 一致）；支路份额偏离面积权重线性增至 4.93e-4（A 份额升、B 降，弱负反馈；早期 2.00e-6/圈→晚期 2.18e-6/圈），电压约束差 ≤2.1e-13 V，析锂过电位最小 0.295–0.318 V 无析锂驱动。匹配早期校准均匀基线（k/k0=1.000081）与 P3 最大 |ΔQ| 9.48e-5 mAh、末值 −8.66e-5 mAh，无容量拐点/加速曲率。结论：**最小双支路模型中局部 LAM 异质性单独不产生容量跳水，分流呈弱负反馈**；当前最小模型固定 accessible fraction、未纳入每圈 wetting/dryout 边界更新（230 圈基线衰减弱于官方归档/实测），故对真实 MJ1 主因仍属证据不足，不能排除接触电阻/压力演化、析锂或干涸边界耦合。[延长分析](results/CCCV/issue37_nonlinear_degradation/p3_extended_230cyc_analysis/analysis_report.md) · [均匀匹配分析](results/CCCV/issue37_nonlinear_degradation/p3_uniform_match_230cyc_analysis/analysis_report.md)。
- **资源账本**：共 6 个 Slurm 作业（含 2 个修复前失败作业），按申请累计 **3.67 核时 / 8 核时**，均 CPUcompute 1 CPU 单线程 `--no-requeue`，无自动重提；未读取 test48/预登记六芯，未改正式 11D/7D 基线，未合流/关单。质量标志保持 `release_ready=false, parameter_truth_available=false, verdict_emitted=false, exact_waveform_match=false`。

## V2.5 Workflow Engine（`betabattery-team-v25`）

- **单主对话树状闭环（Slice 3）与多维门控**：重构为 `1 Issue = 1 Worktree = 1 Top-Level Leader Thread`（`t3_thread_launch` 起 `neonHigh` Leader；Advisor `solXhigh`、N 个写隔离并行 Worker `lunaMax` 与跨家族 Reviewer `deepseekFlashHigh` 均通过 `delegate_task` 原生 `subagent` 树派生与唤醒）；`betabattery-team-v25` `mode:"leader-ledger"` 承担持久化状态账本、多 `WorkerSubtask` 写隔离合同与 `baseSha`/Advisor+Leader 同摘要签认、Slurm 预授权与幂等台账（`CPUcompute` 1 核 `--no-requeue`、`OMP/OPENBLAS/MKL=1`、封存 `test48`/6 芯/`sac`）、每 3 轮 `round-checkpoint` 门控、结构化 GitHub 阶段评论、断点恢复（`priorRunId`）与达标后非强推合流 `targetDevBranch` 关单校验（`validateMergeAndCloseGate`）。同时保留既有 V2.5 `normal`/coordinator/outbox-ACK 能力。
- **实测验证**：
  - 本地回归与故障注入：`node --test tests/test_t3_team_workflows.ts` **62 passed, 0 failed**（含 Slice 3 `subtasks` 写隔离、动态 `dataManifest` 写封存检查、单主对话 `subagent` 树校验、跨轮 pending 超集强校验与 Reviewer 消解、先合流验证后关单及结构化阶段评论）；`deploy.mjs --variant=v25`（输出 SHA-256 `99929c9d46b5c10cc3f8075b6fc60cc52ddd33d93a9a60bf035911a806d887e9`）与 `--variant=v242 --check` 通过，V2.4.2 已部署产物 SHA-256（`a89c5bb53a66afb1ba366ed2607880905bae82a4781c5c6efb0d179472933da3`）未变且受 `--allow-replace-v242` 保护。
  - live T3 无模型测试：22 轮 110 个机器门（`47be6b22f45e64c8a6d207a4c6a1632a`）**110/110 acked**，`p50=2413ms`、`p95=2615ms`、`max=2814ms`、`0 timeouts`、`0 missed`；Slice 3 单主对话 `singleLeaderSubagent` 冒烟（`5d44ba84d64736bdb4ae13ed3f760d9d`）、`leader-ledger` 跨轮断点恢复中省略 pending 阻断停机反例（`b46159a345879c34fe275307e1e8a2ea`）及携带 pending 经 Reviewer `resolvedPendingItems` 与非强推合流验证后闭环正例（`9c7c3a41a9dcd8a86ebe468231e2dbab`）均通过。
  - 真实 Yanli 集群 Slurm 无害单核 smoke：先验证 `test48` / `cell_9` / `/data/sac/sample.csv` / 2 核 / `GPUcompute` 零 `sbatch` 拦截，随后提交并完成 `jobId: 62250`（`CPUcompute` 节点 `c8`，`1 core`、`OMP/OPENBLAS/MKL=1`、`sacct COMPLETED|0:0` 及原子完成工件通过）。
  - 安全清理归档：已导出 294 个线程索引、37 条历史 run、16 条清理备份及前后 git worktree/branch 快照至主树 `/home/zxsun/BetaBattery/results/workflows_cleanup_v25/cleanup_manifest.md`，安全移除 18 个旧版部署文件、前后共计 40 个干净旧 worktree 与 37 个已合并旧分支，并归档 16 个旧版专属线程。
  - Issue #33 遗留工作树清理（2026-12-14）：A 组 R5 子代理 20 个干净已合并工作树与 B 组早期 R1–R4 20 个工作树（1 个已合并祖先、19 个 patch 等价）全部清理，共移除 40 个工作树、删除 40 个本地分支（B 组 18 个 patch 等价分支经授权 `git branch -D`；2 个脏工作树经授权丢弃旧草稿后强制移除）。B 组 `feat/continuous-action-study` 未归档日志归档至 `/home/zxsun/BetaBattery/results/workflows_cleanup_v25/preserved_slurm_logs/`，完整清单见 `/home/zxsun/BetaBattery/results/workflows_cleanup_v25/worktree_cleanup_issue33_postpush.json`（均被 `.gitignore` 忽略）。
  - 后续分支/远端/旧工作树清理（2026-12-14）：删除 7 个冗余本地分支（5 个已合入或 patch 等价分支、`feat/t3-team-workflow-v25` 与 `feat/stage-a-11d-train`）及 7 个已合入/patch 等价 `origin` 远端分支；移除 8 个旧工作树（6 个干净旧工作树保留各自分支；`feat/t3-team-workflow-v25` 与归档旧 11D 模型后的 `feat/stage-a-11d-train` 一并删除分支）。归档日志与旧模型存于 `/home/zxsun/BetaBattery/results/workflows_cleanup_v25/preserved_slurm_logs/` 及 `preserved_models/stage-a-11d-train/`（被 `.gitignore` 忽略）。最终工作树 `59 → 11`（主树 + 7 个 Issue #36 相关 + 3 个保留旧树 `feat/mj1-p1-rpt100-anchor`、`mscc-n8-v5`、`stage-a-nonlinear-m3`），本地分支 23、远端分支 3；Issue #36 开发树全程未触碰。
- **边界与限制**：T3 v0.1.15 原生不提供出站 wait webhook 与线程/run 永久删除接口（`t3 workflow hooks` 仅限 run 启动，`t3_thread_organize` 仅支持 `archive`）；`t3_thread_read` 单独不暴露 `options`，需 `t3_thread_configure` 桥接验证。尚缺真实长时（>数小时）多模型无人值守全流程实跑（不虚报 10/10 长跑保证）。
