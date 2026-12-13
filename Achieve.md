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

- 八个 C1/V1 单圈动作、三具名动作等价、三原生起点的 M/A5 敏感性已实跑。`60498` A5 百圈、双模式 RPT300、重载与第 301 圈获接纳。与相同原生态 M 模拟相比，A5 平均充电时间低 **42.34 min/圈**，RPT300 的 0.1C 容量低 **0.940 mAh**。十圈健康损失排序随 D_SEI 翻转。 [第四轮原生证据](results/CCCV/issue33_digital_twin/round4/summary.md)
- RPT400 同前态、同 D401 配对的 J 为完整 RPT **−2.503 mAh**、跳过 RPT **−0.254 mAh**，时间与精确 SOC 未配平。真实数据控制门 168/168 一致，57 芯保留事实标签，A2 在同域事实风险高于 A1，OPE HOLD。 [RPT 对照](results/CCCV/issue33_digital_twin/round4/physical_accuracy/coupled_comparison.md) · [真实数据锚](results/CCCV/issue33_digital_twin/round4/real_data_anchor/summary.md)

## Issue #33 第五轮首轮源审计与评分基础设施

- 新增[round5 只读源/检查点审计与预登记评分 CLI](scripts/joule_mj1_round5_diagnostic.py)、[评分与审计模块](src/cccv_simulation/round5_preregistration.py)及[正式单元测试](tests/test_joule_mj1_round5_diagnostic.py)。评分复用 R4 的曲线形状/RMSE 函数；严格执行 0.1C `<5 mAh`、未平移 1C/J/raw/Wave/斜率/曲率门槛，固定 cohort 分母 6，并要求 J 的前圈读数与通过 RPT 检查点接续的同一已接受模拟链相连。
- cell 8 原始源核对：Q–V RPT200/300 终点为 3.132914/3.092233 Ah，终点约 2.5 V；Retention 实测 CYC200→201 容量跳变为 +21.338 mAh。Q–V 源不含实测 I、时间或 Step，Retention 仅保存逐圈容量值和动作码；纸面/名义 CC-CV 规则与可核实的源事实分开记录。
- 60492 重新评分与归档数值在 `1e-8` 内相符：起点 −17.049 mAh、终点 −12.275 mAh、1C RMSE 13.315698 mAh、J_sim −4.131919 / J_obs +21.338 mAh、raw Q1−Q10 3.941314 / 19.818000 mAh、Wave E10 1.043666 / 14.179101 mAh。只有 50–100 圈斜率过门槛；本结果不是六芯 cohort 评分。
- 六个预登记 cell 9/13/69/80/77/21 只核了 history code、Retention 圈号行和起终点 Q–V 记录存在性；未读取其容量值、未拟合/选模/前向模拟。`test48_read=false`。RPT400 前态是反事实 H50+D50 后的 D400 截止态；已有 RPT 后 SOC 只保存为两极平均颗粒化学计量代理，旧 62218 no-RPT 控制未配平时间和 SOC。
- 下一切片的两个 cell 8 最小对照、SOC 配平定义、隔离探针和 CPUcompute 单核预算见[源与状态审计 JSON](</home/zxsun/BetaBattery/results/CCCV/issue33_digital_twin/round5/round5_source_and_state_audit.json>)；60492 逐项门槛见[评分 JSON](</home/zxsun/BetaBattery/results/CCCV/issue33_digital_twin/round5/round5_60492_scorer_check.json>)和[诊断报告](</home/zxsun/BetaBattery/results/CCCV/issue33_digital_twin/round5/round5_round1_diagnostic_report.md>)。
- `pp` 环境 `py_compile` 通过，新增回归 **9 passed**，CLI `--help` 与只读 `run` 通过，`git diff --check` 通过。输出元数据保持 `release_ready=false, parameter_truth_available=false, verdict_emitted=false, exact_waveform_match=false`。

## 尚未满足的阶段条件

- 逐圈非线性轨迹预测精度、未见数据上的泛化和实芯策略收益仍缺直接证据。80% EOL 受 500 圈观测窗口和高比例右删失限制。
- 正式合并、发布与关单依团队终审及 Dispatcher 签认。当前 `parameter_truth_available=false`、`verdict_emitted=false`、`release_ready=false`、`exact_waveform_match=false`。
