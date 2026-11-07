# AlphaLIB（BetaBattery）

面向 LG INR18650-MJ1 的电池物理建模、模拟式贝叶斯识别与安全快充研究项目。

## 项目主线

当前主数据为 [JOULE 论文](https://doi.org/10.1016/j.joule.2026.102343)提供的 LG INR18650-MJ1、25 °C 数据（[Mendeley 数据集](https://doi.org/10.17632/p5vbbytz3x.1)，放电分卷见 [Zenodo 官方代码与数据](https://doi.org/10.5281/zenodo.17844207)）：81 颗电芯、名义 M/D/H 充电协议、500 圈，每 100 圈一次 RPT。当前研究任务是基于完整 CC-CV Q–V 的 11D RPT 当前有效参数识别。VITO 数据退为后线，数据和结果用于回归与来源核查，不作为 Joule 的参数来源。

截至 2026-10-14，401 条已编码 RPT 曲线的描述性闭环已完成；另有 cell 1 在 100–500 圈的 11D posterior 参数轨迹图，误差棒为 posterior 10%–90% 区间。后验评估、真实曲线反演和全曲线正向比较都没有 11D 参数真值，因此不构成模型适用性或可辨识性验收。新增 Li2025 7D 参数编码/映射处于实验性阶段；2026-11-08 在 cell 1 上完成相邻 RPT 7D 闭环：注册宽 prior 下 LAM_PE/LAM_NE 仍不可辨识；采用 Table-3 众数 ±0.5 decade 的文献数量级 prior 情景时，7D 90% 范围 ≤0.736 且 P2D draw 420/421/422 全过 30 mV/1%。完整 Joule ageing 参数集、合格五通道观测、注册 prior 下的全局 7D posterior 和 Stage B–F 验证仍未验收。7D 开发范围由 [Issue #15](https://github.com/Dianzhuanshaokao/BetaBattery/issues/15) 跟踪；11D 运行指标、图表、失败项和解释边界见 [SBI_0.1C 结果索引](results/11D/README.md)。

## 实施状态

| 功能 | 状态 | 入口或证据 |
| --- | --- | --- |
| Joule 来源登记与 100×2 Q–V 编码 | implemented | `scripts/sbi_0p1c.py` → `src/calibration/sbi_0p1c_observation.py`；405 条源记录，401 条已编码并纳入 [`data/LG_MJ1/observations/`](data/LG_MJ1/observations/README.md)；[结果索引](results/11D/README.md) |
| cell 1 7D 候选容量/电阻观测快照 | implemented | [源SHA绑定的观测JSON](data/LG_MJ1/observations/cell_1_ageing_observations.json)与[生成入口](scripts/joule_mj1_7d_observation_manifest.py)：101–500圈容量400点、RPT容量5点、RPT100–400实际SOC对齐脉冲电阻`4×2×17`点；RPT500电阻和LLI/LAM缺测，不定义似然或参数真值 |
| 11D 联合物理 prior、准平衡初态与 DFN 模拟 | experimental | 合同与固定参数见 [AGENTS.md §3](AGENTS.md#3-11d-sbi-与固定物理模型)；大规模模拟和诊断见[结果索引](results/11D/README.md) |
| SNPE/NSF 训练与后验描述性评估 | experimental | 运行结果不输出科学验收结论；见[结果索引](results/11D/README.md) |
| 真实 RPT 单曲线和 401 曲线闭环 | experimental | 没有 11D 真值，不构成模型适用性或参数可辨识性验收；见[结果索引](results/11D/README.md) |
| Li2025 7D prior 抽样/坐标与 PyBaMM 参数适配 | experimental | [li2025_7d_parameters.py](src/degradation/li2025_7d_parameters.py) 提供死锂衰减及镀锂/剥离函数桥接；[18项组件回归与符号审计](results/7D/degradation_priors/li2025_7d_parameter_bridge_audit.json)验证严格接口和参数依赖。固定参数/100圈隐态候选仍为迁移假设，完整Li2025等价及Joule标定未验收；范围见 [Issue #15](https://github.com/Dianzhuanshaokao/BetaBattery/issues/15) |
| cell 1 7D 条件输入、协议与诊断合同 | experimental | [100圈11D联合抽样入口](src/degradation/joule_mj1_11d_input.py)、[DMMMM名义协议](src/degradation/joule_mj1_protocol.py)、[原始容量/实际SOC/脉冲电阻](src/degradation/joule_mj1_ageing_observation.py)、[模型侧脉冲事件](src/degradation/joule_mj1_pulse_diagnostic.py)及[严格对齐残差](src/degradation/joule_mj1_7d_comparison.py)；[来源与迁移审计](results/7D/degradation_priors/README.md) |
| cell 1 单候选 7D DFN 可行性试运行 | experimental | [固定参数与显式初态](src/degradation/joule_mj1_7d_fixed_parameters.py)、[RPT→M求解入口](src/degradation/joule_mj1_7d_forward.py)、[外部干涸账](src/degradation/joule_mj1_dryout.py)、[圈间账桥](src/degradation/joule_mj1_dryout_bridge.py)及[实验性润湿传输模型](src/degradation/joule_mj1_wetting.py)；[技术链结果](results/7D/degradation_priors/cell_1_pilot/README.md)、[七维响应](results/7D/degradation_priors/cell_1_parameter_response/README.md)、[干涸传输反馈](results/7D/degradation_priors/cell_1_dryout_transport_feedback/README.md)。未投影M101–M111与M112探针已运行；[面积与Li/EC反馈](results/7D/degradation_priors/cell_1_dryout_reaction_area_feedback/README.md)完成RPT100→M102两圈交接及相对锂池审计；[模型脉冲探针](results/7D/degradation_priors/cell_1_pulse_probe/README.md)提供容量定义的SOC准备假设与两类压差诊断。可达域库存交换已有下述两圈技术证据；其长期验证、同口径R似然、7D posterior和全寿命闭环仍缺。 |
| 干涸可达域与固液库存交接组件 | experimental | [模型与库存映射](src/degradation/joule_mj1_wetted_domain.py)在固定物理几何下统一可达电化学面积、容量和锂库存，分账干燥固相增量并映射液相总量；[RPT100初态表达式审计](results/7D/degradation_priors/cell_1_wetted_domain/README.md)。[两圈运行入口](scripts/template/joule_mj1_7d_wetted_domain_pilot.py)的38697完成M101六事件/局部状态门，但因损失输出面积口径拒绝边界；修正后47项相关检查通过，[独立回归38698](results/7D/degradation_priors/cell_1_wetted_domain/loss_output_regression/README.md)已通过两圈各6/6事件、局部状态、逐批库存门及检查点重载，累计Li残差+3.30e−9 mol；完整机理等价与长期闭环仍未验收。 |
| 已耦合7D局部参数响应 | experimental | [响应入口](scripts/template/joule_mj1_7d_response.py)完成[38703固定八候选](results/7D/degradation_priors/cell_1_wetted_domain/parameter_response/README.md)：8 RPT＋15 M，7候选通过原两圈门、负极LAM在M101余额门拒绝，未补抽。已发现安装版空间平均缺陷，库存/LAM需修复后重验；[双候选独立合同](configs/template/joule_mj1_7d_spatial_average_regression.json)已获批准并提交38704，[修复回归记录](results/7D/degradation_priors/cell_1_wetted_domain/spatial_average_regression/README.md)已核实基准/负极LAM两候选均通过原门，Li余额约1e−12 mol；修复后全八候选及长期验证仍缺。135项相关组件检查通过，没有7D posterior。 |
| 7D耦合结果与观测轴对齐 | experimental | [预测组装/比较](src/degradation/joule_mj1_7d_comparison.py)保留完整源轴，未预测点用None和独立mask，默认要求完整覆盖；[38698记录审计](results/7D/degradation_priors/cell_1_wetted_domain/loss_output_regression/prediction_alignment_audit.json)确认未来容量2/400、未来RPT0/4、未来脉冲R0/102（全源轴0/136），RPT100锚点单列。120项相关检查通过；没有7D likelihood/posterior。 |
| Joule 完整五通道观测与 7D posterior | experimental | cell 1 容量/电阻部分观测已冻结；LLI/LAM缺测，源脉冲样点时刻未证实。路线 A 已执行一次真实反演：[19维摘要+GP/MCMC 辨识 40697](results/7D/identification/40697/README.md)，2,560 样本，只有 SEI 两维被数据明显收窄；[后验 P2D 对比](results/7D/posterior_forward/40697/README.md) 完成 2/3 draw，RPT500 容量残差 −2.73σ；[对比图索引](results/7D/simulation_comparison/README.md)。`parameter_truth_available=false`，不是科学验收；见 [AGENTS.md §4](AGENTS.md#4-7d-退化机理与信息先验) |
| 相邻 RPT 7D 闭环 | experimental | [注册 prior 全局后验](results/7D/interval_identification/pilot_cell1_11dnoise/README.md)：LAM_PE/LAM_NE 仍 5.01/4.64 decade，数据不可辨识；[文献数量级 prior 情景](results/7D/interval_identification/pilot_cell1_lamprior/README.md)：7D 90% 范围 ≤0.736，[P2D draw 420/421/422](results/7D/interval_identification/pilot_cell1_lamprior/p2d_validation.json) 全过 30 mV/1%。另有[候选 55 局部锚点后验](results/7D/interval_identification/pilot_cell1_local55/README.md) 与 draw 412 的 M490 数值失败记录。`global_identification` 仅在文献 prior 情景下成立，注册 prior 下仍不成立。 |
| Fresh电压代理驱动的完整名义RPT | experimental | [方法合同](configs/internal/joule_mj1_rpt_protocol.json)、[144步计划](src/degradation/joule_mj1_protocol.py)、[逐批耦合](src/degradation/joule_mj1_rpt.py)已完成组件验证。RPT100条件尾段74步全部完成后才放行M101，0.1C容量单列、SOC为响应、source_matched=false。[39065终态](results/7D/degradation_priors/cell_1_wetted_domain/nominal_rpt_pilot/README.md)为FAILED：0.1C两步接受，首个0.5C批次报跨segment时间顺序ValueError，具体活动步骤/根因尚未核实，M0；预算关闭，完整协议仍未验收。 |
| 同候选跨M/RPT名义轨迹编排 | experimental | [编排库](src/degradation/joule_mj1_trajectory.py)复用现有单场RPT/单圈M入口，在固定候选下传递原生状态、边界/Handoff与机械LAM；M200先于RPT200，M500后终端RPT500，无M501。22项替身及99项相关检查通过；尚未接入数值CLI、实际完整轨迹或7D posterior。 |
| RPT活动步骤与时间顺序诊断 | experimental | 已实现[步骤观察与失败定位](src/degradation/joule_mj1_7d_forward.py)、[原时间校验观察器](src/degradation/joule_mj1_time_diagnostic.py)及[单批CLI](scripts/joule_mj1_7d_rpt_diagnostic.py)，322项相关检查通过；[独立合同](configs/joule_mj1_7d_rpt_diagnostic.json)已获批准，39146已失败并关闭预算：REST1捕获相邻单点同时间边界，物理根因仍待定位。只观测、不修复时间或改solver；见[诊断索引](results/7D/degradation_priors/cell_1_wetted_domain/nominal_rpt_diagnostic/README.md)。[异常调用上下文合同](results/7D/degradation_priors/cell_1_wetted_domain/nominal_rpt_failure_context/README.md)39147已按用户批准operator_stop/CANCELLED并关闭预算，IDAKLU方法开发已获批准；[运行中观察](results/7D/degradation_priors/cell_1_wetted_domain/nominal_rpt_failure_context/runtime_diagnostic.json)记录取消前微小正窗口上限，见[终态审计](results/7D/degradation_priors/cell_1_wetted_domain/nominal_rpt_failure_context/terminal_audit.json)。 |
| 名义RPT单批IDAKLU对照 | experimental | 已获方法/代码批准，复用[原单批CLI](scripts/joule_mj1_7d_rpt_diagnostic.py)与[独立合同](configs/joule_mj1_7d_rpt_solver_comparison.json)，保留原输入/物理门，冻结26.4.3/0.6.0默认options并记录算法/一致初值/采样差异；[9输入SHA、实际空构造及授权门核验](results/7D/degradation_priors/cell_1_wetted_domain/nominal_rpt_solver_comparison_readiness.json)及354项相关回归通过。39149已FAILED/1:0、6:14，在REST1报IDA_CONV_FAIL，预算关闭；单换算法未通过，无接受态/整场RPT，见[终态审计](results/7D/degradation_priors/cell_1_wetted_domain/nominal_rpt_solver_comparison/terminal_audit.json)；见[索引](results/7D/degradation_priors/cell_1_wetted_domain/nominal_rpt_solver_comparison/README.md)。 |
| IDAKLU原生失败状态观察 | experimental | [读取器](src/degradation/joule_mj1_idaklu_diagnostic.py)只在原SolverError后提取有界raw-state/变量切片摘要，默认关闭，不接受失败Solution；[独立合同](configs/joule_mj1_7d_rpt_idaklu_failure_context.json)绑定39149失败证据；39150已FAILED/1:0、6:10，捕获原生flag−4、185个有限末返回状态与有界时间摘要，预算关闭；见[终态/坐标审计](results/7D/degradation_priors/cell_1_wetted_domain/nominal_rpt_idaklu_failure_context/README.md)。[381项相关检查及11输入SHA/空构造/执行门核验](results/7D/degradation_priors/cell_1_wetted_domain/nominal_rpt_idaklu_failure_context_readiness.json)通过；真实故障已观测，根因与物理接受未确立；见[索引](results/7D/degradation_priors/cell_1_wetted_domain/nominal_rpt_idaklu_failure_context/README.md)。 |
| 保存末返回状态的事后方程审计 | experimental | [库](src/degradation/joule_mj1_failure_equations.py)、[CLI](scripts/joule_mj1_7d_failure_equations.py)和[独立合同](configs/joule_mj1_7d_failure_equations.json)重建原四步模型、严格匹配状态metadata后才评价RHS/g/变量及代数Jacobian块；0积分/0IC求解/0RPT/0M。411项相关回归与最终34项定向检查、[原50源/33输入及backend准备核查](results/7D/degradation_priors/cell_1_wetted_domain/nominal_rpt_equation_audit_readiness.json)通过；39153已COMPLETED/0、8秒；185坐标匹配、18变量及RHS/g有限，预算关闭。该返回点尚不能确定REST1故障根因，见[实际结果](results/7D/degradation_priors/cell_1_wetted_domain/nominal_rpt_equation_audit/README.md)。 |
| RPT非线性收敛判据敏感性探针 | planned | [提案](results/7D/degradation_priors/cell_1_wetted_domain/nominal_rpt_nonlinear_probe/README.md)与[未批准合同](configs/joule_mj1_7d_rpt_nonlinear_probe.json)仅提议主积分系数0.33→0.9，其余35项选项、容差、物理与库存门保留；作用于整批含首CC。Luna独立语义审阅完成，方法未批准、代码未实现、无新求解；0.9无最优或安全资格，数值预算须在入口准备后另行确认。 |
| 7D先验的Torch/SBI接口 | experimental | [注册prior适配](src/calibration/joule_mj1_7d_prior.py)保留原独立log10三角边际、显式Generator与严格支撑；[15项CPU组件检查](tests/test_joule_mj1_7d_prior.py)覆盖逆CDF/密度/矩/域/接口。原分布float64，sbi0.26.1会包装float32；仅完成数学接口，未训练7D posterior |
| 7D 识别工程放行门、日志限流与后验/SBC/P2D 流程 | experimental | [进度字节上限与原生 IC 行限流](src/degradation/joule_mj1_log_governor.py)、[dataclass 接受标志](src/degradation/joule_mj1_record_fields.py)、[训练入口](scripts/joule_mj1_7d_train.py)、[新候选计划](src/calibration/joule_mj1_7d_campaign.py)与[后验/SBC/P2D 流程](src/calibration/joule_mj1_7d_calibration_flow.py)。40511 试点权重标记为不可用于科学结论；`scientific_acceptance` 保持 false。集群顺序见 `slurm/joule_mj1_7d_log_governor_smoke.sbatch` 起的同名前缀脚本。候选前向批次 [40519/40542/40543](results/7D/candidate_campaign/README.md) 已登记：40519 因 `rpt_complete` 回调合同缺陷失败（`b1185d8` 修复），40542 pilot 完成，40543 正式阵列 candidate 8–47 为 28 完成/12 失败，失败均为 `IDA_ERR_FAIL`/`IDA_CONV_FAIL`；无参数真值、无似然，不构成 7D posterior 或验收。 |
| Stage B–F 全寿命工厂、代理、安全控制与 RUL | defined_not_implemented | 目标合同见 [AGENTS.md §5](AGENTS.md#5-后续-stage-bf-目标合同尚非-joule-完成结果)；仓库骨架无 Joule 验证 |
| VITO 旧生产线 | legacy | 数据边界见 [`data/VITO_MJ1/AGENTS.md`](data/VITO_MJ1/AGENTS.md)；代码退役记录见 [Achieve.md](Achieve.md#2026-10-13-joule-实现退役记录) |

状态字段沿用项目约定枚举：`implemented` 表示已实现，`experimental` 表示试验中，`defined_not_implemented` 表示已定义但尚未实现，`planned` 表示计划中，`legacy` 表示旧流程。

耦合响应入口已增加接受门后的精简DFN检查点保存与逐圈summary发布；[共享读取器](src/degradation/joule_mj1_checkpoint.py)可从明确case/cycle的SHA绑定记录重建原生状态与待映射边界，已接入固定M152诊断。真实M151/M152的[无求解消费审计](results/7D/degradation_priors/cell_1_wetted_domain/cycle_diagnostic/checkpoint_consumer_audit.json)通过；状态仍保存于外部边界remap之前。该功能为`experimental`，后续区间执行仍需独立合同和预算；38704旧结果没有原生检查点，不能从轨迹数组续跑。

[长M区间技术运行38705](results/7D/degradation_priors/cell_1_wetted_domain/bounded_trajectory/README.md)已终态：RPT100及M101–151共51圈接受，M152在CC2求解失败，未到M199；预算关闭，剩余47次不可复用。接受前缀预测回放覆盖未来容量51/400，未来RPT/R尚无预测；该固定候选结果不等于7D识别或完整闭环。

[M152独立诊断38708](results/7D/degradation_priors/cell_1_wetted_domain/cycle_diagnostic/README.md)两个case均6/6事件及所有接受门通过，预算关闭；原设置5也成功，未复现38705故障，不能认定增大到10修复了问题。保持原设置的描述性接受链已到M152，未来容量52/400；没有M153、后续RPT或7D posterior。

后续RPT放电接口为`experimental`：[可达域forward](src/degradation/joule_mj1_wetted_domain_forward.py)的`run_coupled_rpt_discharge`与M共用局部状态、Li/EC及全锂接受门，要求显式提供SOC脉冲后的合格满充原生Solution；允许RPT500完整放电但不允许M501，不将500圈当作EOL。组件检查已通过，RPT准备过程和后续RPT数值执行仍未验证。

[SOC源充入电量接口与审计](results/7D/degradation_priors/cell_1_pulse_probe/README.md#源充入电量接口)已保留fresh/RPT100–400两模式各18项电量、扣脉冲累计量及来源行列/SHA，RPT500缺测；Ah单位为来源公式/容量尺度推定。该数据不提供完整时序，原有SOC/R观测与模型准备假设保持原合同。

[准备输入与观测口径审计](results/7D/degradation_priors/cell_1_pulse_probe/README.md#充入电量的模型角色与未来观测口径)确认源充入量不是已证实的控制设定值；将目标RPT实测充电响应作为输入会改变为条件重放任务。现有配对API已足够，未来脉冲R轴为102点，全源轴136点含RPT100锚点34点；完整7D推断及源匹配R准备仍未验收。

[下一阶段名义RPT提案](results/7D/degradation_priors/cell_1_pulse_probe/README.md#下一阶段名义rpt提案fresh电压代理与两mode完成门)已给出34点Fresh电压代理证据及144步两mode计划，方法已获批准并实现两mode编排/完成门。历史单mode入口只执行0.1C全放电子段，不能据此称整场RPT完成；当前技术M链不重标为完整源协议重放，整场实际数值验收仍未通过。

[M153–199独立续接38945](results/7D/degradation_priors/cell_1_wetted_domain/continued_trajectory/README.md)已完成47/47、0RPT，44分52秒，预算关闭；282步/1410数组、47检查点SHA及跨圈交接核验通过，最大逐圈Li余额约6.48e−13 mol。原条件技术链到M199，未来容量99/400、未来RPT0/4和R0/102；没有M200或7D posterior，不能将它重标为完整两mode源RPT后续轨迹。

38945的[中途诊断快照](results/7D/degradation_priors/cell_1_wetted_domain/continued_trajectory/runtime_diagnostic.json)保留初始D磁盘等待与同一作业恢复产出的事实，具体等待来源未确定；没有取消/重提或改变设置。最终47圈结论见其[终态审计](results/7D/degradation_priors/cell_1_wetted_domain/continued_trajectory/trajectory_audit.json)，Luna监控已结束。

## Stage A1 阶段性产物：实测 0.1C Q–V → 标准化编码 → SBI 参数后验

| 阶段 | 产物与入口 | 状态及解读边界 |
| --- | --- | --- |
| 实测放电 Q–V | 官方数据包中的 405 条 cell/RPT 放电曲线；名义 0.1C 完整 CC–CV。来源为 [Mendeley Data](https://doi.org/10.17632/p5vbbytz3x.1) 和 [Zenodo v1.0.4](https://doi.org/10.5281/zenodo.17844207)。 | `implemented`。4 条容量复位/非零起点记录保留拒绝原因；源 CSV 未提供实测电流、时间或 Step 字段。 |
| Q–V 标准化 | [data/LG_MJ1/observations/](data/LG_MJ1/observations/README.md)：401 个 `(100,2)` `float32` 输入，4 条未编码报告；生成入口 `scripts/sbi_0p1c.py prepare`。 | `implemented`。这是按固定容量点插值/归一化的模型输入，不是新测量、参数标签或带误差的重复波形。 |
| SBI 参数后验辨识 | 11D 当前有效参数 posterior 与逐曲线正向闭环结果，见 [SBI_0.1C 结果索引](results/11D/README.md)。 | `experimental`。真实 Q–V 没有 11D 参数真值；后验与拟合残差不构成参数正确性、可辨识性或模型适用性验收。 |

## 目录结构

```text
BetaBattery/
├── AGENTS.md       # 项目数据/科学合同、开发规范与 HPC 规则
├── README.md       # 项目概览、目录、环境/用法和文档入口
├── Workthrough.md  # 当前任务目标、阶段和未决项
├── Achieve.md      # 已完成事项、验证记录与保留的历史清理记录
├── configs/        # 模型、数据切分和运行预算配置
├── data/           # Joule、VITO 及其他数据集；含审核派生的编码 Q–V 输入
├── results/        # 本地科学结果；按结果索引维护，不整目录提交
├── scripts/        # 命令行入口与运行工具
├── slurm/          # HPC 作业脚本
├── slurm_logs/     # Slurm 标准输出和错误日志
├── sbi-logs/       # 已有的本地 SBI 运行日志
├── src/            # 可复用数据、校准、退化和控制模块
├── tests/          # 活跃自动化测试
├── scratch/        # 临时审查和撤回产物
└── pyproject.toml  # Python 项目依赖及 pytest 路径配置
```

数据、模块和结果目录的维护边界由各自局部规范补充；`results/`、raw 数据、运行日志和大数组按项目规则管理，不应因为目录存在就推断内容已经验收。

Joule 规范化 Q–V 输入的来源、编码逻辑和维护方式见 [`data/LG_MJ1/observations/README.md`](data/LG_MJ1/observations/README.md)。该目录是审核过的小型派生输入数据集；其他模型与运行结果仍写入 `results/`。

### 文件与目录命名

- **严禁**使用 `*_schema_v2`、`*_v2`、`*version2*` 或其他带版本号、版本标签的名称命名文件或文件夹；也严禁在文件名、目录名或输出路径组件中加入 `20261007T145440Z` 一类日期/时间戳运行标识。名称应稳定描述用途，独立运行用 Slurm job ID 或稳定语义名区分；schema/格式版本和时间戳写入文件内部元数据或 Git 历史。

## 环境与用法

输入/输出根统一为：CLI 的 `--data-root`/`--results-root` 默认读 `BETABATTERY_DATA_DIR`/`BETABATTERY_RESULTS_DIR`，否则项目内 `data/`、`results/`；可选 lab 根用 `BETABATTERY_LAB_SIMULATION_ROOT` 或 `--lab-root`，不再硬编码 `/data/lab`。Python 依赖和 pytest 的导入路径配置在 [`pyproject.toml`](pyproject.toml)。项目命令从仓库根目录运行，并设置 `PYTHONPATH=src:.`；集群环境、模块、Slurm 资源和数据路径规则见 [AGENTS.md §7](AGENTS.md#7-开发路径与-hpc-执行)。高耗时 DFN 模拟和模型训练经 Slurm 执行，不在登录节点运行。

查看 SBI 命令入口：

```bash
PYTHONPATH=src:. python scripts/sbi_0p1c.py --help
```

例如，进行不运行 DFN 的先验数学抽样时，应使用独立输出目录：

```bash
PYTHONPATH=src:. python scripts/sbi_0p1c.py prior \
  --count 32 \
  --seed 7 \
  --output-dir results/11D/math_run
```

完整数据登记、输出合同和已消耗预算见项目规范与 [SBI_0.1C 结果索引](results/11D/README.md)。历史预算不构成新运行授权。

## 文档索引

| 文档 | 用途 | 链接 |
| --- | --- | --- |
| 项目合同与开发规则 | 数据边界、科学合同、实现状态和 HPC 要求 | [AGENTS.md](AGENTS.md) |
| 当前 SBI 结果 | 运行记录、指标、失败项和证据边界 | [results/11D/README.md](results/11D/README.md) |
| 7D 来源与迁移审计 | cell 1 条件输入、协议、Li2025 固定量及执行门槛 | [results/7D/degradation_priors/README.md](results/7D/degradation_priors/README.md) |
| 配置规则 | 配置职责和冻结预算规则 | [configs/AGENTS.md](configs/AGENTS.md) |
| 数据规则 | 数据集身份、摄取和存储边界 | [data/AGENTS.md](data/AGENTS.md) |
| Joule 数据集规则 | LG_MJ1 来源和处理边界 | [data/LG_MJ1/AGENTS.md](data/LG_MJ1/AGENTS.md) |
| Joule 编码 Q–V 输入 | 401 条可复用标准观测及生成逻辑 | [data/LG_MJ1/observations/README.md](data/LG_MJ1/observations/README.md) |
| VITO 数据规则 | 保留的 VITO 数据和旧流程边界 | [data/VITO_MJ1/AGENTS.md](data/VITO_MJ1/AGENTS.md) |
| SBI 模块规则 | 校准实现和验证边界 | [src/calibration/AGENTS.md](src/calibration/AGENTS.md) |
| Python 项目配置 | 依赖和 pytest 配置 | [pyproject.toml](pyproject.toml) |
| 当前任务流程 | 当前目标、阶段和未决事项 | [Workthrough.md](Workthrough.md) |
| 已核实任务成果 | 交付物、验证和历史记录 | [Achieve.md](Achieve.md) |
