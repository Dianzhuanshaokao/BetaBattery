# 成果与验证摘要

## 可复用基础

| 交付物 | 入口 | 范围与限制 |
| --- | --- | --- |
| 11D RPT等效初态 | [11D索引](results/11D/README.md)、[模型索引](model/README.md) | 401条描述性闭环，无参数真值 |
| 7D机理、prior和区间模型 | [退化规范](src/degradation/AGENTS.md)、[区间结果](results/7D/interval_posterior/formal_seed7_corrected/README.md) | corrected模型2540行、best epoch8；区间全范围未逐项通过 |
| MSCC引擎与最小环境 | [引擎](src/degradation/joule_mj1_mscc.py)、[环境](src/rl/joule_mj1_mscc_env.py)、[CLI](scripts/joule_mj1_mscc.py) | 五个有单位观测、25°C等温、reward=0且禁用；不含有效belief/shield/SAC/RUL |

## 长期仿真证据

- [47011 summary](results/MSCC/47011/summary.json)：第64圈因单批Li差额拒绝，63完成、1失败、36未尝试；旧summary错误写成72未尝试，历史文件不改写。
- [47012 summary](results/MSCC/47012/summary.json)：Slurm COMPLETED/0:0，13分31秒；cell1/RPT200、历史100→200的log10后验均值、动作`[1.5,1,0.75,0.5]`，100圈及600命名事件均完成。
- 本轮独立只读审计：逐圈Li identity和最大1.509e-11 mol；37个单批残差超过2e-9 mol，最大3.127e-9。100圈whole-cell残差累计-1.478251077e-9 mol，与首末全部锂池重算差值一致；这不是运行时新增累计验收门。
- 输入及配置、数据口径、数值与证据限制见[MSCC索引](results/MSCC/README.md)。不将圈内抵消称为误差消失，不从单一路径外推普适长期稳定、参数真值或热安全。

## 本轮开发与验证

- 修复CLI失败后未尝试计数双增量；100圈第64圈失败的回归为64尝试、63完成、1失败、36未尝试，完整CLI组件15项通过。仅影响未来输出，47011/47012均保留。
- 每个branch summary新增`lithium_balance_diagnostics`：逐圈带符号和、最大单批绝对差额/超限批数、累计全池有符号和/绝对和及覆盖率。缺诊断为null或partial，合并CC/CV的非账本placeholder不重复计数，正负求和使用math.fsum；不增加累计拒绝门。
- 实际历史只读后处理复核：47012报告available/600批/37超限，累计-1.478251077e-9 mol；47011报告partial/383个whole-cell残差、1批缺失、36圈未尝试。15项CLI回归、54个文档本地链接目标及diff格式检查通过；未修改solver、prior、物理数值或逐圈2e-9 mol接受规则。
- 本轮未运行新DFN、训练或posterior抽样。所有新核查来自既有JSON及Slurm记录；代码和文档改动未提交/推送。

## 维护

当前任务见[Workthrough](Workthrough.md)，逐运行证据见[results索引](results/README.md)，历史版本查Git。已关闭的旧方案Issue #7/#13/#14/#25–#28按方案调整处理，不补记原验收完成。

## 新增1000圈验证

用户已明确确认另跑1000圈。使用47012同源初态及保存的7D log10均值、同一动作和接受规则，不重复后验抽样；一次新准备后连续执行，失败停止、不自动补跑。入口和定向回归由Luna/max完成：CLI22项通过，py_compile、两份SBATCH的bash -n及当前module avail/spider核验通过。作业47013已仅提交一次并在CPUcompute/c8运行（4CPU、24h、no-requeue），实际inputs与47012数值相同；`summary.json`核实1000/1000圈完成，失败0、未尝试0、准备完成。输出见[47013运行说明](results/MSCC/47013/README.md)。

## 47013输入来源澄清

用户列出的机理初态、储液/润湿/干池、机械LAM账本锚点、本构迁移、数值尺度及solver设置已与实际inputs和构造代码交叉核实；详细数值集中于[MSCC非辨识输入说明](results/MSCC/README.md)。它们不是RPT200机理状态辨识结果，不能因与11D/7D后验共同加载而改变来源身份。47012/47013仍使用恒定SEI快照模型的既有RPT200 11D，并未完成固定7D后重做终点RPT的第二次SBI。实际IDAKLU与内部JSON旧Casadi标签已明确区分。本次仅更新来源说明，未改代码、配置、输入JSON、参数、安装环境或作业状态。

本次文档核查：61个本地链接目标及`git diff --check`通过；未执行新代码测试或数值作业，保留并行更新的后续SBI路线说明。

## 前一轮均匀化方案回退

前一轮按用户决定撤回均匀化/theta-only状态校正开发，并暂停子智能体；随后接口授权已明确恢复本期两名owner。校正模块与对应测试尚未创建，无新增校正代码需删除；只回退相关规范/路线/工作记录条款，保留原生状态续接、用户既有代码配置和全部科学运行产物。未干预47013，未改变SBI维度或重启任何计算。

## 终点条件SBI接口开发授权

用户确认保留全部11自由候选坐标，并恢复GPT-6-Luna / max执行接口实现和组件测试；不新增P2D或训练。已核对既有SBI仍采用恒定SEI/均匀浓度快照，继承端点的RPT前向组件可提供基础，但新条件后验和原生状态映射尚未实现。用户随后确认按比例缩放eps_s、以常数浓度偏移保留梯度，保其他Li物质量且允许派生场按现有模型变化；Lref与7D不刷新。旧均匀化/theta-only方案不恢复。首期接口及数学数组组件已由owner交付并完成主根联合验证，见下节；真实原生IC映射/DAE/条件后验仍未完成。

## 终点条件SBI首期接口交付

- 新增[校准接口](src/calibration/joule_mj1_endpoint_sbi.py)与[状态映射接口/数组投影](src/degradation/joule_mj1_endpoint_state.py)，完整11维采样坐标和物理值分别传递，固定7D/参考/原生对象由单一上下文携带。显式mapper缺失时报未实现，不用旧snapshot/工件或默认均匀化替代。
- 数组组件按已确认的eps_s比例缩放和c_s常数偏移生成建议字段，保留相对活性分布与浓度梯度，颗粒Li前后/差额单列，越界不可应用且不clip。它不修改原生Solution或其他池。
- 主根联合命令：`conda run -n pp python -m pytest -q tests/test_joule_mj1_endpoint_sbi.py tests/test_joule_mj1_endpoint_state.py`，28 passed/0 skipped，含真实上下文/请求类型对接；四新文件py_compile和untracked whitespace检查通过。各owner在Luna/max执行，未stage/commit。
- 未实现/未验证：真实Solution网格字段抽取、投影写回原生IC、同域handoff适配、派生场一致化和DAE求解；没有新的P2D数据、条件后验权重或训练。不能把接口/组件测试描述为完整端点SBI或物理状态校正已完成。

本期收尾：只新增两个库模块和对应两个正式测试，局部规范与根路线/双文档已同步。原有用户修改、运行源码、配置和数据未覆盖；未新建运行目录或一次性CLI，临时跨owner源码依赖已清理，未复制data/model/results。根文档52个本地链接目标及diff检查通过。

## 终点原生状态适配与 MSCC 接续入口（2026-11-10）

- 新增[真实初值适配模块](src/degradation/joule_mj1_endpoint_initial_state.py)：从源Solution的`y_slices`提取正负极活性物质体积分数与`(x,r)`颗粒浓度，调用已确认的eps_s比例缩放/theta常数偏移投影，只写回四个初值，继承电解液、SEI、镀锂、死锂、裂纹和LAM等其余状态；用IDAKLU `calculate_consistent_state`构造t=0原生Solution，并单列颗粒锂前后与差额。
- [终点状态契约](src/degradation/joule_mj1_endpoint_state.py)新增`EndpointCheckpoint`保存/读取、`NativeEndpointContext.from_rpt_checkpoint`（放电前SOC锚点为`None`）；校正状态类型固定为`explicit_endpoint_state_correction`。
- [RPT入口](src/degradation/joule_mj1_rpt.py)新增0.1C满充`on_full_charge_state`保存点与`completed_model_time_s`，anchor门接受显式校正状态；[MSCC引擎](src/degradation/joule_mj1_mscc.py)新增`from_rpt_endpoint`与只做0.5C充到10% SOC的`prepare_from_rpt_endpoint`；[终点编排](src/degradation/joule_mj1_endpoint_initial_state.py)新增RPT200 tail运行与Q–V诊断。
- 组件验证：Task 1 18项、Task 2 25项（含7D回归）、Task 3 23项、Task 4 32项、Task 5 93项（RPT+轨迹）、Task 6 57项（引擎+CLI+环境）、Task 7 85项联合回归，均通过；没有新的P2D积分、训练或posterior数据。
- 复审修复：0.1C满充保存点改写为anchor事件并保留原batch事件；per-batch gate只在anchor批次接受显式校正；校正provenance保留material/positive candidate身份和完整11D/7D身份；终点编排按校正后audit重建handoff颗粒Li并更新电解液/孔隙目标。新增真实粗网格7D DFN构建/离散/IDAKLU一致初值组件测试（需`BETABATTERY_REAL_MODEL_TESTS=1`，不积分时间），实测通过。
- 2026-11-11 实际求解验证：作业47026从RPT100 11D后验均值+100→200区间后验均值7D跑完100圈M和完整RPT200，保存RPT200 0.1C满充checkpoint；作业47030完成eps_s/theta校正、RPT200 tail、0.5C到10% SOC和一圈MSCC，全部completed、无违规。校正颗粒锂合计+1.162e-3 mol，SEI/裂纹/镀锂/死锂差额0；校正Q–V电压RMSE 31.97 mV、容量相对误差1.52%；interval RPT200 RMSE 31.16 mV。可视化在[plots](results/MSCC/endpoint_rpt200_interval_mean/interval/plots/)，详细数值见[运行说明](results/MSCC/endpoint_rpt200_interval_mean/README.md)。
- 2026-11-11 并行开发与 47031：新增[端点条件SBI数据工厂](src/calibration/joule_mj1_endpoint_sbi_dataset.py)（15项测试）和[长跑/多动作入口](src/degradation/joule_mj1_endpoint_continuation.py)（16项测试）；47031 从同一校正checkpoint连续3圈示例动作，3/3 completed、无违规，逐圈时长/电压见[plots](results/MSCC/47031/plots/)。Q–V分解见[qv_diagnostic.md](results/MSCC/endpoint_rpt200_interval_mean/qv_diagnostic.md)，30mV判据保持未通过、未调参。
- 2026-11-11 MSCC审计修复：CLI新增逐圈/分支累计锂账（只记录、不新增阈值）；`from_rpt_endpoint`保留`source_status`/`source_member`/`eleven_d_draw_index`且不伪造缺失字段；补齐真实`prepare()`、cycle identity集成及env物理/边界拒绝测试。MSCC/端点定向123项通过、1跳过，无生产逻辑变更之外的参数/阈值改动。审计提出的study-config额外门禁与AGENTS §1冲突，未采纳。
- 2026-11-11 端点SBI训练通路：47033先验数据集（116 completed，104/12）的`soc_zero_anchor_discharge_capacity_ah`整列为NaN，其余23个原生条件列在该单cell/RPT上零方差。适配器按“整列未定义或零方差则丢弃、部分缺失则拒绝、不填零/不插值/不标准化”处理，输入回到200D Q–V。47035–47037保留为修复前的223D失败诊断；[47039](results/MSCC/endpoint_sbi_train_fixed_47039/README.md)（2000 epochs）train NLL -17.77、validation 30.93，原始样本82%在prior box内且拒绝采样成功，是第一个可采样的端点flow；但104行上明显过拟合，独立检查显示单条0.1C Q–V对11维中7个传输/动力学维无可用签名，故仍不是可辨识11D后验。47041（5000 epochs）train NLL -28.77、validation 63.56，差距从48.7增至92.3，确认瓶颈是数据量而非epoch预算；已决定扩大数据集，47040（1000候选，同checkpoint/7D/协议）已提交，预计约500–600个成功样本；47042（5000 epochs）与47043（2000 epochs）已排队在47040成功后训练同一数据集，事后按validation NLL选择；200D单endpoint输入可接受，但不称跨endpoint条件化。
- 剩余未验证：终点条件11D posterior的正式训练预算（待47040完成后确定）、跨endpoint条件化、误差模型；两次Q–V RMSE均略高于30 mV开发阈值，不能记为逐项通过；单cell/单动作/单区间，无EOL、多动作稳定性或热安全结论。
