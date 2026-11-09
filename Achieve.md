# 完成记录

## 2026-10-24 单批非线性收敛判据提案与独立语义审阅

已形成[planned提案](results/7D/degradation_priors/cell_1_wetted_domain/nominal_rpt_nonlinear_probe/README.md)与[未批准合同](configs/joule_mj1_7d_rpt_nonlinear_probe.json)：只建议主积分nonlinear_convergence_coefficient 0.33→0.9，原35项其他选项、独立IC系数0.0033、容差/网格/物理状态/prior/库存门保留。GPT-6-Luna-Max只读审阅完成并结束；官方wrapper与SUNDIALS数学/API区分主积分修正停止阈值、独立IC控制与LTE测试。0.9是预先指定的探针，无优化/安全资格；作用于整批含首CC，可能改变轨迹和实际精度，不能据现有g/条件数选值或称为修复。

实际核对10输入SHA及39150 manifest中的36项参考选项，派生差异仅1键；真实未批准CLI退出1且未创建输出，未构造模型/solver或提交作业。代码未实现，方法/执行批准均false，新数值预算须在方法批准和入口验证后另行确认。根README/configs规范已标planned；新增合同约4KB及唯一结果README作为提案保留，无新数组/状态/日志或临时目录遗留，完整7D闭环仍未完成。

提案收尾的325个本地Markdown文件目标及diff-check通过；Python未改，不重复历史回归。

## 2026-10-24 39153保存末状态的真实方程审计完成

已单次提交并完成39153：执行源33eef71，CPUcompute/c8/4CPU，00:58:51–00:58:59本地、COMPLETED/0:0、8秒，Requeue0/Restarts0，1h上限。提交前[清单](results/7D/degradation_priors/cell_1_wetted_domain/nominal_rpt_equation_audit_submission.json)落盘核验54源/38输入/12安装源及二进制；首查即终态，无等待轮询。旧预算不复用，新预算现关闭；原授权由33eef71保留，关闭只改execution_approved/budget_consumed。

[终态审计](results/7D/degradation_priors/cell_1_wetted_domain/nominal_rpt_equation_audit/terminal_audit.json)核验原四步重建/step2 REST及输入、185状态metadata通过，152 RHS/33g全部有限，18/18变量可用，0积分/0代数与IC求解/0RPT/0M/0重试。原生行时间与39150吻合，state未修改；gmax1.1463e−11、原缩放33×33 g_z条件数4.5513e6，只描述，不设物理/统计通过门，也不比较g与标量atol。yp未存，完整ODE/DAE残差仍unavailable。

Luna只读复核结果后结束；其后用原有值与注册常量作[纯算术派生](results/7D/degradation_priors/cell_1_wetted_domain/nominal_rpt_equation_audit/interpretation_audit.json)，无新模型评价：plating两指数支逐点重构net误差≤2.17e−19 A/m²，相消比最高19.6但导数正；裂纹面积加权的负极电流分账误差≤4.30e−12。固定其他态，本点局部膜-jtot反馈单变量导数1.0171–1.0181，未见局部折叠；不能推广到完整DAE/失败Newton态。负极应力压缩/开裂率0、ce与SEI厚度为正；R²/D负极4.9–5.5h、正极.378s是量级估计，不是失败归因。

真实关闭CLI退出1、无输出/原产物改写，新增实际关闭预算拒绝回归后23项CLI检查与py_compile通过，未重复未改的联合回归。两日志为空，0.0089仅分配核小时。原equations16.6KB、summary约1KB、manifest约7KB及提交清单保留，终态约4KB/解释5.4KB/索引作为小型科学报告选择入Git，无历史大数组/pickle复制或新临时工具。完整REST1故障尚未修复，下一步调查数值误差控制/完整Newton信息，不盲目改机理或调prior；完整7D目标仍未完成。


派生解释复核修正：实际SEI电阻率沿用11D底座R_f/5nm，为194682.423 Ωm，与五节点模型膜降逐点一致；不是Li2025参考表的200000 Ωm。显式初态厚度使用参考rho的迁移假设，与实际rho是分开输入，不能互换。仅修正解释报告的系数和局部导数（1.0171–1.0181），未改模型/参数/初态，初始planar膜阻约为输入R_f的0.9734倍；不作为IDA根因判断。


本批收尾核查339个本地Markdown文件目标、原始方程/summary/manifest/日志及派生解释SHA、关闭合同和diff-check通过；小型报告/原始静态输出/唯一索引保留，原39150历史与原生大数组未改。所有Luna子任务已完成，当前无活跃求解；下一数值控制或内部Newton诊断尚未授权。

## 2026-10-24 独立静态方程审计预算批准

用户已明确批准f51c0c7独立静态方程审计预算：CPUcompute/4CPU/1h/no-requeue，一次原四步重建/一次保存行审计，0积分/0代数或IC求解/0RPT/0M。配置仅更新execution_approved/execution_authorization；提交前核验分区/模块/本人作业及存储，旧39150预算保持关闭。准备报告保留批准前快照，实际构建/求值尚未执行。

## 2026-10-24 保存状态方程审计入口交付

两个Luna只读方程审计均已结束；[源码报告](results/7D/degradation_priors/cell_1_wetted_domain/nominal_rpt_idaklu_failure_context/equation_source_audit.json)未发现已证实的登记映射缺陷。力学分支一阶连续/固定分母不近零，固扩散入参有sto裁剪；优先待区分SEI膜-jtotal代数块及镀锂双指数/裂纹SEI支路。假设没有成为根因结论，未改变模型、prior或solver。

[新库](src/degradation/joule_mj1_failure_equations.py)、[CLI](scripts/joule_mj1_7d_failure_equations.py)、[未批准合同](configs/joule_mj1_7d_failure_equations.json)及[Slurm](slurm/joule_mj1_7d_failure_equations.sbatch)只提议一次原四步重建/一次保存行审计，0ODE/0代数求解/0IC求解/0RPT/0M；4CPU/1h/no-requeue。原state数量/slice/scale/reference逐项匹配后才评价，输入按同版Simulation及原首CC末时刻构建，不重放源IC、不加载pickle或修/重排rawstate。RHS是动态方程右端，yp缺失则ODE/全DAE残差unavailable；原缩放代数Jacobian不等于IDA完整Newton矩阵，不设物理/统计通过阈值。

先缺模块RED，再GREEN；根复核真实Symbol.evaluate的第三位置参数是y_dot，代理以真实签名替身复现RED后改四处为关键字inputs，避免假接口掩盖错误。4新Python文件py_compile及初始16模块411 passed/5.88s；最后加强loader的包版本/安装源/二进制漂移检查并修正RHS/Jacobian用语后，34项定向passed/3.10s。module avail先核实gnu9/9.3.0及Miniforge/3再写新sbatch，bash -n通过。

[准备核查](results/7D/degradation_priors/cell_1_wetted_domain/nominal_rpt_equation_audit_readiness.json)验证7输入、原50运行源/33物理输入/9包版本/9安装源及二进制；真实未批准CLI退出1，不创输出、不改原产物。没有真实模型构建/求值、solver调用或新作业。新目录仅README，约5KB准备报告放父目录；活跃新模块/CLI/正式回归/合同/sbatch保留，约3.6KB原生语义与6.2KB方程源码报告保留在已有39150目录。公开源码读取仅内存，tempfile门检查目录已清理，pytest缓存按原机制管理，无原始数据/大数组/pickle副本或范围外清理。下一步按根§7请求独立静态重建/求值预算，完整7D闭环仍未完成。


静态入口/合同/正式回归已提交f51c0c7（Refs #15）；本批检查367个本地Markdown文件目标、源码/输入SHA、仅README的新输出目录和diff-check通过，最后2项CLI发布回归通过。未授权执行合同仍false；库13.0KB、CLI12.6KB、两份活跃正式回归共20.4KB、合同3.1KB、sbatch0.95KB均保留，准备报告约5KB与两份小型源码审计保留，没有新数值运行或待清理的大数组副本。

## 2026-10-24 39150证据提交恢复及原生返回语义核验

自动审批服务恢复后按原通道完成0182c31；先前被usage limit阻止的Git写入未曾执行、没有绕过。Slurm复核39150仍为FAILED/1:0/6:10，本人无活跃作业，预算保持关闭。

[约3.6KB语义审计](results/7D/degradation_priors/cell_1_wetted_domain/nominal_rpt_idaklu_failure_context/native_solver_semantics_audit.json)核对官方pybammsolvers0.6.0 tag6134cd9与SUNDIALS API：参考wrapper用IDA_ONE_STEP循环，max_num_steps不是整段REST总循环数；冻结的滑窗守卫为0关闭。Hermite保存成功返回y/yp，负返回未把失败尝试写入历史，不能把末行称为精确失败Newton状态。源码与安装二进制的可重复构建映射未验证；该结论只解释控制/存储语义，不定位物理根因。

未改solver/停止门/参数/原始产物，没有模型构造或新求解；两个Luna只读方程审计尚在进行。完整RPT与7D识别闭环仍未完成。

## 2026-10-23 39150捕获原生失败状态并关闭预算

39150已终态FAILED/1:0、CPUcompute/c10/4CPU、6:10（21:20:00–21:26:10本地）。[终态审计](results/7D/degradation_priors/cell_1_wetted_domain/nominal_rpt_idaklu_failure_context/terminal_audit.json)在关闭配置前核57源/33输入/9安装源及扩展二进制、runtime50源匹配。实际1批/2步，首CC事件完成，REST1 IDA_CONV_FAIL，后续脉冲/Rest2未尝试，无接受native、0整场RPT/0M/0重试；原SolverError/traceback不改写，没有timeValueError。预算关闭只改execution_approved/budget_consumed，原f48f4bb保留；真实关闭CLI拒绝且不写输出/改原产物。

[原始诊断JSON](results/7D/degradation_priors/cell_1_wetted_domain/nominal_rpt_idaklu_failure_context/idaklu_failure_context.json)真实捕获5帧、flag−4、t3021837点、y/yp各559039845元素、y_term空；仅存t尾8及末185状态，全部有限且SHA重算匹配，未拷贝约8.94GB的报告y/yp大数组，该字节数不是实测RSS。末返回t3140.658969463359，距stderr3140.65896946336为2ULP；末样点不是精确失败时刻/状态证明。与39149首CC五数组逐元素完全一致，原IDA错误t/h文本一致，不代表全REST轨迹等价。

Luna只读核验26.4.3 Variable/StateVector/参数处理/离散化源合同后结束：[坐标审计](results/7D/degradation_priors/cell_1_wetted_domain/nominal_rpt_idaklu_failure_context/state_coordinate_audit.json)仅用有资格标量按reference+scale*raw换算25条目/185唯一索引，父子alias不聚合，无mesh/全历史/残差/物理接受。有限端点不排除更早越界；185维REST模型与186维源模型分开，不混用raw索引；phi_s近零坐标不当作vsLi负极电位。另起同一Luna仅静态审查实际方程与2–3条待验证机制路径，不改模型/参数或新求解。

代码未改，新增真实39149/39150关闭预算拒绝回归后，pp py_compile及68项定向检查通过；不重跑未变381项联合检查。原summary/manifest/首CC NPZ/日志本机保留，18.1KB原生有界JSON、8.2KB终态、15.4KB坐标报告/索引选择入Git，无新大数组/原生状态副本或清理。0.411仅分配核小时，CPU/RSS记账不可用。完整RPT与7D识别/后验闭环仍未完成，本轮不盲目调solver或重跑。

## 2026-10-23 独立失败状态观测执行批准

用户已明确批准d81fa95独立失败状态观测预算；只登记execution_approved/execution_authorization，原solver/物理/范围与接受门均不变。提交前复核CPUcompute及模块、存储/本人作业；准备证据保留批准前快照，后续先固化源码和完整输入/安装backend清单，再单次提交，不借任何历史余额。


独立失败状态诊断已单次提交为39150，执行源f48f4bb；[提交清单](results/7D/degradation_priors/cell_1_wetted_domain/nominal_rpt_idaklu_failure_context_submission.json)在sbatch前落盘重读核验57源/33输入/9安装源及求解扩展二进制，接收ID后仅补job/scheduler。首查RUNNING/c10/4CPU、21:20:00本地、24h、Requeue0/Restarts0；runtime50源、批准配置/11输入、git head、effective solver及未重设RNG记录与提交清单一致。Luna只读轮询，依赖冻结，尚无接受或失败状态观测结论。

## 2026-10-23 IDAKLU失败状态观察代码交付

IDAKLU原生失败状态诊断代码已交付：[读取器](src/degradation/joule_mj1_idaklu_diagnostic.py)锁定实际26.4.3方法代码对象，异常后最多48帧、t尾8值、末态512值、64变量切片，只接收原生ndarray，不求值符号、不保留frame/native引用。基础及派生forward默认关闭，只有新purpose显式启用；原异常/失败相位优先，诊断或摘要文件发布故障不改变原forward失败记录。raw scaled值及原生返回样点均保留资格说明，不冒充物理验收/精确失败时刻，不用on_failure=warn。

[独立合同](configs/joule_mj1_7d_rpt_idaklu_failure_context.json)与[输出索引](results/7D/degradation_priors/cell_1_wetted_domain/nominal_rpt_idaklu_failure_context/README.md)复用原CLI/Slurm，绑定39149终态/summary及39065接受源，执行false，最多同一1批4步/0整场RPT/0M。先复现缺模块/缺注册purpose/派生构造拒绝RED，再GREEN；根完成8文件py_compile和14模块381 passed/6.06s，代理完成后已结束。[准备审计](results/7D/degradation_priors/cell_1_wetted_domain/nominal_rpt_idaklu_failure_context_readiness.json)核验11输入SHA、实际pp空构造36默认options、默认关闭/未批准CLI早拒及旧预算关闭，无反序列化、模型构造、新求解或Slurm。

新增读取器约11.4KB、正式回归约10.7KB、合同约5.8KB作为活跃入口保留；约8.3KB准备报告置父目录，新输出仅README。tempfile门核验目录已删除，pytest缓存按原机制管理，没有新永久调试工具、raw/native/数组副本或范围外清理。下一步依根§7请求独立失败状态观测预算，批准前不求解；实际REST1状态及物理根因仍未知，完整RPT、7D统计/训练合同、posterior和后验P2D闭环仍未完成。


诊断代码/合同/正式回归已提交d81fa95（Refs #15）。本批核验325个本地Markdown文件目标、新准备报告源/输入SHA及39149保留产物SHA、既有Slurm bash语法和diff-check通过；未重复未改的回归，没有新求解或待清理的永久调试工具。

## 2026-10-23 IDAKLU独立对照39149终态失败

39149终态核验：FAILED/1:0、CPUcompute/c10/4CPU、6:14、21:00:45本地结束；1批/2步尝试，首CC命名电压事件完成，REST1 step2/4报IDA_CONV_FAIL，后续脉冲/Rest2未尝试。stderr原始t3140.65896946336/h2.70493375774639e−70，未触发时间ValueError；这证明单换IDAKLU未通过该候选/批次，不证明物理根因或所有算法不可行。原summary完整traceback和5个798点首CC数组保留，无失败REST1 t/y、无接受native，不到最终物理/库存门。

[终态审计](results/7D/degradation_priors/cell_1_wetted_domain/nominal_rpt_solver_comparison/terminal_audit.json)在关闭配置前核验55源/31输入/9安装源/扩展二进制和runtime49源，5数组形状/有限值/严格时间及所有文件SHA；预算关闭只改approved/budget_consumed，原批准30f55b2保留。真实关闭CLI退出1且无输出/原产物改写；未用步骤不可复用，无重试或新求解。TotalCPU/RSS不可用，0.416仅分配核小时。Luna终态独立核实后结束；新Luna仅静态审计原IDAKLU异常时的raw sol可观察性，不改代码或执行数值。

预算关闭后原测试fixture因直接读取历史消耗字段先RED（1 failed），将合成fixture显式重置授权/消耗字段并新增真实关闭预算拒绝回归后，pp py_compile及58项定向检查通过。生产求解代码/默认options/prior/状态/物理门不改；约24KB原NPZ、17.6KB summary、24.2KB manifest与日志保留本机，约7KB终态审计和索引保留。完整7D闭环仍未完成，下一步不盲目收紧容差，先核实失败状态证据缺口。

## 2026-10-23 IDAKLU独立单批执行授权

用户现已明确批准独立IDAKLU单批对照预算；配置仅更新execution_approved/execution_authorization，其余物理/solver默认选项/范围与已验证b59b5ae不变。实时CPUcompute up、六节点idle，gnu9/9.3.0及Miniforge/3可用，本人squeue为空、home余约21TB。准备证据保留批准前快照，不重标为本次数值结果；将先固化授权源码和完整源/输入/安装backend清单，再单次提交，不复用任何关闭预算。


独立IDAKLU单批作业已单次提交为39149，执行源码30f55b2；[提交清单](results/7D/degradation_priors/cell_1_wetted_domain/nominal_rpt_solver_comparison_submission.json)在sbatch前落盘重读核验55源/31输入/9安装源码及pybammsolvers二进制，随后仅补job/scheduler。首查RUNNING/c10/4CPU、20:54:31本地启动、24h、Requeue0/Restarts0；尚无数值接受结论，Luna已接手只读轮询，运行依赖冻结。


39149运行manifest的49源、批准配置/9输入、git head30f55b2、实际effective solver及未重设NumPy RNG记录已与提交前清单核对；早期只读summary为REST1 step2/4、1批/2步尝试、0整场RPT/0M，无最终异常或接受结论。

## 2026-10-23 IDAKLU单批对照代码与无求解核验

**状态：experimental；方法/代码交付，数值执行未批准。** [原CLI](scripts/joule_mj1_7d_rpt_diagnostic.py)新增IDAKLU purpose，复用现有Slurm；[独立合同](configs/joule_mj1_7d_rpt_solver_comparison.json)绑定39065接受batch0、39147终态/微小窗口证据及同一base/prior/方法。只提议batch1一次最多4步、0整场RPT/0M；execution_approved=false，不复用旧余额。保留原11D/7D/隐态/网格/库存门，容差直接读取绑定base的1e−7/1e−12，算法/一致初值/采样差异在manifest明确记录。

实现先以真实base复现参考字段不兼容RED，再移除重复科学常量并GREEN；默认36项options由JSON冻结、实际空构造比较，不传Casadi减步5。版本漂移在输入读取前、options漂移在checkpoint/候选/输出前拒绝；通用Solution时间观察保留，safe窗口帧标不适用。单批即便接受也不放行M，不等于完整RPT或7D识别。

pp环境py_compile与354项相关回归通过；最后替换机器专属mock路径为临时fixture后，受影响57项再次通过。[准备审计](results/7D/degradation_priors/cell_1_wetted_domain/nominal_rpt_solver_comparison_readiness.json)核验9输入SHA、实际26.4.3/0.6.0空构造的36项默认options及root参数；实际未批准CLI退出1、不创建输出，旧预算拒绝复用。未反序列化、构造模型或执行任何积分/一致初值求解，真实IDAKLU交接/积分/物理接受仍未验证。

[新目录](results/7D/degradation_priors/cell_1_wetted_domain/nominal_rpt_solver_comparison/README.md)只保留README，准备JSON存父目录；正式代码/配置/回归保留，测试临时文件自动清理，原raw/native/数组/日志未动。Luna完成后已结束，当前无新数值作业；下一执行门按根§7单独确认，完整7D目标保持未完成。


本批收尾核验298个本地Markdown文件目标、准备JSON/源与输入SHA、现有Slurm bash语法及diff-check通过。代码/合同/正式回归已提交b59b5ae（Refs #15）；准备报告约6.8KB、合同5.3KB、新目录README2.2KB均保留，无大数组/原生状态复制或新求解。

## 2026-10-23 39147操作员终止与预算关闭

**状态：CANCELLED／operator_stop；方法开发阻塞已解除，新求解未批准。** 用户明确批准后，根在RUNNING/04:41:08核查后单次scancel；独立Slurm核验04:41:15、20:30:33集群本地、主0:0／batch0:15、Requeue0/Restarts0。原summary保留取消前rpt_batch_running/REST1开始，未构造SolverError或接受态。

[终态审计](results/7D/degradation_priors/cell_1_wetted_domain/nominal_rpt_failure_context/terminal_audit.json)核验54源/29输入/7安装源和runtime49源对应，1批/0整场RPT/0M、无native/trajectory。原配置关闭只改两字段，执行时合同由d71ab03恢复，未用预算不可复用；18.75分配核小时，实际CPU/RSS不可用。raw/原始快照/manifest/日志继续保留，仅小型审计入Git。

原轮询Luna已结束，新Luna开始有界IDAKLU入口开发，复用现有CLI/Slurm，保留科学值和接受门；仅获方法/代码批准，未启动任何新数值运行。

## 2026-10-23 后续方法开发等待决策

**状态：目标登记blocked；39147原授权诊断继续运行。** 停止规则/IDAKLU方法确认自95f0b4a交付后已连续至少三轮未获答复，取证、空接口审计及独立代码交付均已完成。依据根§7，后续方法实现等待明确选择；完整7D目标未验收，未新增solver实现或数值预算。

最新Luna权威查询为39147 RUNNING/04:06:46、REST1 step2/4、无时间异常。未取消/暂停该job、未关闭其有效预算，源和输入保持冻结，Luna继续只读监控。用户答复或实际终态变化后，按对应授权/状态处理；本轮仅有双文档决策门记录，无新测试、临时产物或科学输入变更。

## 2026-10-23 39147运行中的微小窗口上限证据

**状态：仍RUNNING；获得只读数值行为证据，未获得整步/物理接受。** [运行诊断](results/7D/degradation_priors/cell_1_wetted_domain/nominal_rpt_failure_context/runtime_diagnostic.json)记录两次非阻塞操作员栈快照，276.44秒墙钟仅增加5.525e−9模型秒；两次safe循环dt=dt_max=6.821e−11秒（正值150ULP），count0、solvedTrue，模型目标时刻尚差1559.09秒。源码的本次局部cap只减不增；约2.286e13的剩余量/cap比值不作为墙钟预测。原ValueError/on-error回调未触发，未称其失败或零步长。

原代理会话丢失后先核原job存活再恢复Luna。39147.0–.3四个原分配内只读step均COMPLETED/0（各0–1秒），无模型导入、求解、暂停目标、信号或数值变更；1秒CPU/I/O样本只证明该样本在计算。非原子栈的原文件约114KB留本机，小型含SHA报告入Git。临时8MB py-spy工具未装入pp，确认所有权/依赖后逐项删除，来源及SHA保留；54源/29输入不变，未知scratch和旧native/raw/数组未动。最新3:52:10仍RUNNING/REST1，预算未关闭。停止当前job及IDAKLU方法开发尚需确认，未新增数值预算或后验。

## 2026-10-23 运行配置说明与IDAKLU接口核验

[只读审计](results/7D/degradation_priors/cell_1_wetted_domain/solver_interface_audit.json)确认pp26.4.3/pybammsolvers0.6.0扩展可加载、空IDAKLU对象可按绑定容差构造，未建立模型/Simulation、未setup/create_integrator/求解。当前forward接口没有静态Casadi限制，但模型可运行性、跨solver状态交接、不同输出采样下的验证等价均未验证。更换算法仍需独立科学确认和预算。

39147实际绑定plating_scale_0p00001：rtol=1e−7/atol=1e−12，网格5/3/5/10/10；已核d71提交字节、配置SHA、提交/运行manifest与执行源码读取路径一致。根先前接口说明误用了另一pilot的1e−3，已更正；实际源和配置未变。此为说明/接口证据，未新增数值运行；最新21:22仍RUNNING/REST1，不判失败或接受。

## 2026-10-23 独立异常上下文诊断执行授权

用户已明确批准固定1批/最多4步、0整场RPT/0M的独立上下文诊断，合同登记本次authorization。原科学设置/接受门与原异常保留，CPUcompute/4CPU/24h、no-requeue、无重试/补抽/时间修复/训练；39065/39146预算继续关闭。实时模块、分区、本人作业/共享home核验通过；方法/代码通过不等于本次数值通过。

已单次提交为39147，执行源d71ab03；首查RUNNING/c10/4CPU、24h、Requeue=0/Restarts=0，集群本地15:49:18启动。[54源/29输入/7安装源码提交前快照](results/7D/degradation_priors/cell_1_wetted_domain/nominal_rpt_failure_context_submission.json)落盘重读核验通过，随后只绑定job/scheduler。runtime来源/config/前一诊断SHA/head一致，NumPy状态记录但未重设。Luna约58秒看到REST1 step2/4开始，尚无时间异常/物理接受，源码与输入冻结；这不是完整RPT或7D闭环通过。

## 2026-10-23 异常调用上下文观察与下一独立提案

**状态：代码/无求解核验完成；新数值预算未批准。** [时间观察器](src/degradation/joule_mj1_time_diagnostic.py)在原ValueError后捕获至多48层注册调用帧中的safe窗口和Solution拼接两侧有界元数据，保留原异常/descriptor恢复，不留frame/native引用，不修时间。原safe循环配数组替身integrator与真实Solution.__add__检查可复现可能的零进展路径并读取真正调用栈；这不提供39146实际dt或物理根因。

- 指定pp26.4.3环境13模块 **322 passed，6.19s**，时间诊断17项、CLI25项、编排22项；6个修改Python文件语法、Slurm bash语法、严格JSON/帧释放/二级异常及9真实输入SHA核验通过。未执行数值integrator、Simulation.solve、ODE/DAE/代数求解或训练。
- [独立合同](configs/joule_mj1_7d_rpt_failure_context.json)与[准备报告](results/7D/degradation_priors/cell_1_wetted_domain/nominal_rpt_failure_context_readiness.json)复用现有CLI/Slurm：仍从同一39065接受态调用batch1最多一次/4步，0整场RPT/0M，科学设置和门不变。只在原异常后补上下文，CPUcompute/4CPU/24h、no-requeue，无重试/补抽/修时间/训练；execution_approved=false，39065/39146预算保持关闭。
- 新[输出目录](results/7D/degradation_priors/cell_1_wetted_domain/nominal_rpt_failure_context/README.md)只有README；约5.6KB准备报告在父级，不会误触运行目录覆盖门。正式代码/回归/合同与小型证据保留，历史raw/native/数组/日志未改，无临时CLI/检出遗留，常规解释器缓存保留，所有Luna任务已结束。完整RPT与7D posterior仍未完成。

## 2026-10-23 同候选M/RPT外层编排组件

**状态：experimental；无求解组件完成，未进行实际全轨迹或7D识别。** [入口](src/degradation/joule_mj1_trajectory.py)与[正式测试](tests/test_joule_mj1_trajectory.py)复用既有物理生产者，在同一固定候选下贯通RPT100尾段→M101–200→RPT200，逐区间直到M500/RPT500，拒绝M501。状态、Boundary/Handoff、机械LAM及provenance逐步传递，首次失败即停；事件/物理/有限库存报告和完整RPT身份门保持，回调异常也不返回原生续接态。

pp26.4.3环境协调器22项、含相关组件99项检查及AST/py_compile通过，所有新编排检查使用严格替身/solve抛错保护；没有新增数值调用。中途base26.6.2误解释器版本门失败经实际路径核查后更正，不是pp回归。仅新增两份源/正式测试文件和必要文档，常规缓存保留，无新数组/模型/CLI/预算。库不授权求解、不定义likelihood或恢复完整RPT中途作业；39146失败不因该组件通过而被改称闭环成功。

## 2026-10-23 独立单批诊断39146终态

**状态：FAILED/1:0，预算关闭；已定位时间拼接失败相位，尚未确定物理根因。** CPUcompute/c10/4CPU，13:13（14:59:49–15:13:02集群本地），Requeue=0/Restarts=0，约0.8811分配核小时；实际CPU/RSS记账不可用。

- [终态审计](results/7D/degradation_priors/cell_1_wetted_domain/nominal_rpt_diagnostic/terminal_audit.json)：实际1批/0整场RPT/0M，REST1 step2为未结束start定位的活动步骤，pulse/REST2未尝试。0个可验证命名事件/接受batch/原生续接态，22B NPZ为空；未把CC callback返回补记为事件接受。
- 1610段全finite，段1608→1609各单点同为3125.4691017031005s（hex0x1.86af02e1932a1p+11），差0；原ValueError来自Casadi追加Solution的严格跨段时间检查。完整traceback/57行stderr与精确时间观察保留。外层dt和失败state未采集，非线性/物理原因仍缺证据，不能反写39065的未知活动相位。
- 52源/27输入/5安装源码、runtime48源对应项、summary/time观察一致性、精确值/hex、空数组/无native核验通过，无新增ODE/DAE。配置关闭只改两个授权/预算字段；原批准合同由775521d恢复，CLI拒绝且不生成输出、翻批准true仍拒绝耗尽预算的检查通过。
- 原summary15921B、manifest19267B、时间事件2980B及日志本机保留，小型终态审计/索引入Git，无临时科学数组或状态副本。Luna轮询已结束，下一步无求解源码溯源及最小跨M/RPT编排开发；无重试、时间修复、训练或posterior。

## 2026-10-23 独立单批诊断执行授权

用户已明确批准本次固定1批/最多4步、0整场RPT/0M独立诊断，配置authorization已登记，授权阻塞解除。原科学设置与库存门保持，CPUcompute/4CPU/24h、no-requeue、无重试/补抽/时间修复/训练；39065预算保持关闭。实时模块/分区/共享home检查通过，批准不等于数值通过。

独立诊断已单次提交为39146，执行源775521d；首查RUNNING/c10/4CPU、24h、Requeue=0/Restarts=0，集群本地14:59:49启动。[52源/27输入/5安装源码提交前快照](results/7D/degradation_priors/cell_1_wetted_domain/nominal_rpt_diagnostic_submission.json)实际落盘重读通过，提交后仅补job/scheduler信息。Luna只读轮询中，未新增重试、求解结果或后验结论；源及输入冻结。

## 2026-10-23 RPT时间顺序诊断：主树交付与准备核对

**状态：代码已集成，无求解验证通过；新数值预算未批准。** 9522b82与bc98164已合入`codex/7d-degradation-parameters`，均关联Refs #15，仅本地提交。

- [步骤诊断](src/degradation/joule_mj1_7d_forward.py)、[时间校验观察器](src/degradation/joule_mj1_time_diagnostic.py)、[单批CLI](scripts/joule_mj1_7d_rpt_diagnostic.py)及[独立合同](configs/joule_mj1_7d_rpt_diagnostic.json)交付。保留原异常/时间数组；step-end不代表事件或物理接受，无法回推39065未记录相位。
- 主工作区12模块 **288 passed，44.65s**；此前隔离验证288 passed/68.15s，所需临时summary副本与symlink均已删除。8代码/合同SHA一致、7真实输入SHA、186维有限原生状态及原失败批次handoff/计划核验见[准备报告](results/7D/degradation_priors/cell_1_wetted_domain/nominal_rpt_diagnostic_readiness.json)。真实PyBaMM callback无求解接口、AST、Slurm bash语法、未批准CLI拒绝且无输出、diff-check通过。额外ODE/DAE与新数值作业均为0。
- 提案仅重载39065已接受batch0后调用batch1一次/4步，0整场RPT/0M，保持原solver/隐态/prior/网格/库存门；不修时间、不重设随机状态、不重试/训练。`execution_approved=false`，尚未提交作业，旧预算不复用。
- Git自动审批服务此前usage limit造成的中断已通过原正常审批路径恢复，没有绕过检查。自有隔离worktree在干净提交/集成及缓存清单核查后移除，`codex/rpt-step-progress`分支保留；正式测试与小型证据保留，历史raw/native/数组/日志及未知检出未改。完整两mode RPT和7D识别仍未完成。

后续连续阻塞核查：独立单批预算确认尚未答复，合同仍false、诊断目录仅README，实时squeue无活动作业；39065关闭预算不可复用。集成交付及其后两轮均未解除同一门，按目标规则登记blocked，等待已发出的明确授权；不标记完整7D目标完成，无新增求解或测试。

## 2026-10-23 名义RPT独立验证39065终态

**状态：FAILED；预算已关闭，完整名义RPT与7D闭环未通过。** 主作业/ batch exit1:0，CPUcompute/c4，73:06（2026-10-23 09:02:28–10:15:34 cluster local），Requeue=0、Restarts=0。

- 实际1次RPT协议/2批尝试，batch0的0.1C放电2/2事件及原库存门接受；batch1的0.5C四步批次失败，M0，无重试/替补。余18批/1M不可复用，当前合同execution_approved=false、budget_consumed已记账；原批准合同由144df58保存，关闭只改变这两个字段。
- 原始异常为Solution的all_ts跨segment严格递增检查ValueError，完整traceback落在CasadiSolver._integrate_single的Solution追加。failed_active_phase/solver_error_event均未知，四个计划步骤缺失solution，不能据第一条缺失记录判定实际失败步骤或精确时间根因。
- [终态审计](results/7D/degradation_priors/cell_1_wetted_domain/nominal_rpt_pilot/terminal_audit.json)7702B保存源码/输入/后端校验、完整traceback与产物SHA；10数组/550时间点的有限值、形状、严格时序和端点通过，186维原生状态经最终summary绑定loader重载，单批状态拒绝M101。完整stdout/stderr已读，59行stderr保留数值告警；两个只读srun诊断步骤不计为RPT/M或新作业。
- 已接受的0.1C容量实际进入比较器：源3.19471Ah、模型3.184723919Ah，模型减源−0.009986081Ah；仅是RPT100条件锚点描述，未来循环/RPT容量/R覆盖均0，likelihood/真值/判定仍false。无额外DFN/DAE或训练。
- 原生状态8004851B、summary107842B、轨迹12799B和原日志均保留本机；只提交小型报告/索引，不清理失败或历史数据。下一步补活动步骤和违规时间向量的纯观察诊断，再拟独立数值预算；不重用旧次数。

隔离分支codex/rpt-step-progress已开发步骤callback与普通ValueError活动相位定位，主工作区在39065运行期间未改科学源；该开发不能追溯补出旧运行缺失的相位。组合验证257项通过，一个旧response测试依赖未纳入Git的旧summary而在隔离环境失败，临时链接触发路径边界拒绝并已删除，待主树真实输入补验；未伪称全部通过或新增求解。

## 2026-10-23 名义RPT独立授权、提交与运行前缀

用户已明确批准7e0f256准备的独立预算：固定draw942/7D众数/原隐态，一次RPT100尾段至多20批/74步，完整成功后一次M101/6步，CPUcompute/4CPU/24h，原prior、solver/减步5、网格及库存门不变，首次失败停止，不重试/替补、不M102/RPT200/训练。配置只变更execution_approved与authorization；原未批准合同和开发审计保持Git历史快照，历史预算不复用。

[Slurm入口](slurm/joule_mj1_7d_rpt_pilot.sbatch)已按实时可用模块gnu9/9.3.0、Miniforge/3准备，bash语法通过；[入口正式测试](tests/test_joule_mj1_7d_rpt_pilot.py)改用独立未批准fixture，16项通过（3.34s），不依赖当前真实授权状态。输出[运行索引](results/7D/degradation_priors/cell_1_wetted_domain/nominal_rpt_pilot/README.md)已建立；此项只登记授权/运行准备，不是数值通过结论。

单次提交已执行为Slurm39065，source144df58，实时确认RUNNING/CPUcompute/c4、4CPU/24h；Requeue=0、核验Restarts=0。[提交前快照](results/7D/degradation_priors/cell_1_wetted_domain/nominal_rpt_submission.json)保存48源/20输入/4后端/版本，源码输入保持冻结，Luna只读轮询；当前没有终态或完整RPT通过结论。

独立Luna只读审阅确认成功产物可进入显式名义电压/局部比较，不需要补缺测或升级source_matched；没有实际求解验收或7D似然证据。轮询至elapsed5:19仍RUNNING，但尚无summary/运行manifest，stdout/stderr为0 bytes；远端Python PID尚未核实，原因未定。保留同一作业和预算，不因启动观察等待而重提；本阶段仍有活动轮询，非目标完成。

后续取得真实首批证据：39065在elapsed12:13已发布RPT100 batch0接受记录，0.1C放电2/2事件，容量3.184723918983706Ah，全锂余额−1.3405665466592609e−12mol。runtime HEAD=cdb43c9与提交前144df58的46源/config SHA一致，针对48冻结源的Git diff为空，差异仅文档/提交证据。根经共享loader显式batch_index=0、SHA绑定summary/manifest独立重载8004851字节原生末态（SHA422827c827e996ea6b6361a81039c0377430e56591afcb69f3b88342ac912843），186×1全有限；单批full_rpt=false/nextM=None，M101来源门实际拒绝，未调用ODE/DAE。该前缀保存/重载已核实，不代表整场RPT完成。

Luna在elapsed22:36仍确认同一job RUNNING/c4，首个0.5C四步批次未终态、M尝试0。sstat一次只读查询无可用资源指标；内部mxstep/Newton告警仍保留，不能当作终态失败。未取消、重提或改变科学输入；完整RPT、M101与7D posterior仍未验收，继续由原代理监控。

后续Luna只读数值审阅核对了安装版26.4.3的时间平移与减步循环：日志t/h为积分窗口内部值，不能直接解释为协议绝对时间或无进度证明；外层减步上限5不定义IDAS hmin。当前归因仍缺终态完整traceback/活动实验步，不能凭静态推进下限风险修solver。一次20秒上限的SSH只读ps查询超时，未取得PID，未启动额外Slurm步骤或求解；原job在elapsed26:18仍被实际核实RUNNING。该审阅无测试/DFN调用，完成已结束。

后续为取得有效进程证据，根在同一分配内执行39065.0只读ps及39065.1纯stdlib /proc采样，各2秒COMPLETED/0，未增加Slurm作业或数值调用。Python907839在1.0013346秒样本内CPU增加1.0秒、两端R态、读写计数增量0，证明该样本在计算，不能推断整场全局时间或最终CPU成本；主job在elapsed43:42仍RUNNING。小型[运行诊断](results/7D/degradation_priors/cell_1_wetted_domain/nominal_rpt_pilot/runtime_diagnostic.json)作为必要证据保留，未生成临时脚本或修改运行源；完整批次仍待终态，不判失败或重提。

## 2026-10-23 名义电压代理RPT：方法批准后的代码交付

**状态：experimental；本阶段代码/组件验证完成，实际新协议求解与7D识别未完成。** 用户已批准方法和代码开发，不授权新求解或训练。对应Issue #15保持开放，本轮未向GitHub写入。

| 交付 | 入口与语义 |
| --- | --- |
| Fresh34点电压读取 | [joule_mj1_ageing_observation.py](src/degradation/joule_mj1_ageing_observation.py)：只读SHA核验的F_1.csv首行，两倍率各17点；不是已核实的采集端截止事件 |
| 两mode有序计划 | [joule_mj1_protocol.py](src/degradation/joule_mj1_protocol.py)：完整RPT38批/144步；RPT100条件尾段20批/74步，前缀未模拟显式标注 |
| 时长/状态/库存与完整完成门 | [joule_mj1_7d_forward.py](src/degradation/joule_mj1_7d_forward.py)、[耦合入口](src/degradation/joule_mj1_wetted_domain_forward.py)与[完整编排](src/degradation/joule_mj1_rpt.py)：REST/2C脉冲须满足时长与电流；每批原物理/库存门，失败停止；0.1C容量观测单列，两mode完成后才放行下一M，RPT500无M501 |
| 响应/观测与检查点 | [比较器](src/degradation/joule_mj1_7d_comparison.py)保留源SOC/模型SOC响应，R仅描述性比较；[检查点](src/degradation/joule_mj1_checkpoint.py)可显式选择batch_index，单批不能证明整场完成。整场→M现由同一进程完成，整场跨作业重启尚未验收 |
| 方法与独立预算门 | [已批准方法](configs/internal/joule_mj1_rpt_protocol.json)、[未批准预算](configs/joule_mj1_7d_rpt_pilot.json)、[薄CLI](scripts/joule_mj1_7d_rpt_pilot.py)：同一候选最多20批/74步RPT100尾段＋一次M101，4CPU/24h，首次失败停止，不重试/补抽，不M102/RPT200/训练；未提交Slurm |

### 本次实际验证

- 10个相关测试模块 **244 passed，4.40s**；覆盖真实源读取、计划、步骤构造、事件/库存/序列拒绝、部分观测对齐、JSON发布、checkpoint选择及CLI授权/预算/资源/输入SHA/重复输出/失败停止，包含已有response与cycle_diagnostic入口回归。16个新增/修改Python文件语法解析通过；涉及的新入口亦通过py_compile。
- draw942的真实参数构建与初态表达式核对在`Simulation.solve`强制抛错保护下完成，无ODE/代数求解：液相Li为0.0049945680000000004 mol、可达孔体积4.1621307606714355e−6 m³，满足原容限。该检查不证明实际RPT收敛或长期守恒。
- PyBaMM26.4.3真实接口无求解检查构造了RPT100尾段与完整RPT200共218个Step及对应Experiment，显式时长和事件接口均符合预期；仍未实际运行这218步。
- 完整编排替身记录已进入真实比较API与M来源校验；源/模型SOC可以不同，模型10s电阻不升级为已核实的源样点口径。source_matched、controller_stop_event_verified、source_sample_time_alignment_verified继续false。
- [开发审计](results/7D/degradation_priors/cell_1_pulse_probe/nominal_rpt_development_audit.json)保存Fresh SHA、计划数、当前实现/合同SHA、初态数值和未验证项；[结果索引](results/7D/degradation_priors/cell_1_pulse_probe/README.md)已更新方法批准状态，7277c0c的原未批准提案及所有历史作业证据保留。

新增文件均为活跃模块/薄CLI/合同/正式测试及小型审计，沿用既有目录，无临时图、源数据副本、权重或新数值结果；未清除历史raw/native/log。下一门为上述独立数值预算的明确授权，方法批准不代替算力批准。完整7D posterior、观测误差/统计训练合同与后续生命周期验证仍待完成。

收尾核查：8份修改Markdown中的276个本地文件链接均存在（按规范跳过本机`.superpowers/`指针）；4份本轮JSON可解析，开发审计绑定的10个实现/合同SHA全部一致，`git diff --check`通过。正式测试和约4KB审计保留；未产生需要清理的一次性图、脚本或数值输出。

## 任务：使 BetaBattery 项目文档符合全局 AGENTS.md

**状态：** 已完成。

**范围：** 仅修改文档。交付物包括根目录 `README.md`、`AGENTS.md`、本任务记录，以及经确认存在断链的保留历史 Markdown。科学选择、代码、配置和实验数据不在范围内。

### 交付内容

- 修正 README 中过时的交接说明；旧文称 50,000 次模拟和训练尚未开始。当前概览总结了已完成的全曲线闭环，并将逐作业记录链接至结果索引，同时保留了不能据此验收模型的限制。
- 在根 README 和 AGENTS 中添加“文档 / 用途 / 链接”索引，指向当前项目/结果规范和配对任务记录。
- 在根 AGENTS §6.5 登记 2026-10-14 结果清理；被删除路径、数量、字节数、保留证据和旧 Stage B–F 输出依赖情况详列于本文件。
- 修正保留的 VITO 收尾记录：说明其引用的历史 OCP 报告未保留，不再链接至不存在的文件。

### 初次调整的验证

- 初次文档调整时检查了 scratch 快照之外的项目 Markdown 链接，并运行 `git diff --check`。
- 因修改仅涉及文档，未运行测试。
- VITO 收尾文件是保留的历史说明；未修改结果数据。

## 从根 AGENTS.md 移出的项目历史记录

### 2026-10-13 Joule 实现退役记录

- **第一轮，提交 `e4375ad`：** 通过检查测试套件之外的消费者，退役了 6 个校准/Oxford 模块及其 6 个测试（21 项测试）。
- **第二轮，提交 `dd8e952`：** 删除了 203 个受跟踪文件：46 个 scripts、14 个 Slurm 文件、74 个 `src/` 文件和 69 个测试。删除的 `src/` 文件包括校准模块（17）、退化模块（20）、数据摄取模块（11）、RL（6）、RUL 预测模块（4）、转移模型（4）、控制/评估/生命周期/孪生模块（各 3），以及包级 AGENTS 文件和 `__init__.py`。69 个测试覆盖旧 MJ1 识别（16）、VITO（14）、旧闭环行为（37），另含 `conftest.py` 和 VITO fixture。
- **按用户要求恢复：** 恢复了 `src/rl/` 和 `src/degradation/` 中的 26 个文件，随后恢复 20 个传递依赖：`src/lifecycle/{contracts,__init__,AGENTS.md}`、`src/control/{safety,__init__,AGENTS.md}`、`src/twin/{posterior,__init__,AGENTS.md}`、`src/transition_model/{model,deep_ensemble,__init__,AGENTS.md}`、`src/rul_prediction/{features,models,__init__,AGENTS.md}`、`src/data_ingestion/{mj1_ocp_source_audit.py,__init__.py}` 和 `scripts/plot_rl_training_curves.py`；导入冒烟检查发现 `vito_manifest` 的旧导出后，又恢复了一个仅依赖 Python 标准库的数据摄取依赖。恢复的 47 个文件属于未验证的 Stage B–F 脚手架，没有回归测试或 Joule 证据。恢复的源模块导入冒烟检查通过；剩余导入断链仅在 `scratch/` 隔离目录中。
- **净删除：** 162 个受跟踪文件，以及未跟踪的 `data/experimental_summary_sample.csv` 和 `data/experimental_traces_sample.csv`。两个 CSV 是虚构的加噪示例，不含实测电芯数据，也无法从 Git 恢复。退役生产者包括旧校准/VITO 摄取、`src/evaluation/`、46 个 scripts、14 个 Slurm 文件、69 个测试，以及以下 6 个数据处理脚本：`data/VITO_MJ1/process_vito_4tu.py`、`data/Oxford_Kokam/download_oxford_kokam.py`、`data/LG_M50T/{download,process}_lg_m50.py`、`data/Pouches/process_pouches.py` 和 `data/XJTU/process_xjtu.py`。raw 数据及 `data/LG_MJ1/process_lg_mj1.py` 均保留。
- **恢复方式：** 第二轮前的状态对应提交 `e4375ad`；可用 `git checkout e4375ad -- <path group>` 恢复受跟踪路径，必要时手动重建包级 `__init__.py`。独立配置清理删除的 3 个 JSON 配置和 2 个非主线 cell spec 记录于 `configs/AGENTS.md` §3.4。第二轮删除后及骨架恢复后的历史测试套件均为 265 项通过；这是历史记录，不代表本次文档调整运行过测试。

### 2026-10-14 结果清理

用户选定范围并完成只读清单后，删除了以下 7 个旧 Stage B–F/Pouches 结果根目录；这些目录内无 Git 跟踪文件或符号链接。

| 删除路径 | 文件数 | 字节数 | 用途 |
| --- | ---: | ---: | --- |
| `results/evaluation/` | 7 | 6,279,845 | 旧评估图表和报告 |
| `results/rl_training/` | 6 | 4,104,187 | 旧 RL 训练输出 |
| `results/rul_prediction/` | 4 | 12,722,438 | 旧 RUL 输出 |
| `results/sbi_Pouches/` | 1,951 | 35,395,826 | 非主线 Pouches SBI 输出 |
| `results/surrogate_calibration/` | 10 | 1,745,846 | 旧 surrogate 校准输出 |
| `results/transition_data/` | 30 | 399,819,037 | 旧转移数据集 |
| `results/transition_model/` | 5 | 3,813,484 | 旧转移模型输出 |

合计删除 2,013 个文件、463,880,663 字节。完整 `results/11D/` 均予保留，包括 149,848 个模拟 shards、合并训练集、权重及全部评估/闭环证据。`results/7D/source_audit/`、`results/legacy/vito_mj1/`、`results/11D/legacy_sbi_lg_mj1/`、`results/7D/degradation_calibration/`、`results/7D/degradation_priors/` 和根目录 OCP 检查文本也予保留。旧 Stage B–F 骨架中仍有部分默认输出路径指向已删除结果；今后使用前须重新生成对应输入/输出。

## 后续任务：使根 AGENTS.md 和 README.md 的职责符合全局要求

**状态：** 已完成。

根 AGENT 现在包含项目合同和开发/HPC 规则，不再逐作业记载运行时间线。README 现在包含项目概览、实施状态、目录结构、环境/用法和结构化文档链接。退役和清理历史保存在本文件，运行细节保存在结果索引。

### 后续交付

- 调整根 `AGENTS.md` §1 和 §3.3，保留项目边界与长期有效约束，移出详细作业时间线；将删除/恢复历史收敛为当前实现状态并链接至本记录。
- 将根 README 中重复的参数表和长篇运行过程改为项目概览、分类状态表、实际顶层目录图、环境/用法示例以及“文档 / 用途 / 链接”索引。科学数值和详细运行指标留在项目合同及 SBI 结果索引。
- 更正退役清单：`process_oxford_kokam.py` 不属于第二轮删除的 6 个数据处理脚本；删除的 Oxford 脚本是 `download_oxford_kokam.py`。

### 后续验证

- 在 50 份项目 Markdown 中检查 144 个相对链接和锚点；排除 `.git`、`.superpowers`、`scratch`、旧环境和缓存目录后，未发现断链或缺失锚点。
- `git diff --check` 通过。
- 未运行测试；该阶段仅修改文档。最终修改范围仅涉及根文档、本任务记录和保留的 VITO 收尾说明；未修改源代码、配置、raw 数据或结果数组。

## 任务：将项目 Markdown 叙述统一为中文

**状态：** 已完成。

**范围：** 项目范围内的 50 份 Markdown。把说明性正文、标题、表格说明和索引文字改为中文；保留代码、命令、API 和配置键、公式与科学符号、固定机器字段、正式名称和约定状态枚举。流程图语法和节点框架可使用英文。排除 `.git`、`.superpowers`、`scratch`、本机环境和缓存目录；不修改源代码、科学配置、科学数据或图片。若翻译已发布且含 Markdown 哈希的结果报告，仅同步相应完整性元数据。

### 完成内容

- 清点了 50 份项目 Markdown，将说明性正文、标题、表格表头和文档索引统一为中文；代码/命令、API 与配置键、数学公式、正式名称、机器字段和约定状态值保持原样。项目目录未发现流程图。
- 覆盖根文档、配置/数据/模块规范、SBI 结果索引、旧流程审计，以及被保留的 SBI、Joule、VITO 结果报告。对已发布报告仅翻译叙述文字，没有改动任何参数、数值、实验/模拟数组或图像。
- 对绑定报告 Markdown 的 manifest 和 verification 记录同步更新了报告 SHA-256 与字节数；split 清单改变后也更新了其校验记录。另更新观测误差历史提案在校验文件中的 SHA-256/字节统计。

### 验证

- 检查 50 份项目 Markdown 中的 146 个本地相对链接和锚点，未发现断链；README 必需章节齐全。
- 全量核对结果 JSON 中引用的 Markdown 哈希/字节记录，未发现不匹配；`git diff --check` 通过。
- 未运行测试，因为本任务只修改了 Markdown 叙述和对应的完整性元数据。源代码、科学配置、源数据、数值结果和图片均未改动。


## 2026-10-14 文档发布前核对与下一阶段规划

- 核对当前 `master` 与远端 `origin/master` 在提交前一致（`8b475bd`），本次发布范围为已跟踪文档及根 Workthrough/Achieve。忽略规则保护的本地报告、校验元数据和大数组不自动加入 Git。
- 当时曾将 #10 指标语义/兼容方案排在 401 曲线闭环审计之前；用户后续决定拟合改进不是当前主目标，现行 P0 顺序为 #12 闭环审计、#13 有限预算物理验证提案，#10 为非阻塞科学分支，见下方回退记录与 Workthrough.md。
- 代码、已发布评价 JSON 和 Issue #10 共同支持先纠正 `contraction` 解释；本次修正文档解读，未修改指标代码、阈值、权重或模拟预算。逐行读取闭环 `metrics.csv` 并与 `summary.json` 对照，修正失败标签为 high 5 次、low 1 次。
- 文档布局检查 `python -m pytest tests/test_documentation_layout.py -q`：3 项通过（本次运行）。既有完整套件和数值实验的结果仍仅作为历史证据，不计作本次验证。
- 清除中文化任务的重复状态，按配置清单修正历史配置删除数量为 3 个 JSON 和 2 个 cell spec；265 项测试记录明确为第二轮删除后和恢复后的历史规模。

- 提交前新增规划引用后，再检查 50 份项目 Markdown 的 149 个本地链接和锚点，全部有效；工作区与暂存差异格式检查通过。

## 任务：拆分 GitHub Issue #5 并核实 Stage A–F 进度

**状态：** 已完成。

### GitHub 交付

- 将 [Issue #5](https://github.com/Dianzhuanshaokao/BetaBattery/issues/5) 改为 Stage A–F 路线图入口，登记截至 2026-10-14 的进度、依赖、P0 事件及关闭边界；保留开放状态。
- 将已有 [Issue #10](https://github.com/Dianzhuanshaokao/BetaBattery/issues/10) 链回总任务；当时将其作为 A1 指标语义与兼容处理子项，后续重分类见本文件的回退记录。
- 新建并由 #5 链接：P0 只读闭环审计 [#12](https://github.com/Dianzhuanshaokao/BetaBattery/issues/12)、P0 物理验证方案门 [#13](https://github.com/Dianzhuanshaokao/BetaBattery/issues/13)；Stage A2.1/A2.2 [#14](https://github.com/Dianzhuanshaokao/BetaBattery/issues/14)、[#15](https://github.com/Dianzhuanshaokao/BetaBattery/issues/15)；Stage B–F [#16](https://github.com/Dianzhuanshaokao/BetaBattery/issues/16)、[#17](https://github.com/Dianzhuanshaokao/BetaBattery/issues/17)、[#18](https://github.com/Dianzhuanshaokao/BetaBattery/issues/18)、[#19](https://github.com/Dianzhuanshaokao/BetaBattery/issues/19)、[#20](https://github.com/Dianzhuanshaokao/BetaBattery/issues/20)。
- 保留 VITO 稀疏 RPT 后线工作 [#7](https://github.com/Dianzhuanshaokao/BetaBattery/issues/7) 为相关但非 Joule 子项，避免把来源不同的证据并入当前 Stage A2。

### 进度与验收边界

- Stage A1 已有 405 条来源登记、401 条观测编码、固定 prior/DFN、模拟训练和 401 条曲线闭环证据；该工作流仍是 experimental。真实曲线没有 11D 参数真值，未验收参数正确性、模型适用性或可辨识性。
- Stage A2 的 Joule 五通道数据资格和 7D posterior 尚未验收；Stage B–F 仅有目标合同/骨架，状态为 `defined_not_implemented`。
- 当时登记的 P0 为 #10 指标语义/兼容决策、#12 只读审计既有 401 条闭环、#13 形成新的物理验证方案和预算提案。随后用户将 #10 移出 P0；现行优先级见下方回退记录。#13 不授权计算；任何新增 DFN、训练、抽样或 Slurm 提交仍需单独确认。

### 验证范围

- 完成当时回读时，Issue #5、#10、#12–#20 均保持开放，子 Issue 均指向 #5。#10 后续曾被关闭并现按用户决定重新打开、移出 P0；具体状态以本文件下方最新记录为准。
- 本任务未修改代码、科学配置、运行结果或预算，未运行数值计算和测试；本地仅更新 `Workthrough.md` 与本记录。`git diff --check` 通过，工作区只包含这两份文档改动。

## 任务：生成 cell 1 的 11D posterior 参数轨迹图

**状态：** 已完成。

### 数据与方法

- 用户指定 cell 1 和 posterior 10%–90% 区间。cell 1 的五条输入来自登记 observation `cell_1/rpt_{100,200,300,400,500}`，源成员为 `D/D_1.csv`、`DM/DM_1.csv`、`DMM/DMM_1.csv`、`DMMM/DMMM_1.csv`、`DMMMM/DMMMM.csv`；全部记录为 `encoded_not_inferred`。
- 使用 38056 已发布 estimator；每条 RPT 1,000 posterior draws、CPU、seed 20261011。重放 38121 的首个 32 条条件批次，只抽 posterior、不重训 estimator、不运行 DFN。
- 绘图点为物理参数空间 posterior median，误差棒为 q10–q90。对 `D_s_n`、`D_s_p`、`k_n`、`k_p`、`R_f` 将 log10 sampling coordinate 变换为物理值并用对数纵轴；其他参数用线性纵轴。

### 交付内容

- [参数轨迹图与 README](</home/zxsun/BetaBattery/results/11D/parameter_trajectory_cell_1/README.md>)：11 张独立 PNG、`posterior_summary.csv`、`posterior_draws.npz`、`metadata.json` 与 `manifest.json`。
- 更新 [SBI 结果索引](</home/zxsun/BetaBattery/results/11D/README.md>) 和根 [README.md](/home/zxsun/BetaBattery/README.md) 增加结果入口。
- 重放样本的 model-coordinate posterior mean/std 与 38121 已发布汇总最大差分别为 `2.13e-6` 和 `3.72e-7`；11 张 PNG 和 4 个辅助文件均与 15 项 manifest SHA-256 一致。

### 验证与边界

- `git diff --check` 通过；未运行软件测试，因为本任务只新增科学图表/数据文件和文档索引。
- 结果目录受 `.gitignore` 保护，图表保留在当前工作区；不代表真实 11D 参数轨迹、真实参数值或参数可辨识性验收。
- 没有修改 `estimator.pt`、训练配置或既有 38121 产物。

## 决策：回退 Issue #10 指标实现并转为拟合改进科学分支

**状态：** 已完成选择性回退；GitHub [Issue #10](https://github.com/Dianzhuanshaokao/BetaBattery/issues/10) 已重新打开并调整为非阻塞科学问题。总任务 [Issue #5](https://github.com/Dianzhuanshaokao/BetaBattery/issues/5) 已同步移除 #10 的 P0 完成项。

### 回退范围与保留项

- 将 `src/calibration/sbi_0p1c_posterior_eval.py`、`tests/test_sbi_0p1c_posterior_eval.py`、`configs/AGENTS.md`、`src/calibration/AGENTS.md` 恢复到 Issue #10 实施前状态；当前 evaluator 继续使用 schema v1。
- 将 `results/11D/README.md` 中 schema v2 与宽度比表恢复为实施前内容，保留原有 38073 `contraction` 语义勘误，并更新状态说明为 Issue #10 非 P0 分支。
- 保留此前独立生成的 cell 1 参数轨迹图、结果索引章节、根 README 命名禁令和图表摘要、Issue #5 拆分记录。没有修改 `estimator.pt`、训练配置、已发布运行产物或图表数据。
- 历史根因审查曾定位到 `b5317f1a` 的 `_summarize` 公式与测试缺口；schema v2 实现及其 19 项测试曾在当时通过，但该实现已回退，历史测试结果不代表当前 evaluator。

### 当前 Issue #10 范围

#10 现研究“是否以及如何改善真实 RPT Q–V 拟合效果，以及其科学价值、评价边界和资源代价”。真实曲线没有 11D 参数真值，拟合误差只能作为描述性证据；在进一步确定其价值前，不将改善拟合设为当前目标，也不将该 Issue 视作 P0。该 Issue 不授权重训、DFN、posterior 重评或新增预算。当前主线 P0 为 #12 只读审计和 #13 物理验证方案/预算提案。

### 验证范围

- 检查 evaluator 与测试文件已恢复到 `HEAD` 版本；检查模块/配置规范不再声明 schema v2；结果索引保留旧指标勘误且不再含宽度比表。
- `git diff --check` 通过；未运行测试、训练、posterior 重评、DFN 或 Slurm 作业。图表目录仍保留，且不属于本次回退范围。

## 任务：迁移 Joule Q–V 编码观测至 data/LG_MJ1 并登记来源逻辑

**状态：** 已完成工作区迁移和路径更新；观测目录已从旧 results 路径移至 `data/LG_MJ1/observations/`，`.gitignore` 已为该目录增加精确放行规则。因当前环境将 `.git` 限为只读，文件尚未暂存或提交。

### 数据迁移

- 原目录 `results/11D/observations/` 中的808个文件逐字节迁移，原有文件集、688,960字节总量和每个文件 SHA-256 迁移前后相同；未更改数组或来源报告。
- 新目录 README 增加后共有809个文件、693,348字节：401个编码数组、405份逐记录报告、`records.csv`、`manifest.json` 和用途/生成说明。
- 逐条读取401个数组：全部有限、shape为 `(100, 2)`、dtype为 `float32`，且 SHA-256 与对应 report 一致。405条登记记录中有4条100圈容量复位/非零起点记录，只保留报告、不生成数组。
- `data/LG_MJ1/manifests/joule_discharge_source.json` 登记 Mendeley 数据集记录所列 CC BY 4.0 及其来源 URL；公开来源页为 [Mendeley Data v1](https://data.mendeley.com/datasets/p5vbbytz3x/1)。原始分卷与成员仍按现有 manifest 追溯。

### Q–V 来源和生成入口

- 原始 `D/D_<cell>.csv` 等 Q–V 成员来自已校验的 Joule v1.0.4 放电包；本项目不生成这些原始 CSV。`data/LG_MJ1/process_lg_mj1.py` 是历史 cleaned 数据处理器，不参与标准 SBI 输入编码。
- 注册入口为 `scripts/sbi_0p1c.py register` → `src/calibration/sbi_0p1c_intake.py::register_inputs`：检查归档分卷大小/SHA、成员 CRC/SHA、身份唯一性和质量备注，生成 run-local `inputs/records.csv` 与 manifest。
- 编码入口为 `scripts/sbi_0p1c.py prepare` → `src/calibration/sbi_0p1c_preparation.py::prepare_observations` → `src/calibration/sbi_0p1c_observation.py::encode_qv`：检查 intake 和源成员哈希，读取源 Q/V；拒绝非零容量起点、非严格递增 Q 或非有限数组；在源容量范围均匀取100点，对 V 线性插值，按 Q/3.5 与 (V−2.5)/1.7 编码为 float32。未重建时间/电流，不裁剪或加实验噪声，不运行 DFN、训练或 posterior。
- `prepare` 默认写到 `--data-root/observations`；`--observation-root` 默认跟随 `--data-root/observations`。real identification 与 closed loop 的默认观测根目录改用 `BETABATTERY_DATA_DIR/LG_MJ1/observations`。显式指定 `--observation-root` 仍可覆盖读取位置。

### 文档、代码和验证

- 更新根 `AGENTS.md`、根 `README.md`、`data/AGENTS.md`、`data/LG_MJ1/AGENTS.md`、`src/calibration/AGENTS.md`、`src/twin/AGENTS.md` 和 SBI 结果索引；新增 `data/LG_MJ1/observations/README.md`，记录路径、格式、来源、逻辑和维护边界。
- 更新三个 CLI 默认路径，以及已有 preparation/CLI 测试中的目标位置；测试文件已按新目录合同修改，但未执行 pytest。
- Python AST 语法解析覆盖5个改动的脚本/测试文件，通过；对401个数据数组和逐条输出哈希核验通过；新加的本地文档链接路径核对通过；`git diff --check` 通过。未运行训练、DFN、posterior。
- 默认沙箱无法写 `.git/index`；按本轮授权暂存了825条当前工作区路径（其中809条为新 observations 文件），没有提交或推送。暂存包含此前仍在工作区的 README、Workthrough、Achieve 和结果索引改动。没有创建或修改任何训练/模拟运行结果。

## 任务：登记 Stage A1 数据链阶段产物并核实 cleaned/observations 关系

**状态：** 已完成。根 README 将“实测名义 0.1C 完整 CC–CV Q–V → 标准化 observation → 11D SBI posterior”列为 Stage A1 阶段链，并分别标示数据登记/编码为 `implemented`、参数后验辨识为 `experimental`。

### 核实结果

- 原始放电 Q–V 记录来自官方 discharge 包；`scripts/sbi_0p1c.py` 的 register/prepare 流程通过 source SHA/CRC 登记后生成 observation。`cleaned/` 不是该 Q–V 编码流程的中间产物。
- 旧 `process_lg_mj1.py` 读取 Retention、Retention_RPT 和 relaxation data：summary 中的检查点容量/DCIR来自容量表与脉冲，cycle_summary 是 retention 曲线，traces 是 17 个 SOC 点的脉冲/松弛序列；其 throughput 为估算值，`time_s` 为跨片段累加，`current_a` 由规则赋值。
- 两条分支都使用同一 cell、协议历史代码和 RPT checkpoint：405/405 个源成员前缀与 cleaned cell protocol-code 的相应长度前缀匹配。但源文件不同，`traces.csv` 没有完整放电 Q 轴，因此不能和 observation 逐点拼接或互换。
- 对401条已编码曲线，将 report 中的 QV 末端容量与同 cell/RPT 的 cleaned `summary.csv` 容量比较：398条差值不超过 `1e-6 Ah`；3条400圈差异均已有 `retention_counter_mismatch` 标记：cell 61 为 +7.970 mAh、cell 62 为 −2.639 mAh、cell 63 为 −12.186 mAh。该检查只表明检查点容量大多一致，不建立波形同一性或时间同步关系。
- cell 1 / 500圈的两个同名 `DMMMM.csv` 文件位于 discharge 与 relaxation 两个来源目录；记录的 SHA-256 分别为 `6eb45f...` 和 `3d60f4...`，字节不同。

### 文档与验证

- 在根 `README.md` 增加分阶段产物表；在 SBI 结果索引和 [observations README](</home/zxsun/BetaBattery/data/LG_MJ1/observations/README.md>) 记录边界与对照结果；更新 `data/LG_MJ1/AGENTS.md`，禁止把 cleaned 误作 SBI observation 源。
- `git diff --check` 通过；未改动 cleaned、raw、observations 数据、源码或科学结果，未运行测试/计算。

## 任务：按 SBI 流程合并 calibration 模块并规范化输出路径

**状态：** 已完成代码收拢与当前 SBI_0.1C 结果路径规范化。没有修改 prior、模拟/训练预算、seed、solver、posterior 输出数组或 `estimator.pt`；没有重训、重跑 DFN、评估 posterior 或提交 Slurm 作业。

### 模块职责

- 来源登记、Q–V 编码和观测报告收拢至 [sbi_0p1c_observation.py](/home/zxsun/BetaBattery/src/calibration/sbi_0p1c_observation.py)；参数坐标解码、物理 prior、初始状态映射收拢至 [sbi_0p1c_prior.py](/home/zxsun/BetaBattery/src/calibration/sbi_0p1c_prior.py)。
- DFN、pilot、Q–V 诊断、分片模拟和候选数据集发布收拢至 [sbi_0p1c_simulation.py](/home/zxsun/BetaBattery/src/calibration/sbi_0p1c_simulation.py)；冻结数据集校验/加载和 SNPE/NSF 训练收拢至 [sbi_0p1c_training.py](/home/zxsun/BetaBattery/src/calibration/sbi_0p1c_training.py)。
- `sbi_0p1c_intake.py`、`preparation.py`、`initial_state.py`、`dfn_pilot.py`、`diagnostics.py`、`dataset.py` 保留无算法的兼容导出。posterior/evaluator、split、region exploration、real identification 和 closed loop 继续独立。

### 输出路径与配置

- 8个带日期式目录的当前 SBI_0.1C 结果根改为语义路径：`diagnostics/measured_region`、`joint_audit/qv_forward_consistency`、`physical_prior/author_box_baseline`、`region_exploration/parameter_backbones`、`simulations/registered_recipe`、`source_semantics/rpt_preparation`、`splits/real_cell_split`、`transport_bounds/endpoint_response`。两个 SBI scratch 审查目录也改为 `diagnostics_withdrawn_plots`、`diagnostics_constant_rounding_review`。
- 结果索引更新在 [results/11D/README.md](/home/zxsun/BetaBattery/results/11D/README.md)。当前 `results/11D/` 与 `scratch/SBI_0.1C/` 下文件/目录名扫描未发现日期或时间戳式 ID。历史报告/manifest 内的原始时间和来源路径值保留作 provenance。
- 四份配置的字段差异经 JSON 比较确认仅为路径：训练 `dataset_root` 和三份已消费 proposal 配置的 `proposal_path`。训练用 dataset manifest SHA 仍为 `f313488c74f8cd69796e7e97a6e83ffd0130539aec60c7efc71eb7d66843b03c`，其4个文件哈希均与配置及 dataset manifest 相符。
- 历史 run-local training config/manifest 未改写。posterior verifier 仅在其它字段完全相同且移动后的 dataset 重新通过冻结 manifest/文件 SHA 时，允许 `dataset_root` 路径差异。`estimator.pt` SHA `01d616c8d42a880dd8b5705ec28f056ac5c07792fbbeec6b69fd81bd5f703d72` 与发布 manifest 一致。
- 代码整理造成旧 training manifest 中 `sbi_0p1c_training.py`、`sbi_0p1c_dataset.py`、`sbi_0p1c_prior.py`、`sbi_0p1c_observation.py` 和训练 worker 源码哈希变化。使用旧 estimator 时，这些文件仍须逐一通过 `--accept-source-drift NAME=RATIONALE` 明确接受；已有的 `sbi_0p1c_posterior.py` 漂移为此前已有，本次未修改。模拟预算已经结束，不恢复旧源码或重跑。

### 核验与范围

- 对40个 Python 文件做 AST 语法解析；4个权威模块没有重复顶层定义，6个兼容模块没有算法函数且所有转发符号在目标模块中存在。
- 4个 JSON 配置解析成功；7份项目 Markdown 的本地链接有效；当前 SBI_0.1C 结果和 scratch 目录名无日期式标识；`git diff --check` 与 `git diff --cached --check` 通过。
- 未运行 pytest、训练、DFN、posterior 或 Slurm 作业。其它独立历史树（例如 `results/11D/legacy_sbi_lg_mj1/`）不属于当前 `src/calibration` 的 SBI_0.1C 输出流，本次保留原状；新增结果命名规则已禁止未来目录/文件名及输出路径组件使用日期式 run ID。
- 本任务涉及的跟踪文件已暂存；未提交或推送。

## 任务：核验 closed loop 与 cell 1 posterior 轨迹的当前代码复现性

**结果：数值复现已确认。** 作业38229 的完整 current-code 闭环复现产物位于 `results/11D/closed_loop_reproduction/closed_loop/`；原 job 38121 结果保留不变。参数轨迹 draws 也由当前代码逐元素重放。

- 作业38229 在 CPUcompute/c4、16 workers 运行，开始/结束记录为 2026-10-14 21:44:47 / 22:47:15（Asia/Shanghai），耗时 `01:02:28`。配置、训练 manifest 和 packages 与 job 38121 一致；复现 manifest 的源码 SHA 与当前工作树逐项匹配。
- 两次运行都登记405行、识别401条、尝试1604次 DFN、1598成功和6失败；失败 `(index,label)` 集合相同。复现 `posterior_summary.npz` 四个数组与原输出逐元素一致。`simulated_qv.npz` 最大归一化 Q 差 `5.96e-8`，归一化 V 差 `6.56e-7`（约 `1.11e-6 V`）；metrics 中 RMS 最大差 `6.54e-8 V`、容量差最大差 `2.09e-7 Ah`。主要指标按报告精度一致。
- 新代码已修正 forward failure 登记：38229 的 `failures.csv` 含6条记录；38121 的同文件当时只有表头。运行元数据、耗时和文件哈希也会因作业不同而不同，这些不是数值复现差异。
- 当前 `sample_curves` 在 `pp` 环境重放 seed 20261011 的首个32条件批次，cell 1 五个 `(1000,11)` model-coordinate draws 与 `parameter_trajectory_cell_1/posterior_draws.npz` 逐元素一致；物理参数转换最大差为0。该目录 manifest 的15项文件哈希也全部匹配。
- 当前仓库没有参数轨迹 PNG/CSV 的生成脚本，目录 README 仍保留迁移前的 observation 路径。因此 posterior draws 和结果文件已核验，完整图表目录目前没有可复用的一键重绘入口。目录名实际为 `parameter_trajectory_cell_1`。
- 未重训 estimator、未改现存结果、未运行测试套件。完整复现入口为 [sbi_0p1c_closed_loop_reproduction.sbatch](/home/zxsun/BetaBattery/slurm/sbi_0p1c_closed_loop_reproduction.sbatch)，本项运行核验说明见 [Workthrough.md](/home/zxsun/BetaBattery/Workthrough.md)。

## Issue #15：实现 Li2025 七维退化参数运行层

**结果：** 7D prior 抽样/坐标与 PyBaMM 参数适配层已实现并在分支 `codex/7d-degradation-parameters` 提交，提交 `88a456d`。该分支尚未推送。GitHub [Issue #15](https://github.com/Dianzhuanshaokao/BetaBattery/issues/15) 已追加本轮实现与限制记录，并保持开放。

### 交付内容

- [li2025_7d_parameters.py](/home/zxsun/BetaBattery/src/degradation/li2025_7d_parameters.py)：从唯一 prior JSON 读取七维顺序、log10 bounded triangular marginals、mode 与 PyBaMM targets；目前将各边际独立抽样，不引入未登记的相关结构；提供显式 RNG、physical/log10 编解码、严格现有键映射和 DFN degradation options。
- PyBaMM mapping 不自动增加缺失键。SEI/负极扩散 activation energies 从 `results/7D/degradation_priors/li2025_7d_source_audit.json` 读取；PyBaMM 26.4.3 的 `Negative particle diffusivity activation energy` 当前名称优先，旧名称仅作为兼容别名。
- 负极 kcr 使用 PyBaMM 温度函数接口，但 audit 只注册 25 °C 标量且无裂纹活化能，因此代码不加入未经登记的 Arrhenius 斜率。此实现不满足“随温度变化”的更强解释；与 Issue #15 的验收文字冲突已登记，等待依据澄清。
- [test_li2025_7d_parameters.py](/home/zxsun/BetaBattery/tests/test_li2025_7d_parameters.py)：检查先验顺序、可复现抽样、边界与 round-trip、严格映射/无突变、11D BOL 底座缺键时拒绝升级，以及 PyBaMM 26.4.3 下 options/ParameterValues 接口可构造。
- 根 README、根 AGENTS、配置规范、degradation 模块规范及 Workthrough 同步了实验性状态和边界。

### 验证与限制

- `PYTHONPATH=src:. conda run -n pp python -m pytest -q tests/test_li2025_7d_parameters.py`：11 项通过（PyBaMM 26.4.3）；只构造 DFN 结构，未执行 P2D 求解。
- 两个 Python 文件 AST 语法解析通过；`git diff --check` 通过。
- `get_base_params_mj1()` 是 11D BOL/快照底座，缺少 7D ageing parameter keys 和若干固定力学/析锂参数。模块要求调用方提供完整且来源合格的 `ParameterValues`；本轮未借用 O’Kane/M50/VITO 参数来填充。
- 未运行长寿命模拟、官方/参考数值对照、标定、posterior 或 Slurm 作业。Issue #15 的这些验收项仍未完成；其正文对 #13 的依赖描述也与 #13 当前标题/范围不一致，尚未改写。
- 由于分支从当前本地 `master` 分出，它包含已有但未推送的4个提交；本轮未推送。若后续创建 PR，需先决定是否将这4个既有提交一并发布。

## cell 1：100圈11D条件输入、M/D/H协议和7D迁移审计

**已交付来源层；7D辨识和闭环数值尚未执行。** 用户最终选择现有100圈11D posterior 作为条件起点，并要求先核验2C/10s电阻，再以容量和电阻建立候选识别目标。原先考虑的fresh第0圈方案已撤回：raw仅有fresh容量/局部松弛，没有当前SBI所需完整0圈0.1C Q–V。

- [协议列表](src/degradation/joule_mj1_protocol.py)依据本地 Joule 补充PDF（SHA-256 `920b86c8...`）Methods、Table S1/S19、Figure S13，提供 `cycle_step_list('M'|'D'|'H')`、`cell_1_stage_list(start_cycle=101)`、`rpt_mode_list()`和PyBaMM步骤适配。M/D/H首段充电分别为0.5C→3.8V、2C→3.9V、2C→4.0V；其余CV1至0.1C、CC2 0.5C→4.2V、CV2至0.05C、放电1C→2.5V再CV至0.1C。cell 1是DMMMM，100圈之后的101–500圈均为M。这是论文名义施加协议，非实测逐周期电流波形。
- [11D条件输入](src/degradation/joule_mj1_11d_input.py)核验当前结果manifest、100圈1000个联合后验draws、参数顺序/物理解码、训练清单和对应`D/D_1.csv`编码Q–V的SHA。实际读取返回 `(1000,11)` model/physical数组与`(100,2)`观测。100圈的老化内部状态不在11D后验中。
- [容量与电阻读取](src/degradation/joule_mj1_ageing_observation.py)从raw retention返回500个逐圈1C容量与6个RPT容量；两者归一化基准各自保留。cell 1 六份raw relaxation的完整SHA记录在[DCIR来源清单](data/LG_MJ1/manifests/joule_mj1_cell_1_dcir.json)。官方v1.0.4 `Process.DCIR_Data`定义第300/301行（0.1C准备）和第900/901行（0.5C准备）的17点压差除以7A。实际重算 `(6,2,17)` Ω均有限且为正；0.5C均值按0/100/200/300/400/500圈依次为0.040519714、0.041658983、0.041378471、0.042003353、0.042472496、0.043555538 Ω，与旧cleaned六位小数输出最大差`4.96e-7 Ω`。这核验了来源定义的电阻提取，不核验旧traces合成时间或10秒终点采样时刻。500圈文件缺SOC辅助表，17点保留名义40–80% SOC索引，不称实际SOC。
- [Li2025迁移审计](results/7D/degradation_priors/README.md)对照原论文补充Tables 6/8/9、官方Zenodo脚本和本地PyBaMM 26.4.3。MJ1 11D底座经别名规范化后仍缺33个DFN参数键；7D中的死锂衰减和镀锂速率标量尚未连接到模型要求的函数，赋值本身不能证明敏感性。Li源的储液区干涸由外部跨循环更新实现，不能仅以`SEI porosity change`代替。`build_li2025_7d_dfn`现在会列出缺键并中止，避免返回貌似可运行但不完整的模型。参考固定值与两候选单循环pilot门槛见审计；未将M50的fresh SEI/裂纹/电解液初态套到MJ1的100圈。

来源层验证：已读取真实100圈posterior/观测并通过lineage检查；已对六份raw脉冲计算电阻，与旧cleaned摘要作舍入精度对照；协议组件10项及7D参数组件11项在`pp`/PyBaMM 26.4.3通过。未做DFN求解、Slurm试运行、7D posterior、posterior predictive闭环或LLI/LAM辨识。下一阶段需确认100圈机理初态先验、33个固定键及来源、模型侧匹配的RPT脉冲诊断、容量/R误差尺度和计算预算；在这些前提建立前不能报告7D参数识别结果。

## cell 1 7D 继续开发：参数函数桥接与电阻可比性

**本阶段交付代码与来源门，不产生7D posterior。** [7D参数适配](/home/zxsun/BetaBattery/src/degradation/li2025_7d_parameters.py)把 prior 的死锂衰减常数和镀锂速率常数连接到 PyBaMM 26.4.3 要求的三个函数键：`γ=γ₀·L_SEI,0/L_SEI`、`j₀,plate=F·kLi·cₑ`、`j₀,strip=F·kLi·cLi`。公式按该版本 O'Kane 参考函数编码，作为明确迁移假设；调用方必须提供已有的函数键、速率标量键及初始SEI参考键。尚未做MJ1 DFN求解、参数扰动响应或Li2025定制实现等价性验证。

- [cell 1 DCIR来源清单](/home/zxsun/BetaBattery/data/LG_MJ1/manifests/joule_mj1_cell_1_dcir.json)现登记各阶段 `SOC_*` 辅助表SHA。[观测读取](/home/zxsun/BetaBattery/src/degradation/joule_mj1_ageing_observation.py)按官方 `SOC_Data` 的0.019344 Ah脉冲修正与两位小数输出恢复实际SOC。官方DCIR导出器只覆盖100、200、300、400圈；候选电阻为`(4,2,17)`，RPT500虽有原始压差但无SOC辅助表，不纳入候选。100圈0.5C准备模式首点为37.56%实际SOC，而名义标签为40%。六个检查点的原始压差仍保留供审查；其电压样点是否为脉冲经过10秒未由公开CSV证实。
- [模型侧脉冲诊断](/home/zxsun/BetaBattery/src/degradation/joule_mj1_pulse_diagnostic.py)要求显式模型初态、与官方SOC校正同口径的实际SOC、充电目标/Rest1/10秒2C脉冲/Rest2事件及电流和时长；计算模型 `(V_pre−V_10s)/7 A`。它不生成真实波形，也不会把源样点时刻标成已核实。[对齐残差入口](/home/zxsun/BetaBattery/src/degradation/joule_mj1_7d_comparison.py)仅接受四个RPT×两种准备倍率×17个SOC点的完整诊断记录，逐轴核验后输出容量和R的有符号残差；不定义噪声、likelihood、参数真值或验收结论。
- [逐键迁移审计](/home/zxsun/BetaBattery/results/7D/degradation_priors/README.md)将33个缺失参数按源类型、可迁移性和函数/状态映射逐项登记，并列出100圈SEI、镀锂/死锂、裂纹及储液区的显式候选状态和拒绝条件。Li2025的M50T与MJ1广义上同为SiOₓ石墨/NMC811；材料相似性不证明力学函数或参数数值可直接跨电芯使用。M50 fresh状态没有被复制为MJ1的100圈状态。
- 官方Zenodo脚本包重新下载后的SHA-256与既有审计完全一致。逐行检查 `Fun_NC.py::Cal_new_con_Update` 发现：EC消耗体积使用平面及裂纹SEI的LLI之和，而补液分支EC摩尔账只减平面SEI的LLI；源函数还明示一个应为零却不为零的孔隙/SEI体积差诊断，并会改写 `Electrode width [m]` 表示干涸。后一操作与冻结MJ1物理几何相冲突。因此不能原样移植并声称EC/体积守恒；精确源式与限制已记录在逐键审计。

本阶段只执行Python AST、JSON解析、局部文档链接与Git差异静态检查；未运行新测试、DFN、Slurm、后验或闭环。模型仍缺来源合格的100圈老化内部状态、若干固定力学/体积变化函数、Li2025外部储液区干涸更新及容量/R误差模型；脉冲源样点的实际经过时间也未确认。因此新增接口是后续小批数值检查的前提，不是已完成7D识别。新增代码与审计为保留交付物，未新增大型results或scratch产物。

## cell 1 7D 条件模型与 CPUcompute 单候选 pilot

**当前状态：首个求解作业在输入核验阶段失败，未产生DFN数值闭环。** [固定参数候选](/home/zxsun/BetaBattery/src/degradation/joule_mj1_7d_fixed_parameters.py)以一个哈希核验的100圈11D联合draw、显式7D向量及逐字段标注的机理/储液初态构建PyBaMM 26.4.3参数；[前向入口](/home/zxsun/BetaBattery/src/degradation/joule_mj1_7d_forward.py)要求先完成RPT100名义0.1C放电，再续接M101六步循环，并把PyBaMM默认零dead-lithium初值改成显式参数。[干涸状态账](/home/zxsun/BetaBattery/src/degradation/joule_mj1_dryout.py)保留独立Li/EC/体积账与有效润湿比例，但尚未反馈进DFN；不能据此声称五机理已闭环。

- [pilot配置](/home/zxsun/BetaBattery/configs/template/joule_mj1_7d_pilot.json)选择后验draw 942和7D prior众数，仅作求解可行性种子；100圈SEI、镀锂/死锂、裂纹、储液区均为明确的迁移/敏感性假设，不是测量值。[运行入口](/home/zxsun/BetaBattery/scripts/template/joule_mj1_7d_pilot.py)与[结果目录](/home/zxsun/BetaBattery/results/7D/degradation_priors/cell_1_pilot/README.md)拒绝覆盖并保留失败证据。
- 作业**38584**在CPUcompute/c5运行`00:10:30`，终态`FAILED`、ExitCode`1:0`。失败于11D后验加载的逐元素解码断言，RPT/M事件分别完成`0/2`和`0/6`；[summary.json](/home/zxsun/BetaBattery/results/7D/degradation_priors/cell_1_pilot/summary.json)保留完整traceback，提交源码SHA记录在同目录`source_manifest.json`。
- 在CPUcompute以相同NumPy 2.3.5独立量化该差异：1000×11物理数组中276个log解码元素相差约一个float64 ULP，最大绝对差`1.3878e-17`、最大相对差`2.2157e-16`；登录节点上逐元素全等。已将加载门改为线性坐标精确一致、log坐标仅允许`8·eps(float64)`相对舍入差，仍保留来源文件SHA核验。只读核验作业38586已获节点，但因原设5分钟上限到时`TIMEOUT`、未返回结果；Slurm拒绝用户延长该活跃作业的时间。它不能证明修正失败。新作业38587随后使用独立的`cell_1_pilot/cpu_roundoff/`输出树和修正源码运行，38584证据未覆盖。
- 38587在CPUcompute/c5终态`FAILED`，耗时`00:05:28`。输入与7D模型构造用时约9.07秒；`ParameterValues.process_model`阶段因缺 `Typical plated lithium concentration [mol.m-3]` 而失败，RPT事件`0/2`、M未运行，无轨迹。失败traceback保存在[`cpu_roundoff/summary.json`](/home/zxsun/BetaBattery/results/7D/degradation_priors/cell_1_pilot/cpu_roundoff/summary.json)。本地PyBaMM26.4.3 `OKane2022.py` 将该键设为1000 mol/m³，用于镀锂状态变量缩放，并非100圈镀锂浓度。已把它作为显式数值迁移假设加入固定参数入口；无求解`process_model`与`Simulation.build`检查均通过。独立结果目录`parameter_processing/`的CPUcompute作业38588已提交并登记提交源码SHA，数值终态待核。

第三次独立作业**38588**在CPUcompute/c5终态`COMPLETED`、ExitCode`0:0`、walltime`00:07:07`。RPT100的0.1C CC/CV两步均到命名电压/电流事件，M101的CC1/CV1/CC2/CV2/放电CC/CV六步也全部到命名事件；`summary.json`记录输入/模型构造2.44s、RPT求解26.26s、M循环29.12s，`trajectories.npz`保留全部八步的时间、电压、电流和容量。Slurm stderr保留`mxstep steps taken before reaching tout`数值警告，求解器仍返回完成事件；没有把警告隐藏或称作全域稳定。该作业仍未应用外部干涸更新，也没有模拟100–400圈RPT脉冲。

按已登记Q–V编码合同重算的[描述性RPT100对照](/home/zxsun/BetaBattery/results/7D/degradation_priors/cell_1_pilot/parameter_processing/rpt100_qv_comparison.json)：模拟完整放电容量`3.1849356 Ah`，实测`3.1947100 Ah`，差`−0.0097744 Ah`；100点容量对齐电压RMS`0.02441 V`、最大绝对差`0.08875 V`。这只是一个显式初态/7D prior种子的前向响应，不提供参数真值或机理验收。cycle101模型放电CC+CV容量`3.1593685 Ah`，raw retention为`3.186629 Ah`，差约`−0.02726 Ah`；其测量与RPT容量基线分开保留。

为使成功解可真正续接到后续循环，已新增完整PyBaMM Solution持久化和`joule_mj1_dryout_observables.py`的单cycle孔隙/Li/SEI损失提取。独立作业38604在CPUcompute/c9运行`00:08:53`，RPT100仍完成2/2事件，但标准`Solution.save`在pickle本地`get_base_params_mj1`闭包函数时报`AttributeError`，未执行M101；[失败summary](/home/zxsun/BetaBattery/results/7D/degradation_priors/cell_1_pilot/state_continuation/summary.json)和RPT轨迹已保留，不完整4.6MB `.pending`状态文件按明确范围删除。`cloudpickle`在本机对同一7D DFN模型完成无求解序列化/恢复，并保留显式dead-lithium初值表达式；后续脚本改用SHA绑定的可信本地`cloudpickle`状态。独立作业38605随后运行于`cell_1_pilot/solution_serialization/`，终态与物理状态见下一段。当前仍**没有**7D posterior、外部干涸反馈、同口径模型脉冲R或真实101–500圈闭环；不能把38588的单循环成功解释为完整目标完成。

38605在CPUcompute/c5终态`COMPLETED`，walltime`00:07:09`，再次完成RPT100 2/2、M101 6/6命名事件；`cloudpickle`状态文件分别约21MB、66MB，SHA与summary一致，DFN的孔隙、Li与SEI/裂纹面损失端点也成功提取。**物理接受门未通过：**显式近零镀锂初态`1e−6 mol/m³`演化为RPT末端`−1.3054e−4`、M末端`−9.0629e−3 mol/m³`；完成求解事件不等于非负状态合格，也不能从该状态推进M102。已在提取器与运行入口增加全cycle镀锂/死锂非负门，不裁剪负值。新配置`joule_mj1_7d_plating_seed.json`仅将RPT100镀锂初态设为`0.1 mol/m³`作显式敏感性假设，CPUcompute作业38606已提交；仍无参数真值或7D posterior。完整外部EC/储液区干涸反馈、实际RPT脉冲和长寿命闭环仍未实现。

38606在CPUcompute/c5终态`FAILED`、walltime`00:05:44`，原因是新增物理状态门拒绝，不是求解异常：RPT100两步到事件，但全段镀锂最小值`−1.3464e−4 mol/m³`，M101按合同未运行。RPT state/轨迹SHA与[summary](/home/zxsun/BetaBattery/results/7D/degradation_priors/cell_1_pilot/plating_state_sensitivity/summary.json)一致。读取保存解的离散状态切片定位越零约在RPT放电`t=32040 s`，接近CC截止；将初值从1e−6提高到0.1仍未消除越零。该状态变量的PyBaMM源参考scale为1000 mol/m³，远大于本候选浓度。随后把scale改为显式0.1 mol/m³、Casadi safe容差收紧至rtol1e−5/atol1e−8作为纯数值诊断，保持11D draw、7D物理参数和其余机理状态不变；无求解模型构造通过，独立作业38607结果见下一段。

38607在CPUcompute/c5完成RPT100 2/2和M101 6/6命名事件，walltime`00:07:12`；但[summary](/home/zxsun/BetaBattery/results/7D/degradation_priors/cell_1_pilot/solver_scale/summary.json)按全cycle物理门将状态标为`physical_state_rejected`。RPT最小镀锂为`+5.94e−12`，M101最小为`−2.95e−9 mol/m³`（结束值`−2.77e−9`），dead-Li仍非负；两份状态与轨迹SHA匹配，但负的M结束状态不用于M102。与38588宽容差分支相比，RPT/M容量仅差约0.21/0.38mAh，RPT Q–V RMS为24.46/24.41mV。更严格的`rtol=1e−7`、`atol=1e−12`数值诊断作业38608已提交，保留同一物理参数/初态、同一scale0.1；仍不裁剪浓度或宣称参数识别。

38608在CPUcompute/c5终态`FAILED`、walltime`00:08:54`；RPT100 2/2、M101 6/6事件均完成，失败只因全cycle物理门拒绝。RPT镀锂最小值`+5.998e−12`，M101为`−2.124e−10 mol/m³`（结束值`−1.365e−10`），比38607的越零缩小约14倍；dead-Li仍非负，状态/轨迹SHA均与[summary](/home/zxsun/BetaBattery/results/7D/degradation_priors/cell_1_pilot/solver_precision/summary.json)一致。stderr含Newton/linesearch和mxstep警告；当前不能把这个负状态交给M102。再提交一个保持物理参数、初态、scale不变、仅将Casadi容差设为rtol1e−10/atol1e−13的有界CPUcompute作业38620；其终态未核前不称通过非负门。如果仍越零，将停止单纯容差递进并转向明确的非负数值处理与锂账影响评估。

38620在CPUcompute/c5终态`FAILED`，walltime`00:00:05`，RPT首个CC尚未形成step solution，Casadi/IDAS初始一致性报`IDACalcIC returned IDA_CONV_FAIL`，所以没有RPT/M轨迹或状态。再次收紧容差不构成可行解，本轮停止纯精度递进。进一步从38608保存解的离散状态切片核对，M101的**局部**镀锂最小值为`−6.08e−10 mol/m³`，比先前X平均最小值更负；物理门已转向全空间节点。M101最后五节点的负量在可信内存副本中逐节点投到零，需要补锂`8.82e−16 mol`（使用固定MJ1面积、负极厚度和本pilot的均匀5个x节点），远低于显式上限`1e−12 mol`；原始文件SHA保持不变，副本经cloudpickle round-trip后最后节点非负。此为**带质量修正的数值诊断**，非原模型物理通过。独立作业38621从投影副本尝试M102，要求新cycle全过程再过非负门，结果待核。

38621在CPUcompute/c9终态`FAILED`，walltime`00:00:08`。源M101状态SHA匹配，投影修正`8.82e−16 mol`仍在界内，但新M102事件0/6；PyBaMM从跨进程反序列化的Solution读取`Negative particle crack length [m]`时发生变量映射错误。失败与完整traceback在[`m102_projection/summary.json`](/home/zxsun/BetaBattery/results/7D/degradation_priors/cell_1_pilot/m102_projection/summary.json)。已增加只从原始离散向量及变量切片恢复有名物理状态的交接路径，待独立CPU作业确认；不能将38621称为M102闭环。

38622在CPUcompute/c9终态`FAILED`（应用程序物理门拒绝），walltime`00:00:59`。跨进程交接恢复24个有名状态且不修改科学状态，M102六个命名事件全部完成，状态和轨迹SHA与[`summary.json`](/home/zxsun/BetaBattery/results/7D/degradation_priors/cell_1_pilot/m102_state_handoff/summary.json)一致。M102局部镀锂最小值`−9.7818e−11 mol/m³`，死锂最小值`+0.04794 mol/m³`；按`−1e−12 mol/m³`物理门拒绝，不能继续传播M103。M102模拟容量3.157832Ah，实测3.18375Ah，差`−25.92mAh`，只是描述性结果。外部干涸反馈及7D posterior仍未完成。

本轮结果整理：38622的投影M101副本与38621文件SHA相同，已以相对链接保留38622读取路径并回查SHA，减少约63MB重复存储；38622独立M102状态/轨迹继续保留。未提交作业且没有产物的`m102_continuation/`空方案目录已清除。源输入、既有成功/失败运行、日志和原始状态未删除。

补齐旧结果的锂账：从38608保存的RPT100和M101 PyBaMM状态向量按变量切片读取正负极LAM累计量，原状态SHA均匹配。负极LAM增量分别为`4.37718e−7`和`2.26478e−6 mol`，正极在这两段约为零。以已有颗粒/电解液锂库存、SEI和净镀锂损失计算，库存减机理损失残差分别为`−2.06933e−10`和`−1.60315e−9 mol`；可复算报告见[`lithium_balance_audit.json`](/home/zxsun/BetaBattery/results/7D/degradation_priors/cell_1_pilot/solver_precision/lithium_balance_audit.json)。这证明此前未列LAM是主要账目差额来源，但不是外部EC/储液区守恒验收，也不能使M101负镀锂状态合格。新的单循环提取器会直接列出LAM及两种锂账残差，尚未在新DFN运行中核验。

尺度诊断与未投影续算：38623只把镀锂数值scale从`0.1`降至`0.001 mol/m³`，RPT100 2/2、M101 6/6事件完成，M101局部镀锂最小`−1.1185e−11 mol/m³`，仍被`−1e−12`门拒绝；RPT/M容量与38608差分别约`1.1e−9`/`−2.7e−9 Ah`。38624进一步只把scale降至`0.00001 mol/m³`，RPT100 2/2及M101 6/6事件完成，局部镀锂最小`+3.48e−17 mol/m³`，物理状态门首次通过；相对38623的容量/电压仍几乎重合。随后38625/38626从未投影、SHA核对的M101/M102状态分别续算M102/M103，六事件和局部状态门均通过；M102/M103模拟放电容量分别`3.157831918`/`3.156868379 Ah`，实测逐圈容量分别`3.18375`/`3.181217 Ah`。各次完整数值与SHA见[结果索引](/home/zxsun/BetaBattery/results/7D/degradation_priors/cell_1_pilot/README.md)。这只证明一个显式100圈状态与一组11D/7D参数在名义M协议下的数值可行性；无参数真值或7D posterior。

检查点体量诊断：完整Solution从M102约110MiB增长至M103约154MiB。38627从M103未投影状态求M104，六事件和局部状态门通过，并只保存最后状态`7,598,941 B`；38628跨作业重载该文件续算M105，再次六事件和物理状态门通过，新的末态检查点`7,598,958 B`，仅增加17B。M104/M105模拟放电容量分别`3.156016546`/`3.155239038 Ah`。这验证了两个连续作业的精简状态交接及体量稳定，尚未证明400圈、RPT或外部干涸反馈。

外部干涸独立审计：从[Li2025补充材料Table 8](https://static-content.springer.com/esm/art%3A10.1038%2Fs41467-025-57968-3/MediaObjects/41467_2025_57968_MOESM1_ESM.pdf)核实EC偏摩尔体积`6.667e−5 m³/mol`，并按[作者复现脚本](https://zenodo.org/records/14995785)的SEI/裂纹面EC体积和`0.5·LLI_SEI·VmolSEI`固体体积式，运行明确的零多余储液、1:1 EC消耗假设审计。作者脚本ZIP SHA-256为`b97ec00f7e063ecfa8eb3b3f727a764381fb89fc95415a586cf4a87b04db20cc`，补充PDF SHA-256为`a9442673b913821ca06cd43ceea4e6ee95b7653021bdcf5311fd6666b0f777ab`。在`1e−9 mol`/`1e−11 m³`门下，38624的RPT100外部账接受，末端有效润湿比例`0.9993969301`；M101的锂残差`−1.60335e−9 mol`超门，拒绝传播外部账。报告见[`dryout_accounting_audit.json`](/home/zxsun/BetaBattery/results/7D/degradation_priors/cell_1_pilot/plating_scale_0p00001/dryout_accounting_audit.json)。该账仍未反馈DFN；源代码中EC体积包括裂纹SEI而加液分支的EC摩尔扣减仅含平面SEI，当前保守变体明确同时计入两者，不声称与作者脚本逐项等价。

多圈批次与恢复：38629在CPUcompute/c4终态`COMPLETED`、2分44秒，从M105的SHA核验精简状态依次执行M106–M110，五圈各6/6命名事件完成，保存轨迹均满足`−1e−12 mol/m³`局部状态门；M107最低`−2.93e−17 mol/m³`，说明按门有效而非严格全时刻正值。模拟放电容量从M106`3.154515731 Ah`降至M110`3.151970777 Ah`，五个精简状态文件各`7,940,544 B`并独立登记SHA。38630在CPUcompute/c4终态`COMPLETED`、36秒，从批次的M110精简状态跨作业续算M111，完成6/6事件和状态门，新状态`7,598,956 B`；模拟/实测cycle111放电容量`3.151395127/3.172542 Ah`，差`−0.021146873 Ah`，不发机理或参数结论。来源与每圈记录见[批次summary](/home/zxsun/BetaBattery/results/7D/degradation_priors/cell_1_pilot/m106_m110_rollout/summary.json)和[M111 summary](/home/zxsun/BetaBattery/results/7D/degradation_priors/cell_1_pilot/m111_compact_resume/summary.json)。此链未进入下一个RPT，也无外部干涸反馈、同口径脉冲R或7D posterior。

实验性润湿传输探针：新增`joule_mj1_wetting.py`，在模型内保留结构孔隙率，同时用单独的边界润湿输入形成液相填充孔隙率，供电解液浓度与传输使用；额定面积/层厚未改。38631在CPUcompute/c4终态`COMPLETED`、2分21秒，以同一M111未投影状态运行三个M112分支，全部6/6事件及局部状态门通过。原DFN、润湿比例1新模型、RPT100审计比例`0.9993969301`新模型的模拟容量分别为`3.150837360786`、`3.150837359511`、`3.150832535134 Ah`，后两者相对原模型差`−1.27e−9`/`−4.83e−6 Ah`；第三分支结构孔体积与液相填充体积分别约`4.15e−6`与`4.148e−6 m³`，见[探针summary](/home/zxsun/BetaBattery/results/7D/degradation_priors/cell_1_pilot/m112_wetting_probe/summary.json)。该比例仅来自RPT100已接受的外部账，未从M101–M111传播，且新模型未缩放反应有效面积或将EC浓度反馈到动力学；因此**不是**完整五机理干涸闭环或7D辨识。

电阻源取点补审：对[六个cell 1脉冲CSV清单](/home/zxsun/BetaBattery/data/LG_MJ1/manifests/joule_mj1_cell_1_dcir.json)逐个检查官方差分行300/301与900/901，第一时间列分别都是`600/600`与`1798/1800 s`；行902起该列空白，第二组电压仍继续。源压差规则已固定，但10秒末端采样未被证明；已把时间列边界加入manifest及loader拒绝门。这个事实阻止把未来DFN的10秒末端压差直接放进现有真实电阻似然，不改变已合格的100–400圈SOC资格或任何源电压值。

七维参数响应审计：38666在CPUcompute/c4终态`COMPLETED`、8分07秒，以同一个100圈11D joint draw与显式隐状态运行固定8/8次RPT100→M101尝试，基准加七个单坐标“众数到上界中点”扰动，无失败补抽、无按实测残差筛选。每次RPT 2/2、M101 6/6事件及保存轨迹局部状态门均通过。相对基准M101模拟容量，SEI扩散率、SEI偏摩尔体积、镀锂率扰动分别为`−2.626e−3`、`+5.337e−4`、`−7.786e−4 Ah`；正极LAM和负极开裂率仅为`+1.727e−9`/`−1.238e−8 Ah`，机理量虽有对应变化但不足以据此宣称可辨识。逐坐标机理量、失败字段、来源与SHA见[响应索引](/home/zxsun/BetaBattery/results/7D/degradation_priors/cell_1_parameter_response/README.md)和[summary](/home/zxsun/BetaBattery/results/7D/degradation_priors/cell_1_parameter_response/summary.json)。该审计未反馈外部干涸、未产生7D posterior，也未用真实电阻似然。

干涸传输圈间闭合 pilot：`joule_mj1_dryout_bridge.py`将已完成DFN的结构孔体积、液相Li、SEI/裂纹面SEI的EC消耗与其余Li池变化送入保守侧账。38667在CPUcompute/c5终态`COMPLETED`、1分47秒，RPT100账接受，润湿比例`1→0.9993969301`；把该状态传给实验性润湿传输DFN后，M101 6/6事件和局部状态门通过，起点模型液体体积与JR账差`+8.47e−22 m³`，M101末账在显式`2e−9 mol/1e−11 m³`数值门内接受，比例变为`0.9986508202`。38668在CPUcompute/c4终态`COMPLETED`、2分41秒，跨作业从该已接受M101状态续算M102，起点液体体积差`−8.47e−22 m³`，M102 6/6事件/局部状态门和末端Li/EC/体积账均通过，比例变为`0.9981674315`；Li反应余额`−1.68323e−9 mol`、EC余额`+1.46e−18 mol`、固体占孔余额`−2.11e−12 m³`。两次精简状态及结果SHA见[反馈目录](/home/zxsun/BetaBattery/results/7D/degradation_priors/cell_1_dryout_transport_feedback/README.md)。此合同的数值Li容许量高于已见M101残差，是明确的实验性容差；初始储液/EC仍是迁移假设，反应有效面积、EC直接动力学、RPT脉冲和7D posterior仍缺，故不称完整五机理等价或真实寿命闭环。

相对全锂池审计：对已接受的RPT100、M101、M102侧账增加可循环颗粒/JR液相、外部储液、SEI、镀锂/死锂与非活性LAM锂池的相对增量核算。三段余额约为`+2.069e−10`、`+1.612e−9`、`+1.683e−9 mol`，累计`+3.502e−9 mol`；LAM非活性池相对100圈锚点累计约`4.965e−6 mol`。来源summary SHA和各池数值见[`lithium_pool_audit.json`](/home/zxsun/BetaBattery/results/7D/degradation_priors/cell_1_dryout_transport_feedback/lithium_pool_audit.json)。此审计没有假定锚点前LAM/SEI/镀锂绝对库存为零，也不把当前数值残差写成测量精度。

cell 1 7D候选观测快照：从SHA核验的官方raw retention和relaxation/DCIR/SOC源生成[`cell_1_ageing_observations.json`](/home/zxsun/BetaBattery/data/LG_MJ1/observations/cell_1_ageing_observations.json)，包含101–500圈逐圈容量400点、100–500圈RPT容量5点、RPT100–400实际SOC对齐的`4×2×17`个源定义脉冲电阻，逐通道mask与来源SHA齐全。RPT500无合格SOC辅助表，LLI/LAM缺测，全部明示排除或`null`，没有推造时钟、噪声、参数真值或posterior；生产者见[`joule_mj1_7d_observation_manifest.py`](/home/zxsun/BetaBattery/scripts/joule_mj1_7d_observation_manifest.py)。另新增`pybamm_rpt_pulse_steps`生成论文Methods/S13的一次rest–2C/10s–rest名义步骤；它要求另行提供真实或明确假设的目标SOC起始状态，尚未形成同口径模型R回验。

一致反应面积探针：38672在CPUcompute/c4完成，2分14秒、退出码0，原DFN/润湿比例1/仅传输/传输与反应面积四案均完成M112六个命名事件并通过保存轨迹局部状态门。面积分支容量`3.150827268167 Ah`，相对原DFN`−1.00926e−5 Ah`，库存与SEI/镀锂/LAM余额`−1.39828e−9 mol`；所有manifest登记源码SHA核对一致。内部Newton/linesearch、mxstep和插值warning保留于日志，不宣称无数值问题。见[探针索引](results/7D/degradation_priors/cell_1_pilot/m112_reaction_area_probe/README.md)。`tests/test_joule_mj1_wetting.py`的11项组件检查覆盖平面/裂纹面SEI电流与物质量共用一次润湿面积、镀锂电化学源缩放及死锂内部转移不被重复缩放；另10项现有协议测试通过。该检查范围不包含长期DFN、EC独立动力学或7D推断。

面积与Li/EC圈间链：38688/38689在CPUcompute/c4分别以1分48秒/1分37秒完成M101/M102，两个周期均6/6事件、保存轨迹局部状态门、既定Li/EC/体积门通过；末端润湿比例`0.9986507102/0.9981671570`，逐圈Li反应余额`−1.61035e−9/−1.67966e−9 mol`。模型/侧账起点液量差`8.47e−22/0 m³`，跨作业精简状态与来源SHA保留。独立相对锂池审计累计余额`+3.49694e−9 mol`，非活性LAM锂池相对锚点增加`4.96533e−6 mol`，锚点前绝对库存仍未知。见[面积反馈索引](results/7D/degradation_priors/cell_1_dryout_reaction_area_feedback/README.md)。该证据仅覆盖一个候选的两个名义M周期；EC独立动力学、完整RPT准备、7D posterior和全寿命闭环尚未完成。

干涸范围复核：重新在内存下载并核对官方源码SHA，`Get_Input_files.ipynb`的扫描选项与PyBaMM26.4.3实际SEI方程相互核对；所选间隙扩散限速SEI没有EC浓度直接动力学项。EC仍通过消费/液量账进入干涸，后续缺口改为固定几何下可达活性物质量及干燥非活性固相锂的守恒交换。审计入口为[ec_feedback_scope_audit.json](results/7D/degradation_priors/ec_feedback_scope_audit.json)，没有改动prior或SEI机理。脉冲38690失败已完整保留，历史状态索引修复的两个scale/reference组件情形通过；38692实际回归进一步暴露空间mesh元数据缺失，已保留失败报告。补齐后四项标量/空间组件检查与原RPT100历史1474个状态/模型读取核验通过，原数组逐元素未变；38693在组合电解液状态入口失败，已保留记录；补齐ConcatenationVariable后五项组件回归通过，强制构造器诊断下原历史1218个RHS/代数状态读取均有限且数组未变。实际脉冲回归38694仍待结果。

可达域库存组件：新增[模型和映射入口](src/degradation/joule_mj1_wetted_domain.py)及对应12项活跃组件检查，验证面积比例1/0.25时库存与电流密度同源、固定物理几何/额定容量、逐池干燥转移守恒、无状态依据的重新润湿拒绝，以及液相εc映射。测试保留两项PyBaMM旧扩散率键重命名提示。用RPT100 DFN候选保存状态做[首边界初态表达式核对](results/7D/degradation_priors/cell_1_wetted_domain/README.md)：面积比例`1→0.9993969301`，颗粒转入干燥池`9.2180e−5 mol`，其余SEI/镀锂/死锂分别记账，液相Li约`0.004994568 mol`保持，边界余额`−6.6787e−17 mol`，源数组不变。核对只做模型离散化和表达式计算，未运行ODE/代数一致性求解；未证明循环孔体积闭合、DFN可运行、同口径R或7D posterior。

可达域循环集成与面积口径修复：新增边界/前向入口和规范物理状态缓存，能独立交接可达孔、储液Li/EC及六类干燥固相池，执行前核验映射初态。38697的M101六事件完成、局部状态有效，但边界残差`−4.78543675e−8 mol`超门，M102未执行；证据见[两圈报告](results/7D/degradation_priors/cell_1_wetted_domain/coupled_cycles/README.md)。已定位SEI/镀锂损失的全面积输出与可达库存口径不一致，并在聚合前修正mol/Ah输出；47项组件检查、AST/JSON、bash语法、CLI帮助与diff-check通过，PyBaMM扩散率键旧名提示保留。静态口径换算剩余`−1.61422254e−9 mol`不作为动态通过证据；[38698独立技术回归](results/7D/degradation_priors/cell_1_wetted_domain/loss_output_regression/README.md)已提交。新文件均服务当前运行，测试保留，少量配置/索引/审计拟入Git；轨迹、状态与日志只留本机复现，未创建需清除的一次性临时脚本。7D posterior、同口径R似然与全寿命闭环未完成。

可达域38698回归结果：CPUcompute/c5，4分36秒，COMPLETED/0；[两圈报告](results/7D/degradation_priors/cell_1_wetted_domain/loss_output_regression/README.md)核实M101/M102各6/6事件及局部状态、侧账、全锂池逐批门通过。末端可达比例`0.9986513336/0.9981686806`，逐批反应Li残差`−1.61422e−9/−1.68961e−9 mol`；累计全锂池残差`+3.30383e−9 mol`明确保留。两个精简状态保存后经SHA/数组逐元素核对重载，20个源文件SHA及输入合同/原失败SHA一致。模拟容量`3.1570035353/3.1534009118 Ah`是单候选描述性结果，不是参数真值或拟合验收。Newton/linesearch、mxstep、插值warning仍在日志；原38697保持失败。仅小型summary、manifest和索引纳入Git，轨迹与检查点保留本机，未改动raw或清理保留证据。38694仍由轮询代理监控，7D posterior与完整目标未完成。

耦合预测接口与响应适配：新增`run_coupled_m_cycle`统一接受门，原CLI与响应消费者已接入。59项相关检查通过（保留PyBaMM旧扩散率键提示）；使用38698真实检查点和原observables进行[耦合API回放](results/7D/degradation_priors/cell_1_wetted_domain/loss_output_regression/coupled_api_replay.json)与[响应适配回放](results/7D/degradation_priors/cell_1_wetted_domain/loss_output_regression/response_api_replay.json)，面积比例相同、Li余额差<1e−15 mol、容量重现。回放只做状态表达式计算并替换求解调用，不是新增DFN运行。新的八候选[耦合响应合同](configs/template/joule_mj1_7d_coupled_response.json)继承原设计，独立预算8次RPT+16次M未批准、未执行，拒绝门有回归检查；没有新增posterior/likelihood。未新建重复CLI、临时目录或需清理的脚本；正式检查与两份小型JSON回放保留，旧状态/轨迹未动。

执行保护补充：根据独立审阅封闭已耗尽38666的旧响应purpose，当前只允许继承设计的耦合入口进入批准门；程序异常以明确顶层状态和非零退出传播，正常固定候选的数值拒绝保留独立计数。拒绝的耦合结果不再携带原生续接Solution或final_state。新增保护检查后本轮63项相关检查通过；旧检查点回放保持其执行时源码SHA，未重标为新求解。没有提交新Slurm作业，新预算仍待用户按根规范§7确认。

观测预测适配交付：原比较模块可将已接受的循环/RPT/脉冲记录组装到完整源轴，输出独立prediction_available，未预测值/残差为None；默认拒绝部分比较，显式部分比较不计算likelihood，RPT100锚点不计作未来验证。两圈CLI和响应入口已接入。120项相关检查通过（新增57项比较检查为合成数据，未运行新DFN）；[真实记录对齐审计](results/7D/degradation_priors/cell_1_wetted_domain/loss_output_regression/prediction_alignment_audit.json)使用38698原记录与SHA核验源，覆盖未来逐圈容量2/400、未来RPT0/4、未来R点0/102（全源轴0/136）及RPT100容量锚点1个；残差与原报告一致；同份审计还记录响应生产者本体的无求解集成回放，JSON序列化成功、未来计数保持2/0/0。小型审计JSON和正式测试保留，唯一临时编辑脚本`/tmp/codex_comparison_edit.py`为本轮创建并已删除；未改raw、旧轨迹/状态或消耗新预算。

运行可观测性补充：38694仍运行且阶段不可定位，[只读运行诊断](results/7D/degradation_priors/cell_1_pulse_whole_cell_handoff/runtime_diagnostic.json)如实保留日志和资源计量限制，没有发出挂起/进展判定。后续响应入口已增加求解前case_index/running持久化与阶段stdout事件，检查证明候选调用前记录已落盘且同目录重跑被拒；相关总计121项检查通过，新增测试使用替身、没有执行DFN或批准新预算。

固定八候选耦合响应预算获用户明确批准，配置及授权来源已提交为21a3c4c；本轮module avail核验gnu9/9.3.0、Miniforge/3，8项审批/尝试记账定向检查与bash语法通过。Slurm提交返回作业38703（CPUcompute、4CPU、24h），[运行索引](results/7D/degradation_priors/cell_1_wetted_domain/parameter_response/README.md)和提交前源码/合同/数据manifest SHA已保存；当前只确认提交，尚无八候选终态或后验结论，未复用历史预算。

38703代理首轮核实实际RUNNING/c5、分配4CPU；此时尚无候选/阶段记录，未宣称数值开始或成功。提交源码SHA保持一致，提交后输入快照补充11D prior、迁移审计、posterior draws及各manifest/观测SHA；38694仍由同一代理监控。

38703固定八候选审计完成：COMPLETED/0、14分22秒，8 RPT＋15 M，7候选通过原实现两圈门、负极LAM M101锂量门拒绝且无M102/补抽。源/输入/轨迹SHA与106事件步骤/530数组核对通过，预算关闭；[完整响应与失败说明](results/7D/degradation_priors/cell_1_wetted_domain/parameter_response/README.md)、[小型审计](results/7D/degradation_priors/cell_1_wetted_domain/parameter_response/response_audit.json)保留，原summary/轨迹本机留存。

已离线复现并修复PyBaMM26.4.3空间平均辅助域/除法数学缺陷，依据官方Issue5810/PR5813；制造场0.800→正确0.864，mean(1/c)正确为0.5464285714，项目正负极颗粒库存/LAM平均表达式检查通过，backend在嵌套/异常后恢复。135项相关检查通过；当前仅离线数学/组件证据，未重跑DFN或把旧余额改称修正后通过，未完整归因负极LAM拒绝。新双候选回归合同尚未批准，最多2 RPT＋4 M，原prior/solver/容差不变。原38694源码和安装文件未修改；额度停止的轮询已由主线程接手只读核验。

双候选修复回归获用户明确批准，授权配置提交567c9ab；12项审批/范围/尝试记账定向检查通过。Slurm提交返回38704，[独立运行记录](results/7D/degradation_priors/cell_1_wetted_domain/spatial_average_regression/README.md)与源码/输入/安装backend SHA快照保留，修复后数值结论仍待核验；未修改原38703、38694或安装环境。

38704修复实际回归通过：[独立报告](results/7D/degradation_priors/cell_1_wetted_domain/spatial_average_regression/README.md)核实2候选×RPT100/M101/M102全事件与库存门，负极LAM此前超门残差在修复后降为约1.06/1.08e−12 mol并完成M102，原prior/solver/门限保持。6分13秒、无异常/补抽，源码/输入/安装文件/轨迹SHA及28事件140数组已核验。相同候选受控比较支持空间平均错误为此前拒绝的主要来源；原38703不改写。模型树差异仅两条LAM累计ODE及派生输出，物理主干初值/代数树保持，不能据此推广长期或全参数验收。预算关闭，原summary约388KiB/轨迹79KiB本机保留，小型审计入Git；7D posterior仍未交付。

源脉冲样点审计：新增[小型JSON](results/7D/degradation_priors/cell_1_pulse_probe/sampling_source_audit.json)和[解释入口](results/7D/degradation_priors/cell_1_pulse_probe/README.md#源电阻样点与soc标签审计)，核对论文第12–13页、官方v1.0.4源码SHA及六份raw。204个DCIR源值、136个冻结R、136个冻结SOC和408个松弛取样值重放差均0；原SOC函数在Pandas3.0.3的只读数组失败及内存副本适配已如实登记。源选中点后0.246–0.275V回弹与官方松弛索引支持脉冲结束边界解释，但没有事件日志核验精确10秒/电流切换先后，资格标志仍false。SOC为来源容量累计归一化标签，不是独立内部状态；没有新增求解、误差模型或posterior。新JSON约18KB保留作来源证据，未新增目录、CLI、raw副本或临时脚本；38694冻结输入/原结果未改。

该来源审计的JSON解析、10项输入/raw SHA复查、38694的29项冻结源SHA、4份修改Markdown的101个本地文件链接及git diff --check均通过。首轮链接检查器未处理尖括号路径，修正检查器后通过；未改链接目标。仅新增审计及文档，没有重跑数值测试或DFN。

耦合响应检查点留存：`scripts/template/joule_mj1_7d_response.py`在接受门后复用现有compact cloudpickle保存，核对SHA/重载数组/物理缓存并逐圈发布summary，拒绝周期/边界不保存，同名文件及孤儿检查点目录拒绝覆盖。保存的是边界映射前的DFN末态，记录仍携带已接受boundary_update、机械LAM和provenance，round_trip_verified不等于restart消费者验收。已有38698 M102原生状态的[无求解回放审计](results/7D/degradation_priors/cell_1_wetted_domain/loss_output_regression/response_checkpoint_audit.json)核实186维末态逐元素相同、源SHA/数组未变及拒绝行为；临时约8MB检查点在/tmp内随回放清理，仅小型JSON保留。AST及CLI帮助核查通过，Luna完成只读语义审阅；本次未跑测试套件或新DFN，未证明完整生产者数值执行或实现restart consumer。38704旧产物无检查点，不能借本修复直接续跑或复用已耗尽预算。

该检查点改动的生产调用关键字、审计绑定源码SHA、38694的29项冻结源SHA、6份修改Markdown的169个本地目标和diff-check均核查通过；检查点回放JSON约2KB保留，临时状态已清理。模块规范同步了八候选/双候选已运行的状态与检查点的边界语义，未改变科学合同。

长M区间入口准备：复用原响应CLI，新增固定base/1RPT/99M/101–199的独立purpose与[未批准合同](configs/template/joule_mj1_7d_bounded_trajectory.json)，沿用原科学数值与空间平均修复，固定在RPT200前停止。Luna只负责脚本并已结束；原八候选/双候选范围与预算门保留。主线程复核diff、合同SHA、JSON/AST及[实际未批准CLI拒绝](results/7D/degradation_priors/cell_1_wetted_domain/bounded_trajectory/readiness_audit.json)，退出1且未写科学产物；没有新Slurm、数值运行或测试套件，不声称长区间已通过。新增目录仅README/小型准备审计，配置未授权执行；根索引与双文档已同步，原raw/轨迹/状态未改。

固定基准长区间独立预算已获用户批准，授权来源/1RPT＋99M/4CPU/24h范围已登记；当前批准与7ed0f01准备阶段false合同分别保留，旧核查未改写。提交前模块和CPUcompute实时可用性已核实，尚未据此声称数值完成。

长区间作业已提交为**38705**，CPUcompute/4CPU/24h，[运行记录](results/7D/degradation_priors/cell_1_wetted_domain/bounded_trajectory/README.md)与27项源/8项输入SHA快照已保存；源码a5fe6a2为实际批准配置，安装PyBaMM26.4.3平均文件未改。仅确认提交，尚无99圈完成/接受结论。原29项冻结源SHA未变，模块/范围加载/AST/bash语法/diff核查通过；未新增求解预算或补抽。轮询交同一Luna代理，科学产物仍只保留本机，新增小型manifest和索引纳入Git。

38705运行中首两圈[检查点交接审计](results/7D/degradation_priors/cell_1_wetted_domain/bounded_trajectory/checkpoint_handoff_audit.json)已完成：M101/M102原生检查点SHA匹配，186维状态有限且缓存后数组不变，边界/下一圈handoff/机械LAM/provenance均可重建。原生域→边界目标比例分别为0.9993969301→0.9986513336与0.9986513336→0.9981686806，跨圈目标一致；35项源/输入SHA仍匹配。只读加载产生一项NumPy数组转标量弃用提示，没有数值求解、源改写或新作业；约3KB审计保留，native状态仍本机保存。该时点summary SHA随运行更新，非最终结果证据；尚未实现独立restart消费者或证明99圈完成。

完整目标验收矩阵已写入Workthrough：单电芯范围不再被81颗共享/分层选择误阻塞；明确当前draw942及粗网格技术链的验证范围，7D posterior、整份11D不确定性传播、观测误差/源R口径与完整后续RPT仍未验收。GitHub只读核对发现#15观测依赖所写#13与实际Issue职责不符（#14才是观测/R）；仅登记本地，未外部写入。

7D Torch先验适配已交付：[模块](src/calibration/joule_mj1_7d_prior.py)与[正式测试](tests/test_joule_mj1_7d_prior.py)复用唯一JSON/loader，实现原独立log10三角边际的sample/log_prob/support/mean/variance；显式Generator，原分布float64，不变更全局RNG或物理prior。先捕获缺模块RED，再实现并经审阅补充逆CDF/正确Jacobian/稳定方差对照，最终AST及15项CPU数学/接口检查通过；process_prior兼容sbi0.26.1，实测其float32包装会使部分端点往返越出原float64支撑，严格边界保留。已核对本机Torch2.11.0接口及[对应上游Distribution合同](https://github.com/pytorch/pytorch/blob/v2.11.0/torch/distributions/distribution.py)，没有训练/GPU/DFN或新Slurm。Luna完成后已结束，根/模块文档与README已同步；新增两文件均为活跃7D数学组件及回归，保留，无临时CLI/目录/大型结果。该组件不等于7D识别或posterior交付。

该批收尾核对38705的35项源/输入SHA与38694的29项冻结源SHA、5份修改Markdown的165个本地文件目标及git diff --check均通过。模块约5.5KB、测试约8.9KB均保留；未变更运行依赖，未重复运行已通过且未改的定向检查。

38705终态审计与预算关闭已完成：[报告](results/7D/degradation_priors/cell_1_wetted_domain/bounded_trajectory/README.md)登记43:39、1RPT/52M尝试、M101–151的51圈接受及M152 CC2 IDA_LINESEARCH_FAIL；Slurm COMPLETED/0不表示99圈完成。310个步骤/1550数组与51检查点SHA核对，末态另行读入且186维数组有限未变；最大逐圈Li余额约8e−13 mol，累计−2.082e−11 mol。约408MB原生状态、完整summary/轨迹/日志本机保留，约55KB终态审计与索引选入Git。批准关闭、47次不可复用，原运行配置仍可由a5fe6a2恢复。

数值拒绝的接受前缀报告已修复：15项定向替身检查及真实51条记录无求解回放通过，失败M152保持None/false，未来容量仅51/400、未来RPT/R仍无预测，原summary和失败不改写。基准不存在的指标用unavailable列表，不造零或跨周期相减。Callback原始错误丢失已溯源；修复仅在/tmp隔离检出345a145，5项新测与17项wetted-forward合计22项通过，等待38694终态才集成，尚无新数值验证。审批额度恢复后原通道已成功，先验批次已提交4ad106b；Luna失败监控已恢复，未取消或重提作业。

38694终态已核实并保留[小型终态审计](results/7D/degradation_priors/cell_1_pulse_whole_cell_handoff/terminal_audit.json)：24h TIMEOUT，无summary/trajectory，26行完整stderr与空stdout SHA保留，mode/phase及物理原因未知。预算耗尽，未重提，Luna监控已结束。原29项SHA终态后核查一致，随后将隔离callback补丁集成为9f64827；与已验证345a145两文件逐字相同，无新DFN，临时/tmp worktree在干净且无依赖后删除，可由提交恢复。根模块规范及结果索引已同步，不把原退出码0:0写成成功。

M152独立诊断[入口](scripts/template/joule_mj1_7d_cycle_diagnostic.py)、[10项定向测试](tests/template/test_joule_mj1_7d_cycle_diagnostic.py)、[未批准合同](configs/template/joule_mj1_7d_cycle_diagnostic.json)和[提案索引](results/7D/degradation_priors/cell_1_wetted_domain/cycle_diagnostic/README.md)已可审阅。先缺模块RED，再实现GREEN，保存异常的丢账回归亦RED→GREEN；通过py_compile与10项CPU替身检查，未运行DFN。读取实际M151的源SHA/资格、唯一prior和handoff重建、实际未批准CLI退出1且无科学输出的[准备核查](results/7D/degradation_priors/cell_1_wetted_domain/cycle_diagnostic/readiness_audit.json)通过。源native与旧产物不改，新的两case只提议内部减步次数5/10，等待明确批准；新增目录只保留README/小型准备JSON，正式测试保留，无临时检出剩余或新数值预算消耗。

用户已批准M152固定两case独立预算及5/10唯一数值控制，authorization已登记；模块和CPUcompute实时状态复核通过，尚未据此声称数值完成，旧38705/38694预算保持关闭。

M152诊断作业38708已终态：[报告/审计](results/7D/degradation_priors/cell_1_wetted_domain/cycle_diagnostic/README.md)核实4:18、2 M/0RPT/0M153、两case各6/6及所有接受门，原5也通过，旧故障未复现；不能据此宣布10为修复。30源/11输入/4安装源码SHA、12步骤60数组、2检查点SHA及186维末态核查通过；两case容量差8.56e−10Ah，反应/全锂池余额约4e−13mol。错误分支仅有22项组件/替身证据，本次真实case没有触发错误callback。预算已关闭，原设置的描述性链覆盖未来容量52/400，未来RPT/R仍缺，未生成posterior。

38708执行源c2d943a，清单因第三方包路径假设错误在提交后用inspect补记，post_submission时点与原错误如实保留，源码/输入未变且审计匹配，未重提。summary中输入manifest SHA指父运行38705，非38708自身manifest，两者路径和SHA均已核对。约16.5MB状态/完整summary/轨迹/日志保留本机，约33KB审计与小型索引/manifest选择入Git，未产生需清理的临时检出；Luna终态核验后已结束。

后续RPT耦合放电入口已实现：[forward](src/degradation/joule_mj1_wetted_domain_forward.py)的`run_coupled_rpt_discharge`复用M的局部物理、Li/EC边界及全锂池门，拒绝结果不暴露原生续接对象；显式要求SOC脉冲后满充原生Solution，不从M末态补造。父类允许RPT500放电并返回next_m_cycle=None，M501仍拒绝，500不是EOL。先捕获缺入口/范围RED，再通过50项forward/协议替身检查；审阅追加RPT100+None的绕过回归RED→GREEN，受影响7项、py_compile、diff-check通过。新增仅活跃入口与正式回归，无新目录/临时产物、DFN或预算；真实RPT准备与数值运行仍未验证。

共享[接受态读取器](src/degradation/joule_mj1_checkpoint.py)及正式回归已交付，原固定M152诊断复用它，保持approval先行/两case独立重载。SHA、路径、明确case/cycle、命名事件/局部状态/全锂残差、边界和native保存位置在反序列化前核验，返回待映射Handoff及增量池，不提前remap、不授权新预算。先缺模块RED，pp环境33项定向替身及py_compile通过；真实M151/M152的[无求解消费审计](results/7D/degradation_priors/cell_1_wetted_domain/cycle_diagnostic/checkpoint_consumer_audit.json)通过，186×1状态有限、cache前后不变、源文件未改、跨圈域比例一致。每次重载15次SciPy插值除法RuntimeWarning和定位复读已保留，非插值轨迹全有效声明。关闭预算CLI退出1且无输出；约8KB审计/活跃模块/正式测试保留，/tmp目录自动清理，无新DFN或M153执行。

SOC充入量来源接口已交付：[loader](src/degradation/joule_mj1_ageing_observation.py)与正式测试保留fresh/RPT100–400每模式18项原增量及官方累计净量、行列/SHA和Ah推定单位依据，RPT500 NaN/false mask；原candidate字段/冻结JSON及模型准备假设未改。2项CPU检查先RED后GREEN，py_compile/diff-check通过，真实136个SOC/136个R与冻结JSON完全一致；[约10KB审计](results/7D/degradation_priors/cell_1_pulse_probe/soc_charge_source_audit.json)核实累计式与输入SHA。原表没有逐事件时序，两个倍率的chronology仍未核实，不产出实测时间或升级R口径。新增仅正式测试/附加输出/小型审计，无新目录、raw副本、DFN或训练；测试临时数据已清理，Luna任务结束。

M153–199独立续接准备已完成：[CLI](scripts/template/joule_mj1_7d_coupled_continue.py)、[正式回归](tests/template/test_joule_mj1_7d_coupled_continue.py)、[未批准合同](configs/joule_mj1_7d_continued_trajectory.json)、[Slurm入口](slurm/template/joule_mj1_7d_coupled_continue.sbatch)及[独立目录](results/7D/degradation_priors/cell_1_wetted_domain/continued_trajectory/README.md)。从38708 original_solver/M152 SHA绑定原生态开始，最多47M/0RPT，到199或首次失败停止；保留原科学输入/solver5及门，旧预算不复用。先缺模块RED，13项CPU替身及py_compile通过，含保存异常不丢物理账、唯一周期case可由共享loader选择、物理接受/restart保存分账。真实准备核查6项源输入与4项安装backend SHA匹配，未批准CLI退出1且无summary/输出改写；不含反序列化、候选构造或DFN。module avail先核实后编写sbatch并过bash语法，diff-check通过。新目录只保留README/约4KB审计；正式代码/回归/合同保留，无临时数据或新数值预算消耗，Luna任务已结束；完整执行等待根§7独立预算批准。

本轮收尾的223个本地Markdown文件目标、三份小型审计JSON解析及绑定SHA核查通过。新增活跃模块/正式回归/独立未批准执行合同和sbatch保留；新增结果仅7.9KB消费审计、9.5KB源电量审计、4.3KB准备审计及索引。临时检查目录已自动清理，无raw/数组/原生状态副本遗留，未删除已有运行证据；所有Luna子任务完成。三批已提交5e5af5f/5e81f87/cd83694，续接准备单独提交，均Refs #15，无push或外部Issue写入。

M153–199独立47M续接已获用户明确批准（2026-10-22），authorization登记本次固定范围及原科学设置不变；CPUcompute实时up、gnu9/9.3.0与Miniforge/3可用，squeue无本人活跃作业。此为执行准备证据，尚无新M周期完成结论；旧预算保持关闭。新一轮两个Luna只读审计任务因额度限制失败、没有新增结论或写文件，不将其描述为审计完成。

独立续接已提交为38945，运行源码/授权配置为bcfc487；[32源/11输入/4安装backend清单](results/7D/degradation_priors/cell_1_wetted_domain/continued_trajectory/source_manifest.json)已在单次sbatch前落盘重读核验，接收ID后只补job号，无重复提交。合同批准差异/真实源preflight/AST/bash/diff核查通过，未重复运行未变的13项替身检查。Slurm首查RUNNING/c11/4CPU、2026-10-22 13:35:26启动；当前没有47圈通过声明，依赖保持冻结。Luna监控访问成功，已按用户要求接手只读轮询；完整summary/原生状态/轨迹/日志保留本机，小型清单与索引纳入Git。

观测轴/准备语义只读审计已完成：[约5KB报告](results/7D/degradation_priors/cell_1_pulse_probe/observation_contract_audit.json)以真实M101–152记录重组现有API，未来容量52/400、未来RPT0/4、未来R0/102，全源R0/136；136中34是RPT100锚点。八处历史文字澄清全轴/未来分母，未改旧summary或数值。Methods的fresh电压参考和官方SOC_Data的响应整理作用已交叉核对，后者不读取Retention_RPT；18项老化充入量不是已证实的控制指令，条件重放与前瞻任务须区分。原pulse_probe用RPT100首SOC标签、不是Fresh标签，代理初报经代码核对更正。现有配对API已足够，没有新模块、模型准备/科学合同变更、DFN或训练。两个Luna审计任务结束，38945的32源/11输入保持冻结；新报告及文字保留，无临时文件。

观测合同审计的source/实现SHA、JSON结构、228个本地Markdown文件目标和diff-check通过；未重复测试、未新求解。新增5.2KB报告保留在既有pulse_probe目录，不创建冗余向量模块、CLI或目录，没有raw/数组副本或待清理临时文件。

38945运行中I/O等待及后续恢复已形成[约6.5KB快照](results/7D/degradation_priors/cell_1_wetted_domain/continued_trajectory/runtime_diagnostic.json)：elapsed17:13时job/batch RUNNING/c11/4CPU，summary缺失、两日志空；节点Python处D磁盘等待/0.2%CPU、RSS134404kB，读取约106MB而未写出，home为NFS4 hard。同节点Conda初始化也D，支持I/O等待解释，但具体路径/代码行及NFS故障尚未证实。随后同一job恢复产出，主线程独立核实M153–159七圈各6/6、物理/边界/全锂门及七份检查点实际SHA，快照最后M160/running；Luna后续报告至M166接受，尚非47圈终态。两个1秒只读srun诊断正常结束，没有新增数值调用；登录socket/sstat限制及SSH诊断客户端清理均登记，未取消/重排/重提或改solver/输入。第一次写旧空日志快照的assert因产物已变化而拒绝，后按历史/后续分列记录，没有把旧空日志写成当前事实。Luna继续监控，所有本轮诊断会话已结束，快照/日志保留，无临时诊断进程待清理。

下一阶段名义RPT方法已形成[可审阅提案](results/7D/degradation_priors/cell_1_pulse_probe/README.md#下一阶段名义rpt提案fresh电压代理与两mode完成门)：同一审计现约17KB，补入34个Fresh首行reference-voltage代理、source行列/SHA、跨年龄±34µV稳定性、论文四点1/18/7/5µV匹配与144命名步骤模板；不是精确控制阈值确认。Luna独立复核数值和source语义，另一个Luna确认现forward/loader仅覆盖0.1C放电子段，未执行整个0.5C段却允许nextM；据此将容量观测事件与完整RPT续接作为下一P0合同。RPT100从现11D起点仍余0.1C两步及0.5C72步，当前技术链不重标为新完整源重放。提案开发/数值/训练批准均false，保留source_matched=false及取样时刻资格；没有改运行代码或任何物理值。现有Luna只读审阅已结束，临时PDF渲染图已删除，原文献保留；38945轮询继续。

38945完整47M续接已核验并关闭预算：[终态报告](results/7D/degradation_priors/cell_1_wetted_domain/continued_trajectory/README.md)与[审计JSON](results/7D/degradation_priors/cell_1_wetted_domain/continued_trajectory/trajectory_audit.json)记录COMPLETED/0、44:52、c11/4CPU，M153–199各一次全接受/保存、0RPT/0M200/0重试。32源/11输入/4安装源码与版本、282事件/1410数组、47state SHA、每圈source边界/机械LAM/原生态/provenance一致性及末态186×1共享loader消费核验通过。最大逐圈Li余额6.48398e−13 mol，99圈技术链累计−4.41905e−11 mol，M199容量3.072582807Ah；下一边界比例0.9852517017与待映射原生态分列。末态读取15次SciPy插值warning和完整363行stderr告警保留，各47圈最终solver_error_event/failure字段均null，不把内部告警当最终失败。

基于既有接受记录的未来覆盖为容量99/400、RPT0/4、R0/102（完整R源轴0/136），无新求解或参数真值/适用性结论。初始D等待后同一作业恢复，具体原因未确认；仅有约2.99已分配核小时，TotalCPU/MaxRSS无有效记账，不能当作实测CPU消耗。47份native共387747737B、summary1460268B、npz594723B与日志本机保留，约13KB终态审计/小型索引入Git；未复制raw/状态数组，无临时图或待续接诊断会话。当前批准false及budget_consumed登记，实际CLI退出1并不改原summary/manifest，原批准配置可由bcfc487恢复。Luna监控完成已结束，下一名义RPT方法确认仍待答复；完整7D目标未完成。

本轮终态收尾的230个本地Markdown文件目标、约13.6KB审计JSON、47state及summary/npz/manifest哈希复核通过；当前关闭配置按bcfc487还原核对执行时SHA，其余31源/11输入匹配。无新测试/DFN、原始数据/科学数组复制或未授权清理；小型审计/索引及预算记账保留，临时工具会话和PDF图已清理。

参数桥接正式回归已补齐：[测试](tests/test_li2025_7d_parameters.py)原9 passed/2 failed，失败来自过期fixture缺现行函数键和SEI参考，旧DFN预期被更早严格门拦截。只修正fixture并新增公式依赖/逐键拒绝与输入不变检查，保留故意不完整的DFN参数集；评审追加独立L₀变化和非众数γ₀/k坐标经apply返回值验证后，pp环境18 passed，py_compile与diff-check通过。生产代码/prior/solver/初态/预算均未改，无ODE、Slurm或训练。

[约3KB组件审计](results/7D/degradation_priors/li2025_7d_parameter_bridge_audit.json)另外记录三种适配表达式与本机PyBaMM26.4.3官方函数的符号ID相同，并绑定实现、测试、prior和参考SHA；不是完整Li2025 DFN等价、非25°C模型或7D可辨识性证明。活跃正式测试/小型审计保留，未新增目录、CLI、raw/数组副本或临时文件。Luna已结束，名义电压代理方法确认仍待答复，完整7D目标保持未完成。

该批收尾的JSON/实现与参考SHA、228个本地Markdown文件目标及diff-check通过，既有数值执行源码/输入未改；测试与2980B报告作为活跃回归/证据保留，没有待清理临时文件或额外数值预算。

当前阻塞只读复核确认：工作区在复核前干净，38945为COMPLETED/0:0、47次已耗尽，squeue无本人活跃作业；名义RPT方法提案的开发/数值/训练批准仍false。该方法确认门已连续三轮未解除，独立参数回归已交付，剩余主线不能在未确认准备协议假设下推进；进入等待方法确认的blocked处理，不宣称完整7D闭环完成。没有新测试、仿真、目录或临时产物。

## 2026-11-05 cell 1 7D 候选前向批次 40519/40542/40543

本轮只补登记，不新增求解、测试或预算。新增[批次索引](results/7D/candidate_campaign/README.md)，并把入口挂到[7D 来源审计索引](results/7D/degradation_priors/README.md)。合同仍为 `configs/joule_mj1_7d_candidate_campaign.json`（`execution_approved=false`、`authorization=null`）；实际批准保存在仓库外本机路径 `/home/zxsun/betabattery_run_configs/`，经 `CAMPAIGN_CONFIG` 传入。

- **40519**（pilot，candidate 8）：2026-11-04 14:37:42 提交，FAILED/1:07/c10。RPT100 全部 20 批接受后，持久化回调抛 `ContractError: unsupported accepted-step callback kind: 'rpt_complete'`；`b1185d8`（PR #22）补齐回调，原失败与 179 MiB 产物保留，不重跑。
- **40542**（pilot，candidate 8）：2026-11-05 02:12:03 提交，COMPLETED/33:31/c11，500 圈全轨迹完成。
- **40543**（正式阵列 `--array=8-47`）：2026-11-05 03:32:26 提交，03:32–06:08，**28 COMPLETED / 12 FAILED**。失败候选为 14/17/19/21/23/27/29/30/40/43/44/47，其中 8 个停止于日常 M 循环 `CC2`（0.5C→4.2 V）、4 个停止于 RPT 准备步（`rpt200_0p1c_soc_10_rest2`、`rpt200_0p1c_soc_12_charge_to_reference_voltage`、`rpt200_0p1c_full_discharge_cc_00`、`rpt400_0p5c_soc_11_rest1`），消息为 `IDA_ERR_FAIL`/`IDA_CONV_FAIL`。按 `one_attempt_no_refill` 记终态，不补抽、不回填轨迹。
- 全部候选 `summary.json` 保持 `source_matched=false`、`parameter_truth_available=false`、`verdict_emitted=false`、`likelihood_defined=false`、`scientific_acceptance=false`。28 条完成轨迹是 7D 先验下的前向实现，不是参数真值、模型适用性或可辨识性证据，也不进入 7D posterior 或训练。
- 本批**缺少**此前 7D 作业惯例的 `submission.json`/逐运行源码 SHA 清单；索引据作业时间与合入时间给出可核实的代码基线范围，并明确标注该 provenance 缺口。
- 产物 40519 179 MiB、40542 5.2 GiB、40543 185 GiB，全部本机保留不入 Git；本轮只将索引纳入版本管理候选，未做清理，预算保持关闭。

## 2026-11-06 7D 辨识与后验仿真对比闭环（路线 A）

用户选择路线 A 并授权完成闭环。新增固定 **19 维线性物理摘要**（4 容量检查点 + 3 衰减斜率 + 4 RPT 容量 + 3 个 0.5C 脉冲均值 + 3 个 SOC 跨度 + 2 个 0.1C 脉冲均值，算子 SHA `45b1aea6…`）、逐维 GP 代理（constant×Matern2.5+white）与有界 Metropolis 采样器；`build_source_difference_488()` 从冻结 cell-1 快照生成 source-side 488D，避免用模型预测构造观测。GP 在 42 训练 / 8 验证候选上的验证 RMSE/基线为 **0.441**。

- **辨识 40697**：CPUcompute/c7，COMPLETED/1:05；20,000 步、burn-in 5,000、thin 5，接受率 0.103，保留 2,560 样本。后验均值（log10）：D_SEI −18.190±0.064、Ω_SEI −4.416±0.040、k_dead −6.813±0.369、k_plating −9.609±0.385、LAM_PE −13.591±2.217、LAM_NE −11.505±2.074、k_cr −23.725±0.579。相对先验仅 SEI 两维明显收窄（sd 比 0.10/0.32），dead-Li/plating/LAM 两维基本先验主导。
- **后验前向 40698**：3 个描述性 draw（均值、LAM_PE q10/q90 最近样本行），c7/4CPU；401/402 完成（53:29/53:48），均值 draw 400 在 M 循环报 `stopped_at_m_cycle_failure`。**后验均值不是可行 P2D 仿真点**。
- **对比 40705**（首次 40701 因脚本对部分完成返回 1 被记为 FAILED，已修正）：19 维残差以 working-error 尺度计，RPT400/500 容量 **−2.15σ/−2.73σ**、0.5C 脉冲均值 RPT200 −1.76σ、连续容量 500 圈 −1.04σ，其余 |z|<1.5。闭环成立，但当前模型低估 RPT 容量衰减；只有 2 个完成 draw，“观测落在三点范围外”不等于 coverage 失败。
- 同时修复：`resolve_trained_network_recipe()` 拒绝非法候选数；工件写 `effective_network_recipe`；Cholesky 比较改 `1e-12` 容差；释放门拒绝 `selected_epoch=1`。相关测试 79 项通过。
- 新增[可视化索引](results/7D/simulation_comparison/README.md)：容量/RPT容量、5次RPT Q–V、ΔV、脉冲电阻绝对值与差分、19维残差、后验边际。关键差异：绝对脉冲电阻在 RPT100–400/0.1C/0.5C/17SOC 上恒定低 12.85 mΩ（p10–p90 11.5–13.9，max 残差 2.34）；已用观察级串联合同 `configs/internal/joule_mj1_7d_series_resistance.json` 校正，精确抵消于 target−reference 差分，不改 488D 摘要、冻结数据或 7D 后验；差分后模型 +1–3 mΩ vs 实测 0–0.6 mΩ；Q–V 平台残差约 ±50 mV。results 顶层索引见 `results/README.md`。
- 全部产物保持 `source_matched=false`、`parameter_truth_available=false`、`verdict_emitted=false`、`scientific_acceptance=false`；无 SBC/P2D 验收。索引见 [辨识](results/7D/identification/40697/README.md) 与 [后验前向](results/7D/posterior_forward/40697/README.md)。12 个失败 draw 的仿真阶梯仍待实现（issue #28）。

## 2026-11-06 中等档退役：native/IDAKLU 诊断链与路径规范

用户选择中等档清理 `src/calibration` 与 `src/degradation`。删除退役模块：`joule_mj1_failure_equations.py`、`joule_mj1_ocp_expression.py`、`joule_mj1_idas_error_test.py`、`joule_mj1_idas_nonlinear_diagnostic.py`、`joule_mj1_time_diagnostic.py`、`joule_mj1_plating_projection.py` 及 patch/sha；删除 scripts `joule_mj1_7d_failure_equations.py`、`joule_mj1_native_error_test_build.py`、`joule_mj1_7d_rpt_diagnostic.py`、`joule_mj1_7d_continue.py`、`joule_mj1_7d_rpt_pilot.py`；删除对应 10 个测试、5 个 sbatch 与 12 个 configs；`configs/joule_mj1_7d_simulation.json` 删除 `rpt_batch_diagnostic`、`candidate_trajectory_verification`、`ic_step_context` 三块及 simulation CLI 的三个诊断模式。结果与索引保留为历史证据。

保留并抽取：`src/calibration/joule_mj1_7d_solver_recipe.py` 承接 IDAKLU 36-option 工厂；`scripts/joule_mj1_7d_acceptance.py` 承接 accepted-step 持久化；`joule_mj1_idaklu_diagnostic.py` 保留为主线 failure context，移除 native reader 分支。Stage B-F/EOL 骨架未动。

路径规范：新增 `src/project_paths.py`；主线 CLI 统一 `--data-root`/`--results-root`，默认 `BETABATTERY_DATA_DIR`/`BETABATTERY_RESULTS_DIR`，否则项目内 `data/`、`results/`；`/data/lab` 硬编码默认移除，改由 `BETABATTERY_LAB_SIMULATION_ROOT` 或 `--lab-root` 显式提供。恢复任意退役文件：对其父提交执行 `git checkout <parent> -- <path>`。


## 2026-11-07 单 RPT 辨识（RPT400 + 逐圈容量历史）

新增 `--rpt-cycle` 单 RPT 模式：从固定 19 维算子取子集（RPT200/300/400/500 分别 10/11/11/8 维），输入为逐圈容量历史 + 该 RPT 的容量/0.5C 脉冲均值/SOC 跨度/0.1C 脉冲均值；RPT100 锚点固定。GP 泛化到任意摘要维数。作业 40811（CPUcompute，0:38，2,559 样本，GP 验证 0.396）：SEI 两维仍明显收窄（sd 比 0.15/0.50），cracking 0.71；dead-Li/plating/LAM 两维 sd 比 0.86–0.94，仍先验主导。与 40697 相比均值几乎不变，额外 RPT 主要收紧 D_SEI/Ω_SEI/k_cr 约 26–35%。结论：一个 RPT + 逐圈容量历史可复现同一约束子空间，但不能辨识 LAM 分配或镀锂/dead-Li 动力学；仍为描述性条件后验。索引见 `results/7D/identification_single_rpt/40811/README.md`。

## 2026-11-07 配置合同收敛与探针隔离

按用户要求把 11D/7D 有效合同各固定为 4 个顶层文件：11D 为 `sbi_0p1c_{simulation,prior,posterior,closed_loop}.json`，7D 为 `joule_mj1_7d_{simulation,prior,posterior,closed_loop}.json`。被冻结数据集/工件 SHA 绑定的字节块保留在 `configs/internal/`（15 个），历史路径由 `src/project_paths.resolve_config_path` 解析；`joule_mj1_7d_posterior.json` 与内部块中的旧路径字段未改写，避免破坏绑定。Stage B–F 的 `degradation_config.json`、`rl_lifecycle_config.json` 保持 `defined_not_implemented`。

6 个探针合同（pilot、response、coupled_response、bounded_trajectory、cycle_diagnostic、spatial_average_regression）移入 `configs/template/`，该目录共 24 个历史/探针配置。对应 11 个探针脚本、3 个测试、10 个 Slurm 入口分别移入 `scripts/template/`、`tests/template/`、`slurm/template/`；新增 `src/template/README.md` 定义隔离规则。`scripts/joule_mj1_7d_evidence.py` 承接 `_record/_save_solution/_publish/_save_accepted_response_state`，使主线 `scripts/joule_mj1_7d_acceptance.py` 不再依赖探针脚本；active 代码经检索无 template 引用。

`configs/AGENTS.md` 重写为顶层有效合同、internal 字节块、template 探针与命名/引用规则四层；根 `AGENTS.md` 增加 template 隔离规则。验证：全量 `pytest` **1109 passed**（196 s），`git diff --check` 通过；无新数值预算或科学结论。

## 2026-11-08 移除 SHA/审批门控，结果分 11D/7D，模型集中 model/

按用户决定，active 训练/仿真路径移除 SHA 绑定、`execution_approved`、`budget_consumed`、`training_release_allowed`、`posterior_execution_authorized`、审批/授权字段和 release precheck；保留物理有效性、有限性、库存、协议事件检查。配置中的 `*_sha256`、`approved`、`authorization`、`training_execution`、`training_release` 等字段已删除；`configs/AGENTS.md` 与根 `AGENTS.md` 同步改写。

结果目录重排：`results/SBI_0.1C/` → `results/11D/`；`results/joule_mj1_7d_*/` → `results/7D/<去前缀>/`；`results/degradation_priors/`、`degradation_calibration/` → `results/7D/`；VITO 与旧 SBI → `results/legacy/`。模型权重集中到 `model/11D/SBI_0.1C/estimator.pt`、`model/7D/40543_40614_splitA_t54/{low,base,high}.pt` 和 `model/7D/invalid_epoch1_40511/`；`results/` 训练目录只保留日志、配置和 pairing README。11D 权重由 `results/11D/training.progress/checkpoint.pt` 的第 200 轮 `network_state_dict` 恢复，原因是迁移期间测试覆盖了已移动的模型文件。

代码改动：`sbi_0p1c_training`/`joule_mj1_7d_training` 不再检查审批和工件哈希，模型写入 `model/`；`Sbi0p1cPosterior.load` 支持从 `model/11D/SBI_0.1C/estimator.pt` 加载；7D posterior 保存/加载把权重与 provenance 分离；simulation/campaign/identify/real-identification/closed-loop 移除执行门和 source/artifact 哈希比对。训练入口 `scripts/joule_mj1_7d_train_release.py` 改为 `scripts/joule_mj1_7d_train.py`，Slurm 入口同名更新。

测试删除或改写仅覆盖门控/SHA 的用例，保留物理/数值行为检查；全量结果见本次提交。没有新增数值预算或科学结论。

随后按用户决定执行结果清理：`results/` 下 142,211 个 JSON 移除历史 SHA 与审批字段，共删除 576,349 个键；4 个零字节 JSON 一并删除。保留输入/输出路径、科学指标和失败记录；键级验证 0 残留、0 解析错误。清理日志在本机 `scratch/results_sha_cleanup_20261108/`。

低风险结果清理：删除 `native_build/` 下 14 个 `source`/`build`/`CMakeFiles` 中间树，回收约 1.56 GB（1.7 GB → 26 MB）；保留 build manifest、logs、capture、prefix 和 terminal audit。代码层同步把 `joule_mj1_checkpoint.py` 的 `_check_sha_value`/`_read_verified` 改为不校验、哈希参数改为可选，并移除 RPT200 Fresh 参考和 material-porosity base 的硬编码 SHA 比较；`joule_mj1_protocol.py` 不再要求 Fresh 参考 `source.sha256`。

## 2026-11-08 相邻 RPT 区间 7D 辨识 pilot

新增 `src/calibration/joule_mj1_7d_interval.py` 和 `scripts/joule_mj1_7d_interval_identify.py`：输入为相邻 RPT（200→300、300→400、400→500）的 0.1C 完整放电 Q–V 曲线、其归一化容量网格上的电压差、RPT 容量变化和 RPT 间逐圈容量历史；输出为 7D log10 后验。已核实发布数据没有逐圈完整 Q–V，因此未重建该通道；候选只保留 `rptN_batch_18_step_0` 的 0.1C 放电，早期误用 batch 0（充电段）已纠正。11D 参数暂未进入候选训练特征，因为候选级 11D 摘要未存储。

cell 1 pilot（2,000 步、600 burn-in、thin 2，700 样本，接受率 1.45%）：七维 q95−q05 均 ≤0.46 decade，`range_within_one_decade=true`。替代验证 Q–V RMSE 约 9.5–10.3 mV，但 RPT 容量变化 RMSE 0.035–0.066 Ah、逐圈容量相对 RMSE 1.8%–2.4%，超过暂定 0.02 Ah/1% 判据，`surrogate_validation_passed=false`、`p2d_closed_loop_validated=false`。结果索引见 `results/7D/interval_identification/pilot_cell1/README.md`；未言科学验收。

补充 11D 特征：`scripts/joule_mj1_7d_interval_11d_cache.py` 用 11D posterior 对 51 个候选的 204 条 RPT 0.1C 曲线各取 50 样本，均值和 std 缓存到 `results/7D/interval_identification/11d_cache.json`，0 错误；区间特征扩展为 55D（相邻 11D 均值、差值和原 22D）。同一 cell 1 pilot（1,500 步、500 burn-in、thin 2，500 样本，接受率 1.93%）：七维范围仍 ≤0.46 decade；Q–V RMSE 9.5–10.3 mV，容量变化 0.035–0.066 Ah、逐圈相对 1.8%–2.4%，判据仍未通过。11D 特征对均值和误差影响很小；索引 `results/7D/interval_identification/pilot_cell1_11d/README.md`。

真实 P2D 验证：Slurm 40839（CPUcompute，3-task array）运行 3 个选定 draw。draw 400 在 M 循环失败（完成 RPT200/300）、draw 401 在 RPT400 后 NODE_FAIL、draw 402 在 RPT300 报 IDA_CONV_FAIL（完成 RPT200）。已完成 RPT 的局部 Q–V RMSE 24–27 mV，但容量低 8.7%–15.9%；无 draw 完成 500 圈，`p2d_closed_loop_validated=false`。报告 `results/7D/interval_identification/pilot_cell1_11d/p2d_validation.json`。前两次提交 40830/40833/40836 因结果清理后代码仍读取 `files_sha256`、旧 `degradation_priors` 路径和 `Cell1RPT10011DDraw` SHA 校验而失败，已修复（83cc3bf）。

仿真错误来源检查：后验均值在 D_SEI、LAM_NE、k_cr 三维超出 50 个成功候选的模拟范围，属于 GP 外推；IDAKLU 在 M 循环/RPT 全放电报 `IDA_CONV_FAIL`。硬支撑域约束会使后验堆在边界（`pilot_cell1_support`，七维宽度均为 0），不可用，已撤回该约束，改为报告 `simulated_support_sample_fraction`。成功候选 55（40614）完成 500 圈，RPT200–500 Q–V RMSE 18–23 mV、容量相对误差 0.43%–0.67%，作为 MSCC 的稳定 P2D 基线，索引 `results/7D/mscc_baseline/`。`joule_mj1_7d_posterior_forward.py` 现拒绝模拟支撑外的 draw，避免再提交无证据的外推仿真。

物理噪声与脉冲特征版本：特征噪声改为物理尺度（0.01 Ah、0.03 V、0.01 relative、0.5 log10、0.005 Ω），并加入 RPT 脉冲 span/变化特征；后验支撑内样本比例 61.4%–67.8%，替代验证通过。Slurm 40854 用 3 个支撑内后验样本跑完整 500 圈：draw 400（最接近候选 55）通过，RPT Q–V 平均 RMSE 19.0 mV、最大容量相对误差 0.3%；draw 401/402 完成但容量误差 2.6%/3.2%，`p2d_closed_loop_validated=false`（全 draw 判据），`validated_draw_ids=[400]`。后验 90% 范围在 LAM/plating/k_cr/k_dead 仍超过一个数量级，全 7D 范围判据未过。闭环状态汇总见 `results/7D/closed_loop/README.md`。工程闭环完成：辨识→支撑检查→完整 P2D→Q–V/容量比较；科学全 7D 辨识受数据限制未完成。

## 2026-11-08 相邻 RPT 局部 7D 闭环（cell 1）

在 63D pilot 基础上把区间特征扩展到 95D：两端 RPT 绝对容量/容量差、10 点归一化 Q–V 起止/差值、20 点逐圈容量、区间长度、相邻 11D 后验均值、脉冲 span/变化。全局物理噪声 GP/MCMC（`pilot_cell1_hires_abs`，1,500 步/500 burn-in/thin 2）仍不能识别弱维：90% 宽度 D_SEI 0.304、Ω_SEI 0.161、k_dead 1.082、k_plating 0.667、LAM_PE 5.112、LAM_NE 4.454、k_cr 1.530 log10，`range_within_one_decade=false`。

新增显式局部 trust-region 模式：`scripts/joule_mj1_7d_interval_identify.py --anchor-candidate 55 --anchor-width 0.4`，采样域为注册 prior ∩ 候选支撑 ∩ 锚点 ±0.4 log10，结果标记 `posterior_kind=local_trust_region_around_validated_p2d_anchor`、`global_identification=false`。`pilot_cell1_local55` 的 7D 90% 宽度 0.114/0.075/0.355/0.256/0.373/0.217/0.494，`range_within_one_decade=true`。

Slurm 40866 验证锚点候选 55、局部后验 draw 410（row 393）、draw 411（row 394）：三者均完成 500 圈，RPT Q–V 平均 RMSE 18.9–19.0 mV，最大容量相对误差 0.67%/0.44%/0.81%，通过 30 mV/1%。draw 412（row 392）在 M490 报 `IDA_ERR_FAIL`，无 RPT500；保留为 support 限制。`p2d_validation.json` 记录 `p2d_closed_loop_validated=true`（已完成 draw 定义）、`all_completed_draws_pass=true`、`all_selected_draws_completed=false`。

同时修正验证指标：`capacity_delta_rmse_ah` 改用特征索引 2（`rpt_capacity_delta`），并用同 seed 重跑确认样本矩阵逐字节一致后回填两个 summary。新增 `select_local_draws` 与局部 selection；GP 拟合支持 `n_jobs` 并行。边界不变：这是局部 refinement，不是全局 7D 参数真值或可辨识性验收；`parameter_truth_available=false`、`verdict_emitted=false`、`scientific_acceptance=false`。

## 2026-11-08 文献数量级 prior 情景完成全局 7D 逐维判据

`pilot_cell1_11dnoise` 把相邻 11D 特征噪声从统一 0.5 改为实际 posterior std（start/end；delta 平方和），全局注册 prior 下 k_dead/k_cr 收窄到 0.898/0.871 decade，但 LAM_PE/LAM_NE 仍 5.010/4.643；候选特征线性敏感性显示 LAM 每 decade 对容量/Q–V 的响应远低于噪声/模型偏差，数据本身不足以识别 LAM。

新增独立 `--lam-prior-width 0.5` 情景：k_dead、LAM_PE、LAM_NE、k_cr 使用 Li2025 Table-3 众数 ±0.5 decade 三角 prior，其余保持注册 prior；注册 prior 文件未改，结果写 `prior_scenario=lam_kcr_mode_plus_minus_0.5_decade`。`pilot_cell1_lamprior` 的 7D 90% 宽度 0.374/0.184/0.582/0.736/0.442/0.553/0.285，`range_within_one_decade=true`，支撑内样本 33.6%。

Slurm 40881 验证 3 个支撑内、最接近后验均值的样本（candidate 420/421/422，row 372/132/94）：3/3 COMPLETED，RPT Q–V 平均 19.0 mV，最大容量相对误差 0.47%/0.50%/0.59%，`p2d_closed_loop_validated=true`、`all_completed_draws_pass=true`、`all_selected_draws_completed=true`。这是 prior-limited 的全局结果，不替代注册宽 prior 下的不可辨识性结论，也不是参数真值或机制等价验收。新增 `--lam-prior-width` CLI 与 `supported_posterior_nearest_mean_rows` 选择方法；局部锚点运行 `pilot_cell1_local55` 的候选 55/410/411 仍保留为独立证据。

## 2026-11-08 相邻 RPT 7D 主线与 identity 参数化

已将当前目标同步为逐 cell/相邻 RPT 区间的 7D 辨识：11D SBI 为无真值初态，100 圈候选轨迹，后续通用条件模型，以及全部 cell/区间终点 Q–V/容量验证。根/局部规范明确禁止强绑定、SHA、门禁与过度防御性开发/验证；根 README 收拢当前入口，历史证据仍在 results/索引与本文件。

通用实现：`joule_mj1_rpt.run_nominal_rpt`、`joule_mj1_trajectory.run_nominal_trajectory(start_rpt_cycle=...)`、`joule_mj1_7d_simulator.simulate_interval_candidate`。批次带本 cell/协议历史，任意已存 RPT 可作为 SBI 参数初态锚点；forward 结果不再一律写 cell 1。独立 Fresh loader 读取指定 cell 的 F 文件，不依赖 SHA 或历史作业。旧 cell-1 函数名兼容同一实现。

入口：`scripts/joule_mj1_7d_interval_pilot.py`、`slurm/joule_mj1_7d_interval_pilot.sbatch`；配置是现有 simulation 合同的 `interval_pilot`。cell 2、DMMMD、RPT400→500 的 D 区间，7D 注册 prior 众数作技术控制；起点 posterior mean 与机理隐态/储液池假设均显式记录。终点指标包含完整 CC+CV。结果入口：[区间 pilot](results/7D/interval_pilot/README.md)。

验证：366 项相关组件回归通过，RPT 合同既有消费者 21 项通过；Python 编译、Slurm bash 语法、两份修改配置解析、README/新区间索引本地链接及 diff-check 通过。实际作业 40957 已 COMPLETED/0:0（CPUcompute/c5，13分59秒）：D401–500 全部100圈，每圈6步；RPT400条件尾段20批/74步，RPT500完整38批/144步。终点Q–V RMSE 27.10 mV通过30 mV，容量3.214448 vs 3.020289 Ah，相对误差6.428%未通过1%；当前候选不满足联合标准。起点容量已偏5.108%，不能把终点误差完全归因7D。区间模拟/观测容量下降分别1.476/39.343 mAh。尚未训练通用条件模型、执行全部 cell/区间或证明参数真值。

本轮文件保留：修改的 src 为唯一可复用实现，scripts/slurm 为区间 pilot 入口，tests 保留活跃 D/H 和完整 CC-CV 回归；`results/7D/interval_pilot/` 保留逐步 JSON/NPZ 和失败证据，不复制 raw/模型权重。原有可视化删除与 `.claude/` 用户改动未覆盖。未创建新 scratch 依赖；四个 /tmp 一次性编辑脚本已删除。新区间运行321文件、约15.6 MiB，保留全部复现证据。


## 2026-11-08 GPT-6-Luna / max 并行执行工作区交付

用户已确认容量开发阈值10%（Q–V30mV），并授权主会话仅中转/决策、执行交给GPT-6-Luna / max。已创建`.claude/worktrees/7d_interval_data`、`7d_interval_model`、`7d_interval_validation`三个Git工作树；各自根AGENTS含角色、目标、文件所有权、数据接口与交付要求，根README登记本地入口；目录索引在`.claude/worktrees/README.md`。旧7d-closed-loop保留。三个Luna/max执行者已实际启动，具体功能交付与验证待其回报，不标为已实现/已训练。

## 2026-11-08 相邻区间模型/数据/验证并行开发中间状态（非最终验收）

- 主根文档已按当前确认进展更新：[项目概览](README.md)、[工程规范](AGENTS.md)、[校准规范](src/calibration/AGENTS.md)、[配置规范](configs/AGENTS.md)、[模型索引](model/README.md)及[工作记录](Workthrough.md)。模型与逐区间验证代码状态均为experimental；共享区间模型未训练、未产出权重和真实posterior。
- 模型worktree报告45项组件检查通过；验证worktree报告11项通过。两组都是各自隔离工作树的验证结果，不是主根整合后的回归。验证实现整合后增加了excluded汇总用例，并按数据接口将ready解释为输入可用、forward_dir的实际JSON/NPZ与named event决定轨迹是否完成；最终检查尚待data/campaign/pilot整合完成后运行。
- 当前data catalog快照expected=324，ready=320，excluded=4。四条为cell67/74/75/78的100→200区间，RPT100因`capacity_reset`/`nonzero_capacity_start`且无有效11D起点被排除；四key仍保留在expected集合，缺少轨迹会计入incomplete。当前data/campaign/pilot仍在收尾，不记录为最终交付。
- 开发判据为终点Q–V RMSE≤30mV、容量相对误差≤10%，起点偏差/容量变化量误差并列展示；既有1%历史结果保持原样。用户把SBI初态误差作为继续开发的工作前提，没有进行新误差分解实验。
- 40957只读后处理（历史summary未改）：终点RMSE 27.098594mV、容量相对误差6.428491%；起点容量偏差5.108211%；模拟/观测容量变化−1.476408/−39.342940mAh，变化差37.866533mAh。该单区间通过新开发判据不说明因果或参数真值，也不构成81×4全范围验证。
- 目前没有正式模型训练、没有新Slurm数值作业，也没有完整324区间数值完成结果。临时40957 CLI输出使用`TemporaryDirectory`并已自动清理；没有新增稳定运行产物或复制/修改40957历史结果。

### 2026-11-08 数据/campaign/pilot主根整合进展（未做最终联合验收）

- data侧 dataset/campaign CLI、Slurm worker、pilot入口与3项对应测试已进入主工作区。主会话报告主根相关回归11 passed（含`test_joule_mj1_7d_interval_validate.py`），编译/bash/JSON/scoped diff检查通过；未做真实DFN、SBI或模型训练。工作目录未生成正式全量dataset.npz运行产物。
- catalog JSON接口要求expected_keys保留全部324条，interval status `ready`只表示源输入完整，候选完成位于`candidates`，`forward_dir`仅在明确选择后写入。数据index内feature_names和dataset.row_order一起定义模型输入/数据行映射，NPZ包含candidate_id。模型loader的默认索引名与真实存储格式正在最终确认。
- 当前catalog快照320 ready、4 excluded；4个excluded为cell67/74/75/78的100→200，RPT100 `capacity_reset`/`nonzero_capacity_start`且无有效11D起点。excluded保留在expected keys和summary，不通过删除key或当前available子集宣称全范围完成。
- 主根联合测试及按完整324 index进行的CLI后处理测试尚待模型执行者确认loader接口后运行；届时仅在临时目录显式选择cell2/400→500的40957作为一个forward_dir，其余未选与excluded保持原状态，不修改40957原产物。

## 2026-11-08 相邻区间开发流程主根相关验证完成

- **编译/语法/合同：** 16个相关Python文件`py_compile`通过；campaign/pilot两个SBATCH的`bash -n`、4份相关JSON解析及5个CLI `--help`通过。
- **联合pytest：** 13个相关测试模块 **236 passed/10.27s**，覆盖dataset、campaign、pilot、model/index loader、validation、旧验证兼容及受影响的simulator/RPT/trajectory/forward路径。模型45项与验证11项worktree结果仍标为worktree验证。
- **全范围CLI联测：** 在`TemporaryDirectory`生成324-key catalog（320 ready/4 excluded），只显式选择cell2 400→500的40957轨迹。该区间通过30mV/10%开发判据；汇总completed=1、passed=1、missing=323、excluded=4，`all_cells_intervals_complete=false`。临时index/报告已自动清理，40957原产物未改。
- **范围限制与记录：** 没有正式candidate数据集/模型权重、正式训练、新Slurm数值作业或全域数值验证；用户把SBI初态误差作为工作前提，但没有新增误差分解实验。链接检查覆盖8份文档、245个本地链接；23处预存历史断链指向已退役文件，按主会话决定保留。本轮未做范围外清理。


## 2026-11-08 正式执行授权与Luna额度阻塞交接

已保存用户确认：正式P2D/训练获授权，首批320可用区间×8=2560固定尝试、不补抽，开发判据10%/30mV；保留GPT-6-Luna/max执行，不改用其他模型。三个执行者因服务端usage limit停止，本轮尚未提交正式阵列/训练，也未生成正式训练集。GPU c1的现有pp/cu128小算子兼容性已由model执行者实测通过；其端点SBI函数和训练SBATCH仅在model worktree保留，未整合/完成本轮测试。data批次规划和validation新CLI仍待续接。

具体配置、部分修改、资源事实与恢复顺序见Workthrough的“正式P2D与模型训练”条目。当前没有自动唤醒/重试任务；后续续接不重复询问已确认的执行授权与首批规模。未修改原40957产物或其他用户Slurm作业。

## 2026-11-08 正式P2D/训练授权后续接状态（进行中）

- 用户确认首批320个ready区间×8候选=2560固定尝试，失败不补抽；4 excluded仍留在324个expected范围。正式模型训练和P2D闭环已授权，开发判据10%/30mV与既有prior/solver不变。
- GPT-6-Luna/max额度已恢复并继续。B已验证c1 CUDA 12.8 wheel与GPU执行路径、端点SBI helper和interval train SBATCH；仅为兼容/入口证据，无正式训练artifact。A正在组装2560 task plan及首三条M/D/H实跑；无完整dataset.npz/collect job id时不提交后续训练。
- validation worktree新增query/selection闭环CLI：从完整interval_index和11D summary读取实际start/end观察及协议生成433D inference query与row_order；按显式selected key输出真实posterior draw_index0 candidate_spec和独立P2D candidate root路径；`--selection`只作为summary overlay，不改训练index/dataset。worktree定向测试14 passed；实际只读catalog query生成320×433矩阵、保留4 unavailable/excluded。没有使用未训练模型抽样、没有运行P2D、没有提交作业。
- 后续依赖为候选campaign→SBI endpoint features→collect→GPU train→真实query/infer→draw0独立P2D→全324 expected汇总。A/B各自的worker/训练入口由相应owner维护，validation不重建调度框架；候选根与训练根分离，posterior验证候选不collect回训练集。

## 2026-11-08 相邻区间真实query与posterior候选spec接口

- validation worktree新增[query/selection CLI](scripts/joule_mj1_7d_interval_closed_loop.py)：`query`由只读catalog index、观察Q–V/容量、起终11D posterior summary及协议构造433D真实query和row_order；`select-draws`从显式selected_keys对应的posterior samples选择实际`draw_index=0`，导出A `run-candidate`字段兼容的JSON specs和`selected_draws.json` overlay。posterior验证输出根与训练candidate root分离，CLI不收集数据、不写回训练dataset/index。
- [验证库/CLI](src/calibration/joule_mj1_7d_interval_validation.py)增加overlay读取；expected keys始终由原`interval_index.json`提供，4个excluded保留，未选ready与缺输出保持missing/failed。只在完整CC-CV命名事件和逐项30mV/10%通过后计pass。
- worktree `test_joule_mj1_7d_interval_closed_loop.py`、validation和旧compat测试共14 passed；源码编译通过。真实只读catalog query smoke为320行×433维、4条unavailable，输出临时清理。代码已同步主根；主根整合后的定向回归与query smoke随后执行。
- 正式 P2D/训练的首批范围已由用户批准（320×8=2560、失败不补抽），但A task table/候选批次与正式dataset尚在续接，interval model artifact尚不存在；没有抽取未训练模型posterior，也没有提交P2D/训练作业。

## 2026-11-08 正式posterior→P2D闭环接口续接（尚未提交正式训练/P2D）

- A已生成计划`results/7D/interval_campaign/formal_seed7_8_per_interval/candidate_plan.{json,npz}`：320 ready×8=2560固定prior任务、失败不补抽；4个excluded仍保留在324 expected中。正式task表分层dev/val/test=1816/368/376，M/D/H=864/864/832；代表task IDs为0/56/88，剩余2557候选数组块1001/1001/555，块间afterany。当前未提交array/无candidate.json/dataset.npz。
- query/selection入口已进入validation worktree及主根：observed endpoint Q–V/capacity和起终11D posterior means生成433D query/row_order；explicit selected keys输出实际posterior `draw_index=0` candidate specs（字段与A task row一致）和selection overlay。posterior candidate root与训练root分离，未collect回训练dataset；`validate --selection`仅临时覆盖显式forward_dir，expected_keys仍读取原324范围。
- worktree定向14 passed；主根对应14 passed/3.25s、编译通过。实际只读query smoke生成320×433矩阵/4 unavailable keys，临时目录自动清理；没有未训练模型抽样、P2D、训练或Slurm提交。
- plan存储检查因lab路径在节点上落到`/`而回退results；可用约20.7TB，计划预估candidate约47.1GB+5GB reserve，属于估算不是实测输出大小。B的c1 GPU测试与train wrapper已准备；正式依赖为array终态→collect→afterok GPU train→query/infer→draw0 posterior specs→独立P2D array→afterany全324汇总。A需接收posterior spec task rows后由主会话串接Slurm依赖。

## 2026-11-08 campaign接口及CC/CV Q边界诊断修复

主根已整合`src/calibration/joule_mj1_7d_interval_dataset.py`、`scripts/joule_mj1_7d_interval_campaign.py`、`scripts/joule_mj1_7d_interval_pilot.py`、关联tests与`configs/joule_mj1_7d_simulation.json`中的`interval_campaign`块；没有覆盖B-owned SBATCH或C-owned validation源码。formal plan和candidate table原样保留，路径`results/7D/interval_campaign/formal_seed7_8_per_interval/`。

新增公共`concatenate_cc_cv_discharge_steps(step_results, *, boundary_tolerance_ah=1e-12)`：要求每段容量严格递增；仅在相邻CC/CV event共享点范围内合并≤1e−12Ah差，记录边界delta，绝不排序/裁尾/offset掩盖大跳变。pilot accepted batch现先保存NPZ，再独立try/catch完整endpoint Q–V comparison；comparison或SBI feature错误写入diagnostic，不会停止后续100圈P2D。campaign使用该输出Q–V送同一11D SBI摘要API；SBI失败保留P2D终态并单独标feature failure。C validation reader的复用建议已转主会话/C，等待其owner整合。

验证：data worktree 17 tests通过，主根集成后17个data/campaign/pilot tests通过，含task-plan/array-offset/afterany、多候选采样与in-place collect；主根加既有interval_validate兼容共19 passed。Python编译、相关CLI帮助、JSON配置解析和scoped diff-check通过。对原41006/M0和41007/D56已保存CC/CV数组做只读后处理，QV比较现可完成（37.659mV/3.214006Ah及28.662mV/3.216607Ah）；两段共享边界均为−4.440892098500626e−16Ah，段内严格递增。原任务终态/失败记录不修改、不重跑。41008/H88最后检查仍RUNNING并运行启动时旧代码；B提交array 41009–41011，等待首三条作业依赖。尚未生成正式`dataset.npz`、训练权重或完整区间结果。


## 2026-11-09 相邻区间 posterior 诊断与 11D 索引错配

已完成 GPT-6-Luna/max 只读诊断，结论与 34 项指标表、4 个 solver 失败证据见[区间 posterior 诊断索引](results/7D/interval_posterior/formal_seed7/README.md)。对照 11D producer 的排序规则与 source_member 后确认：320 个 ready interval 起点中 319 个被 builder 错配到其他 cell/RPT；38 个 summary 执行失败或 criterion failure 中 37 个使用错源起点，唯一同源项 cell 1/RPT100→200 仍有 Q–V 超限。原 summary 为 316 completed、282 pass、30 Q–V fail、4 capacity fail、4 execution fail、4 excluded；这些数值保留为错配输入下的历史描述，不能证明 SBI 初态误差或当前主线完成。只读核查并检查了来源映射和带符号容量恒等式；本次未改代码、历史 summary 或模型权重，未运行新 P2D/训练作业，也未新增临时文件。

## 2026-11-09 修正版区间 posterior / P2D 误差诊断

修正版结论、24项同网格误差表和3项缺batch执行链见[corrected posterior README](results/7D/interval_posterior/formal_seed7_corrected/README.md)。按旧metrics的cell/RPT/source_member复核后，320个ready起点及query起止11D特征均与同源posterior mean匹配；324 expected保留4 excluded。summary为317 completed（293通过、24终点Q–V超限）、3执行失败、4 excluded；24项容量判据全部通过，终点Q–V判据均失败。训练artifact使用2540行，best epoch 8；三项IDA故障最终均因未写出accepted 0.1C full-discharge batch而以`FileNotFoundError`结束，现有证据不足以确认更深物理根因。原始summary、候选轨迹、日志、训练权重保留；本轮仅读取既有产物、写入corrected README及双文档，无源码/config变更、新仿真/训练/采样或临时文件，未删除科学证据。

## 2026-11-09 7D 闭环验证图表

新增唯一薄绘图入口[`joule_mj1_7d_interval_visualize.py`](scripts/joule_mj1_7d_interval_visualize.py)，基于corrected run既有summary/trajectory、同源11D重放与观测Q–V生成3张PNG和3页PDF；图表与口径见[corrected posterior README](results/7D/interval_posterior/formal_seed7_corrected/README.md)。范围覆盖81颗Joule-adapted cell及development/validation/test，不称外部盲测；324 expected/4 excluded和失败分母均保留。经py_compile、`--help`、默认路径生成、PDF页数和人工图像核对；未运行P2D、训练或采样。plot worker只在临时系统目录无写入，py_compile的两个`.pyc`已删除；未删除或改写任何原始科学产物。

## 2026-11-09 11D/7D 标准链清理

按用户确认的范围收束代码、配置与结果：

- **代码**：保留 11D 标准入口 `scripts/sbi_0p1c.py`、`run_sbi_0p1c_{simulation,training,closed_loop,real_identification,dfn_pilot}.py`；保留 7D 标准入口 `scripts/joule_mj1_7d_interval_{campaign,pilot,train,infer,closed_loop,validate,visualize}.py`。删除旧 GP/MCMC 7D 线：`joule_mj1_7d_{identify,posterior_forward,posterior_compare,select_posterior_draws,simulation_comparison,campaign,calibration_flow,evidence,acceptance,dryout_audit,lithium_audit,log_governor_smoke,observation_manifest,simulate,train,interval_11d_cache,interval_identify}.py` 及 `src/calibration/joule_mj1_7d_{gp,summary,training,training_release,posterior,calibration_flow,campaign,observation,series_resistance,solver_recipe}.py`，连同对应测试与 Slurm。
- **配置**：删除 `configs/internal/joule_mj1_7d_{calibration_flow,candidate_campaign,identification,observation,series_resistance}.json`；顶层保留 11D/7D 各四合同，`internal/` 只留标准链依赖。
- **调用**：`interval_campaign` 直接调用 `calibration.joule_mj1_7d_interval_runner.run_interval_candidate`，不再 import pilot 脚本；`interval_pilot` 仅为同一 runner 的薄 CLI wrapper。
- **结果**：删除清单见 `scratch/results_cleanup_20261109/deleted_paths.txt`；保留 corrected 区间链、`interval_pilot`、`degradation_priors`、`source_audit` 与 11D 标准证据；`results/README.md`、`results/11D/README.md` 已更新。
- **验证**：`compileall` 通过；定向区间链测试结果见下一条记录。未重新运行 P2D、训练或 posterior。
