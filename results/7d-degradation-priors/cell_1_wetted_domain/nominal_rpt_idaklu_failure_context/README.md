# IDAKLU REST1 失败状态诊断

## 状态与入口

代码与无求解验证已完成，本次独立数值作业额度已获用户明确批准；**39150已最终状态FAILED/1:0**，CPUcompute/c10/4CPU，运行6分10秒（21:20:00–21:26:10集群本地）；真实原生失败上下文已捕获，作业额度已关闭、未用步骤不可复用。执行源码`f48f4bb`及57源/33输入/9安装源码和扩展二进制SHA见[提交清单](../nominal_rpt_idaklu_failure_context_submission.json)。复用[原单批CLI](../../../../scripts/joule_mj1_7d_rpt_diagnostic.py)与现有Slurm，约定为[joule_mj1_7d_rpt_idaklu_failure_context.json](../../../../configs/joule_mj1_7d_rpt_idaklu_failure_context.json)。准备报告位于父目录，运行输出拒绝覆盖。

前次[39149对照](../nominal_rpt_solver_comparison/README.md)在REST1报IDA_CONV_FAIL；其作业额度已关闭，原summary只保存异常文本及成功首CC步骤，未保留失败REST1的原生状态。当前诊断从同一39065 batch0接受态出发，只提议batch1一次、最多4步，0整场RPT/0M；不复用任何历史余额。

## 诊断边界

只在原experiment-error回调取得SolverError后，定位实际IDAKLU后处理方法的traceback帧，读取当时仍可访问的原生返回对象，生成有界、严格JSON摘要。正常积分路径不扫描调用栈，不修改安装库、原生数组、solver、模型或异常；失败态不发布为可续接的Solution。

记录原生字段是否可用、shape/dtype及有界时间尾段、末状态和变量切片信息；raw scaled数值不直接作为物理量或非负验收。原生返回时间是否恰为失败时刻、yp/y_term实际含义和字段完整性不能凭名称推断，必须保留资格说明。读取器自身失败只登记诊断错误，原始SolverError/traceback/活动步骤优先保留。

沿用PyBaMM26.4.3/pybammsolvers0.6.0固定默认选项，原11D/7D/隐态/prior、rtol=1e−7/atol=1e−12、网格和2e−9 mol等接受门不变。未使用on_failure=warn、部分失败Solution或任何状态修正。再次求解须单独批准CPUcompute/4CPU/24h/no-requeue作业额度，首次失败停止、不重试/补抽/调参/训练。

本目录只保留README；未来只选择小型诊断/检查报告入Git，原始日志与必要数值证据按项目规则保留。单批成功仍不能代替完整RPT或7D识别闭环。


## 已完成的准备核验

[准备检查](../nominal_rpt_idaklu_failure_context_readiness.json)核验11项输入SHA、实际26.4.3/0.6.0的空IDAKLU对象及36项默认options、两层forward默认关闭观察；实际未批准CLI退出1、不创建输出，39149关闭作业额度保持拒绝。8个修改Python文件py_compile及14个模块381项相关回归通过；测试使用数组和替身traceback，没有新增DFN或代数一致初值求解。

读取上限为48个traceback帧、8个时间尾样点、512个末状态值、64个变量切片条目。正式回归覆盖缺字段/非法dtype/非有限值/超大数组、JSON安全、原生对象释放、默认关闭、错误保留与摘要写入失败。新模块/回归/约定作为活跃诊断入口保留，准备报告位于父目录；现有raw/native/轨迹和旧日志不改写。


## 39150 真实失败上下文

[最终状态检查](terminal_audit.json)核验57源/33输入/9安装源码及扩展二进制、runtime50源一致；1批/2步尝试，首CC事件完成，REST1第2/4步报IDA_CONV_FAIL，后续脉冲/Rest2未尝试。0整场RPT/0M/0接受态/0重试。原始SolverError与traceback保留，没有时间顺序ValueError。

[原始有界快照](idaklu_failure_context.json)捕获5帧后定位原后处理帧，flag=−4，原生返回t有3,021,837个样点，y/yp各559,039,845个float64元素，y_term为空；这些大数组未复制保存，仅保存末行185个有限raw-state值与t尾8样点。末返回时间3140.658969463359秒，比stderr报告时间少2 ULP；不把末返回样点称为精确失败态。报告的y+yp数组约8.94GB是元素数推算，不是保存文件或实测峰值RSS。

[坐标检查](state_coordinate_audit.json)按有资格的有限scale/reference换算25个变量切片条目，覆盖185个唯一索引，父子重叠不汇总。可见末返回颗粒浓度、活性物质份额和SEI/镀锂等坐标有限，无法据此排除先前越界、重建空间网格、核验库存或判定物理接受。负极固相电势的近零负数是模型电势坐标，不能直接当作相对于Li/Li+的负极电位。

与39149保存的首CC五个数组逐元素一致，原生IDA错误的t/h文本一致，说明诊断捕获了同一报告故障而未修复它；缺少39149完整REST轨迹，不能声称全部积分路径等价。失败原生行有185维，与源/CC模型186维分开解释，禁止跨step直接套原始索引。

本次约0.411分配核小时，实际CPU/RSS记账不可用。原summary约46.2KB、manifest/首CC轨迹及日志本机保留；只显式纳入18.1KB原始诊断JSON、8.2KB最终状态检查、15.4KB坐标检查和索引，不复制原生大数组。关闭配置的真实CLI退出1且不修改原产物；原批准配置由f48f4bb恢复。下一步静态审查具体方程路径，物理根因与完整7D闭环仍未确定。


## 原生循环与返回数据的解释

[官方0.6.0参考源码检查](native_solver_semantics_audit.json)结合[SUNDIALS接口文档](https://sundials.readthedocs.io/en/v7.4.0/idas/Usage/SIM.html#c.IDASolve)说明：wrapper反复使用IDA_ONE_STEP，因此max_num_steps不是整段REST循环的总次数上限；已确认不变的num_steps_no_progress=0/t_no_progress=0使滑窗守卫关闭。该解释与302万返回样点相容，不代表协议4步作业额度被突破，也不是收敛困难的物理根因。

参考实现先保存成功返回样点，再调用下一步；负返回时退出，不把失败尝试写进保存历史。Hermite存储会同时保留y/yp，完整状态模式的y_term为空，与本次shape相容。官方tag源码到安装二进制的可重复构建映射未核验，精确原生SUNDIALS版本未由本次检查确认；不据此提升原生末行的物理/失败时刻资格。本轮只能读取源码，没有启用新守卫或修改solver。


[具体方程源码检查](equation_source_audit.json)未发现已证实的登记参数映射缺陷；力学正部幂次一阶连续、扩散函数入参有sto裁剪，不能只凭分支存在归因。优先待区分分布SEI膜与jtotal代数块、镀锂双指数及裂纹SEI支路。该检查只能读取取现有参数/末行和源码，不是模型求值；下一[事后方程入口](../nominal_rpt_equation_audit/README.md)已准备，真实重建和求值另需作业额度批准。
