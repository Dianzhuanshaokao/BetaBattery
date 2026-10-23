# IDAKLU REST1 失败状态诊断

## 状态与入口

代码与无求解验证已完成，本次独立数值预算已获用户明确批准；已单次提交为 **39150**，首查RUNNING/c10/4CPU，21:20:00集群本地启动、24h、Requeue=0/Restarts=0；尚无终态或真实失败状态观测结论。执行源码`f48f4bb`及57源/33输入/9安装源码和扩展二进制SHA见[提交清单](../nominal_rpt_idaklu_failure_context_submission.json)。复用[原单批CLI](../../../../scripts/joule_mj1_7d_rpt_diagnostic.py)与现有Slurm，合同为[joule_mj1_7d_rpt_idaklu_failure_context.json](../../../../configs/joule_mj1_7d_rpt_idaklu_failure_context.json)。准备报告位于父目录，运行输出拒绝覆盖。

前次[39149对照](../nominal_rpt_solver_comparison/README.md)在REST1报IDA_CONV_FAIL；其预算已关闭，原summary只保存异常文本及成功首CC步骤，未保留失败REST1的原生状态。当前诊断从同一39065 batch0接受态出发，只提议batch1一次、最多4步，0整场RPT/0M；不复用任何历史余额。

## 诊断边界

只在原experiment-error回调取得SolverError后，定位实际IDAKLU后处理方法的traceback帧，读取当时仍可访问的原生返回对象，生成有界、严格JSON摘要。正常积分路径不扫描调用栈，不修改安装库、原生数组、solver、模型或异常；失败态不发布为可续接的Solution。

记录原生字段是否可用、shape/dtype及有界时间尾段、末状态和变量切片信息；raw scaled数值不直接作为物理量或非负验收。原生返回时间是否恰为失败时刻、yp/y_term实际含义和字段完整性不能凭名称推断，必须保留资格说明。读取器自身失败只登记诊断错误，原始SolverError/traceback/活动步骤优先保留。

沿用PyBaMM26.4.3/pybammsolvers0.6.0冻结默认选项，原11D/7D/隐态/prior、rtol=1e−7/atol=1e−12、网格和2e−9 mol等接受门不变。未使用on_failure=warn、部分失败Solution或任何状态修正。再次求解须单独批准CPUcompute/4CPU/24h/no-requeue预算，首次失败停止、不重试/补抽/调参/训练。

本目录只保留README；未来只选择小型诊断/审计报告入Git，原始日志与必要数值证据按项目规则保留。单批成功仍不能代替完整RPT或7D识别闭环。


## 已完成的准备核验

[准备审计](../nominal_rpt_idaklu_failure_context_readiness.json)核验11项输入SHA、实际26.4.3/0.6.0的空IDAKLU对象及36项默认options、两层forward默认关闭观察；实际未批准CLI退出1、不创建输出，39149关闭预算保持拒绝。8个修改Python文件py_compile及14个模块381项相关回归通过；测试使用数组和替身traceback，没有新增DFN或代数一致初值求解。

读取上限为48个traceback帧、8个时间尾样点、512个末状态值、64个变量切片条目。正式回归覆盖缺字段/非法dtype/非有限值/超大数组、JSON安全、原生对象释放、默认关闭、错误保留与摘要写入失败。新模块/回归/合同作为活跃诊断入口保留，准备报告位于父目录；现有raw/native/轨迹和旧日志不改写。
