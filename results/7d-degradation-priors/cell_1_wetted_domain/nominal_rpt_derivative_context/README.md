# IDAKLU末返回状态与导数观测

## 状态与目的

experimental：39262已在REST1以原IDA_CONV_FAIL失败，成功记录同点y/yp，作业额度已关闭。执行时约定/源码由61c548f保留；原39150与39155作业额度同样不可复用。完整RPT/7D闭环仍未完成。

39150的原生yp包含559039845个float64值，但历史摘要只保留数组元数据，没有保存末返回行；39155因此只能比较静态RHS/g，缺少完整DAE残差的导数输入。当前科学问题是配对记录同一末返回时刻的y与yp，不是更换solver常数或重复原性能对照。历史约定及原始产物保持不变。

复用[原诊断CLI](../../../../scripts/joule_mj1_7d_rpt_diagnostic.py)、[有界读取库](../../../../src/degradation/joule_mj1_idaklu_diagnostic.py)和[原Slurm](../../../../slurm/joule_mj1_7d_rpt_diagnostic.sbatch)；[当前约定](../../../../configs/joule_mj1_7d_rpt_derivative_context.json)为execution_approved=false、budget_consumed登记39262，保留具名批准作为历史来源。执行范围仅从同一39065 SHA接受batch0调用batch1一次、最多四步；原IDAKLU默认36选项、参数/prior/隐藏状态/网格/容差和事件/库存门保持。实际1批/2步尝试，0整场RPT/0M，无修复/重试/补抽/训练，未用两步不可复用。

## 观测及解释边界

在原SolverError之后，按原生返回t和同一模型状态数，只能读取取y与yp末行各≤512项，不复制整条大数组。空/缺失/布局不符不补造值；非有限项保留null及计数。继续默认关闭诊断观察，摘要自身失败不替换原SolverError，也不允许继续失败状态。

末返回y/yp不是失败Newton迭代，也未证实等于失败时刻。本次作业额度若获批准，将执行原单批积分及其既有一致初值计算；异常后的观察器只记录，不额外积分/IC/代数求解，也不评价RHS/g或完整残差。捕获导数并不证明根因、物理通过或完整RPT完成。后续残差评价应严格配对时间/状态/尺度与质量矩阵，另行界定其执行范围。

## 准备核验

入口ff4ca5d及[准备证据](../nominal_rpt_derivative_context_readiness.json)已交付。实际13输入SHA及39150/39155最终状态资格核验通过；空IDAKLU构造的36项选项、rtol=1e−7、atol=1e−12与39150完全相同，未构建DFN。原50项运行源码中47项未变，3项已登记工程差异为诊断用途/导数记录/既有观测身份修复，物理参数与协议源保持；安装环境及native二进制与39150一致。

真实未批准CLI在版本查询、输入/原生态读取及输出前拒绝。库17项、forward默认关闭/异常隔离3项、CLI127项回归通过；CLI新用途另用e6426ab旧实现回查为RED，再以当前实现确认GREEN。该回查是事后基线验证，不冒充子代理开发时未保留的完整RED记录。准备过程未反序列化状态、构建原DFN、积分或提交作业。

## 39262实际运行与资格

[最终状态检查](terminal_audit.json)、[配对原生摘要](idaklu_failure_context.json)、[运行来源](source_manifest.json)和[提交清单](../nominal_rpt_derivative_context_submission.json)是本次证据。Slurm为FAILED/1:0、19分19秒、c4/4CPU，无requeue/restart；第一个CC命名事件完成，REST1报原SolverError，后两步未尝试，无接受状态。原Python traceback和SUNDIALS报错保留；同一SciPy插值警告在39150也存在，不归因为本次改动。

| 观测 | 实际结果 |
| --- | --- |
| native flag | −4 / IDA_CONV_FAIL |
| 最后返回样点 | t=3140.658969463359 s，3,021,837个返回时点之一 |
| y / yp | 同一末行，各185个raw scaled值；各185有限、0非有限 |
| 与39150比较 | 返回时刻/样点数相同，y逐元素及字节指纹相同；39150未保存yp末行 |
| 完整原生数组 | y、yp各559,039,845个float64元素，仅记录元数据及末行，不复制整数组 |

同点记录填补了导数输入缺口，但未评价RHS、质量矩阵或完整残差，也未观察失败Newton态或原生加权范数。不能因全部有限、与旧状态一致或捕获成功，就宣称物理有效、守恒、根因确定或完整RPT完成。源协议资格source_matched、parameter_truth_available、verdict_emitted保持false。

全部51项运行源码及13输入在提交前登记、最终状态后匹配；当前配置相对61c548f只改变执行开关与作业额度记账。关闭回归先失败1项，关闭后CLI文件128项通过；真实关闭CLI在版本查询/输入/输出前拒绝。

分配CPU时间为4636秒，即约1.28778分配核小时；这不是实测CPU用量。TotalCPU为零占位，sstat AveCPU格式异常，MaxRSS空，进程查询不可用，实测CPU/RSS记unavailable，不作零用量。39150在另一节点c8用时6分10秒；这里只登记耗时差，不归因性能原因。

## 后续静态残差入口

[当前返回态残差检查](returned_residual_audit/README.md)只能读取继承已关闭输入，使用本次y/yp与实际M；39263已完成原185维模型的实际M/F求值并关闭独立作业额度，不重开39262作业额度；结果仍不作为失败Newton或物理通过。

## 保留与维护

本目录保留一份索引、配对摘要、来源清单与最终状态检查。summary、压缩CC轨迹、执行claim及原日志保留本机，不重复纳入Git；准备/提交清单放父目录。不复制历史原始状态或完整y/yp数组，不改写39150/39155历史；时间只记metadata，不用于文件名或目录名。
