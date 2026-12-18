# Cell 1 RPT异常调用上下文诊断

状态：用户已批准停止39147，已核实**operator_stop／CANCELLED，运行额度已用完**。本目录预留一次新的1批/最多4步诊断产物，不复用39065或39146运行额度。

## 依据与范围

[39146最终状态](../nominal_rpt_diagnostic/README.md)已捕获REST1相邻单点重复时间，仍缺原safe窗口dt和Solution拼接两侧的时间结构；不能仅凭ULP级合成路径认定真实根因。

[独立规则](../../../../configs/joule_mj1_7d_rpt_failure_context.json)绑定39146最终状态summary/时间异常证据，以及同一39065接受batch0源状态；仍只调用原batch1一次/最多4步，0整场RPT/0M，CPUcompute/4CPU/24h，no-requeue。prior、11D/7D、隐态、原solver/减步5、网格和2e−9 mol门保持；无重试/补抽/时间修复/训练。

复用既有[单批CLI](../../../../scripts/joule_mj1_7d_rpt_diagnostic.py)与[Slurm脚本](../../../../slurm/joule_mj1_7d_rpt_diagnostic.sbatch)，显式传入本规则和本输出目录。只有原时间ValueError发生后才白名单读取仍在栈上的safe窗口标量/t_window及Solution.__add__两侧有界时间摘要；正常积分路径不扫描调用帧，不保留frame或原生状态引用，不改原校验/异常。未获数值批准前拒绝构造/输出，历史配置保持关闭。

## 预期产物与限制

- `summary.json`与条件生成的`time_ordering_failure.json`：原异常、活动步骤、精确边界及可获得的调用上下文；不可获得的内容明确标识。
- `source_manifest.json`：本次代码/规则/输入SHA、前一诊断证据SHA及未重设的NumPy随机状态。
- 数组与原生末态只在原物理/事件/库存检查接受后保留为可消费结果；诊断观察不授予续接资格。

批准本提案也只覆盖单批观察，不覆盖完整RPT、M101、未来区间、7D识别或solver策略变化。当前不应生成任何数值产物。

## 开发与准备核验

[准备报告](../nominal_rpt_failure_context_readiness.json)绑定8项代码/规则、9项实际输入及6项当前安装源码。指定pp26.4.3环境13模块322项检查通过；6个修改Python文件语法通过，原Slurm脚本bash语法、未批准CLI拒绝且不建输出、原科学字段未变均核验。原safe循环配纯数组替身integrator可复现零进展/拼接失败并捕获真实调用帧，真实Solution.__add__操作数边界与原dtype、严格JSON、帧引用释放、二级观察失败不遮原异常均有检查；没有调用数值integrator/Simulation.solve，未补出39146的实际dt。

## 本次提交

执行源d71ab03；39147于2026-10-23 15:49:18集群本地启动，首查RUNNING/CPUcompute/c10/4CPU、24h、Requeue=0/Restarts=0。[提交前快照](../nominal_rpt_failure_context_submission.json)在sbatch前落盘重读，固定54源/29输入/7安装源码及版本；job和scheduler在提交后另字段绑定。runtime来源、配置、前一诊断证据及Git HEAD已与提交前快照核验，NumPy状态记录但不重设。Luna最新约58秒观察进入REST1 step2/4，只有step-start，无时间异常或接受结果；原日志`slurm_logs/mj1_7d_rpt_diag-39147.out/.err`继续保留，初期内部警告不作最终状态判定。

## 绑定数值配置的说明

本次通过SHA绑定`configs/joule_mj1_7d_plating_scale_0p00001.json`：Casadi safe、rtol=1e−7、atol=1e−12、减步上限5，网格x_n/x_s/x_p/r_n/r_p=5/3/5/10/10，单步时长上限48h，作业墙钟上限仍24h。文件与d71ab03、提交清单、runtime来源哈希一致。1e−3/1e−3属于另一通用pilot，先前接口检查说明误用了该值，实际运行始终读取正确绑定文件，没有修改科学设置。

[接口检查](../solver_interface_audit.json)仅证明pp26.4.3/pybammsolvers0.6.0的IDAKLU扩展可加载、空对象可按原容差构造；未验证当前模型或跨solver续接。两类solver的窗口/事件/一致初值/输出采样不同，不把更换算法称为所有数值控制相同；当前39147仍使用原Casadi规则。

## 运行中窗口上限观察（非最终状态）

原轮询会话丢失后，根重新确认同一39147仍RUNNING/3:31:04并恢复Luna；没有重提作业。在原4CPU分配内完成4个仅读取步骤39147.0–.3（各0–1秒，均COMPLETED/0），不导入模型或调用数值求解。1秒/proc样本CPU增加1秒、R→R、无读写增量，只说明该样本内在计算。

[运行诊断](runtime_diagnostic.json)保留两次独立操作员非阻塞栈观察：UTC11:30:21到11:34:57相隔276.44秒，原safe循环模型时间3129.460016222147→3129.460016227672秒，只增加5.525e−9秒；两次dt=dt_max=6.821210263296962e−11秒（当前模型时间的150 ULP），count=0、solved=True。其时剩余模型段约1559.09秒，剩余量除以观察上限约2.286e13；这是条件性的窗口数量比值，不是完成时间预测。

该状态是微小正步长持续推进；原时间ValueError和on-error上下文仍未触发，不能把正在运行的case改称solver失败。源码确认本次safe调用内的局部dt_max只减不增、每窗减步计数重置；非阻塞读内存非原子，两次值一致仍不替代物理接受。原始栈约114KB及manifest留本机，小型报告入Git。临时官方py-spy按发布SHA核验、未安装到pp，取证后只删除本轮自有8MB工具目录，来源/摘要已保留。

下一建议是停止当前作业并把原运行额度记录为操作员终止，然后仅开发同一候选/同一接受态的IDAKLU对照入口；solver算法、初值与采样差异见[接口检查](../solver_interface_audit.json)，原rtol1e−7/atol1e−12、网格及库存/物理检查保持。该建议尚待用户确认；未取消39147、未改solver、未获批准新数值执行。

## 操作员终止与运行额度已用完

用户明确批准停止39147并开发IDAKLU对照后，根确认RUNNING/4:41:08再单次scancel。Luna与根独立核实20:30:33集群本地CANCELLED by 1102、04:41:15、主退出0:0；batch于20:30:34结束、0:15。[最终状态检查](terminal_audit.json)记录operator_stop，不记SolverError；原summary2550B保留rpt_batch_running及REST1开始快照，不再代表job存活。

实际仅1批尝试、0整场RPT/0M、0接受态，无trajectory文件；未用步骤不可复用。原54源/29输入/7安装源在新代码编辑前核验匹配，关闭只改变execution_approved和budget_consumed，执行规则由d71ab03恢复。约18.75分配核小时，TotalCPU/RSS无有效记账，不当作实测利用率。原raw/native/日志和两次外部栈证据保留，小型最终状态检查纳入Git；原轮询代理已结束。

IDAKLU对照仅获方法/代码开发批准，保留原参数/初态/容差/网格/物理库存检查，明示算法/一致初值/采样差异；任何新求解仍待独立数值运行额度。
