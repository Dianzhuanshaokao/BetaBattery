# Cell 1 RPT异常调用上下文诊断

状态：用户已明确批准本次独立诊断，**已单次提交39147，终态待核验**。本目录预留一次新的1批/最多4步诊断产物，不复用39065或39146预算。

## 依据与范围

[39146终态](../nominal_rpt_diagnostic/README.md)已捕获REST1相邻单点重复时间，仍缺原safe窗口dt和Solution拼接两侧的时间结构；不能仅凭ULP级合成路径认定真实根因。

[独立合同](../../../../configs/joule_mj1_7d_rpt_failure_context.json)绑定39146终态summary/时间异常证据，以及同一39065接受batch0源状态；仍只调用原batch1一次/最多4步，0整场RPT/0M，CPUcompute/4CPU/24h，no-requeue。prior、11D/7D、隐态、原solver/减步5、网格和2e−9 mol门保持；无重试/补抽/时间修复/训练。

复用既有[单批CLI](../../../../scripts/joule_mj1_7d_rpt_diagnostic.py)与[Slurm脚本](../../../../slurm/joule_mj1_7d_rpt_diagnostic.sbatch)，显式传入本合同和本输出目录。只有原时间ValueError发生后才白名单读取仍在栈上的safe窗口标量/t_window及Solution.__add__两侧有界时间摘要；正常积分路径不扫描调用帧，不保留frame或原生状态引用，不改原校验/异常。未获数值批准前拒绝构造/输出，历史配置保持关闭。

## 预期产物与限制

- `summary.json`与条件生成的`time_ordering_failure.json`：原异常、活动步骤、精确边界及可获得的调用上下文；不可获得的内容明确标识。
- `source_manifest.json`：本次代码/合同/输入SHA、前一诊断证据SHA及未重设的NumPy随机状态。
- 数组与原生末态只在原物理/事件/库存门接受后保留为可消费结果；诊断观察不授予续接资格。

批准本提案也只覆盖单批观察，不覆盖完整RPT、M101、未来区间、7D识别或solver策略变化。当前不应生成任何数值产物。

## 开发与准备核验

[准备报告](../nominal_rpt_failure_context_readiness.json)绑定8项代码/合同、9项实际输入及6项当前安装源码。指定pp26.4.3环境13模块322项检查通过；6个修改Python文件语法通过，原Slurm脚本bash语法、未批准CLI拒绝且不建输出、原科学字段未变均核验。原safe循环配纯数组替身integrator可复现零进展/拼接失败并捕获真实调用帧，真实Solution.__add__操作数边界与原dtype、严格JSON、帧引用释放、二级观察失败不遮原异常均有检查；没有调用数值integrator/Simulation.solve，未补出39146的实际dt。

## 本次提交

执行源d71ab03；39147于2026-10-23 15:49:18集群本地启动，首查RUNNING/CPUcompute/c10/4CPU、24h、Requeue=0/Restarts=0。[提交前快照](../nominal_rpt_failure_context_submission.json)在sbatch前落盘重读，冻结54源/29输入/7安装源码及版本；job和scheduler在提交后另字段绑定。runtime来源、配置、前一诊断证据及Git HEAD已与提交前快照核验，NumPy状态记录但不重设。Luna最新约58秒观察进入REST1 step2/4，只有step-start，无时间异常或接受结果；原日志`slurm_logs/mj1_7d_rpt_diag-39147.out/.err`继续保留，初期内部警告不作终态判定。

## 绑定数值配置的说明

本次通过SHA绑定`configs/joule_mj1_7d_plating_scale_0p00001.json`：Casadi safe、rtol=1e−7、atol=1e−12、减步上限5，网格x_n/x_s/x_p/r_n/r_p=5/3/5/10/10，单步时长上限48h，作业墙钟上限仍24h。文件与d71ab03、提交清单、runtime来源哈希一致。1e−3/1e−3属于另一通用pilot，先前接口审计说明误用了该值，实际运行始终读取正确绑定文件，没有修改科学设置。

[接口审计](../solver_interface_audit.json)仅证明pp26.4.3/pybammsolvers0.6.0的IDAKLU扩展可加载、空对象可按原容差构造；未验证当前模型或跨solver续接。两类solver的窗口/事件/一致初值/输出采样不同，不把更换算法称为所有数值控制相同；当前39147仍使用原Casadi合同。
