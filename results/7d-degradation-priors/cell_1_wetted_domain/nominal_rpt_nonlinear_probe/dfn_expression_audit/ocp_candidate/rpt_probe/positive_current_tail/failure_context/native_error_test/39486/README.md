# 39486：同调用corrected trial采集完成，RPT批次失败（运行额度已用完）

执行提交`5c68605`，CPUcompute/c10/4CPU，FAILED/1:0，66秒、264分配CPU秒；requeue/restarts=0，实际CPU/RSS不可得。独立一次本次运行额度已用完，未用额度不可复用。

39302私有CPP＋39449 IDAS的import/property/private依赖映射门通过；从39394接受batch10重做batch11一次。前三步完成，REST2仍IDA_ERR_FAIL；0接受态/整场RPT/M/训练/新编译。原OCP、180候选、金属Li体积账、36选项与容差/网格/prior/隐态/物理检查保持。

[记录配对检查](trial_capture_audit.json)确认call1189的原误差与corrected trial严格同点：trial y/yp各180有限，t=2929.809829525303 s，h=4.358717131924839e−13 s。native最后返回0，outer−3；该误差拒绝为局部恢复记录，terminal_error_test_failure=false。同一39302CPP与默认关闭滑窗guard对应的等时停止分支依据保留在[39408源码检查](../39408/cpp_stop_audit.json)，不能将generic错误文本当原生最终状态误差检验失败。

新trial与最后返回行的y有28项不同、yp有103项不同；二者不是同一点。原返回行及已有EE/EWT等记录与39408逐元素相同，仅限此保存行/局部拒绝比较，不宣称公版二进制或全局数值等价。误差平方贡献仍由负极jtot主导（约99.999998%）；尚未评价本trial的g/反应分项/Jacobian，不能据排名宣布物理根因或通过。

[紧凑运行检查](run_audit.json)与[来源manifest](source_manifest.json)保留步骤/原traceback/接受源；[完整上下文](idaklu_failure_context.json)保留原返回态、model坐标与合格trial，语义为NLS已收敛但LTE拒绝，不能当失败Newton态或续接检查点。C原始单记录、完整summary、NPZ与Slurm原日志本机保留，Git只选上述小报告和本README/最终状态检查，避免重复提交同一数组。

本轮没有追加方程、残差或状态扰动评价。后续静态负极电流闭合检查仅准备代码、方法/数值执行待独立确认；不计算RHS/M/F或将未记录的runtime M作相等保证，不续接失败态，不允许完整尾段/M/production。
