# 固定batch11返回态诊断39400

39400从39394接受batch10独立执行整个batch11四步，在CPUcompute/c10/4CPU运行5秒后`FAILED/1:0`，作业额度已关闭。前三步曲线与39394对应数组逐元素相同，REST2再次返回`IDA_ERR_FAIL`；未保存接受续接态，0整段RPT/M/重试/训练/原生编译。

[有界失败上下文](idaklu_failure_context.json)成功记录同一末返回时刻y/yp各180项、全部有限；返回t从2015.3233806683372到2929.8098295253026 s，覆盖REST2开始后的约914.48645 s。末8个返回采样间隔最小4.54747e−13 s（1 ULP），但未读取原生内部h。观察到的−3是public C++ `Solution.flag`，没有独立原生IDASolve最终状态身份或误差检验向量/权重。

[保存行标量/元数据检查](returned_row_audit.json)仅按捕获的数值scale/reference解码坐标范围；没有构造/评价DFN、计算RHS/g/DAE残差或加权误差范数。代数yp或不同单位/raw量级不能单独定位误差来源。该行不是失败Newton态、精确失败时刻或物理通过证据。

[summary](summary.json)保留完整原始错误/traceback，[manifest](source_manifest.json)分别记录旧39262 solver历史输入与实际39394/batch10来源，[最终状态记账](terminal_audit.json)固定作业额度与保留范围。原始NPZ及Slurm日志本机保留；stderr另有SciPy插值warning。实际CPU/RSS未知，分配CPU时间20秒。

当前缺口是被拒绝试探步上的实际误差检验贡献；现有返回行不足以证明根因。下一数值/原生观察选择须按AGENTS确认，不能借用本次或39394剩余作业额度，也不允许继续完整尾段/下一M。
