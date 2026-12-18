# 统一尾段batch11的有界返回态观察

本阶段复用既有IDAKLU同调用返回态观察方法，从39394已接受的batch10检查点独立执行整个batch11四步，启用同一lastreturned时刻y/yp各最多512项的读取。模型/正极候选/金属锂体积账/原式OCP/原IDAKLU36选项/容差/网格/隐态/prior和原接受检查不变；不从失败REST2内部状态或partial Solution续接。

权威子规则为`configs/joule_mj1_7d_native_error_test.json`的`positive_current_candidate.rpt_failure_context`；入口复用`scripts/joule_mj1_7d_rpt_diagnostic.py --rpt-tail-failure-context`。旧39262规则只作为已批准方法和固定solver历史来源，39394本次运行额度已用完；当前新执行门false、尚无新积分。

独立运行额度后最多1批/4步，0整场RPT/M/训练/原生编译，首次失败停止；无修状态/时间、调参、重试或旧的运行额度复用。原生末返回行不等于失败Newton态、精确失败时刻或物理通过；本次无论接受或失败均不允许完整尾段或下一M。作业按Slurm job ID隔离输出，保留必要小报告，状态/数组/日志本机保留，禁止覆盖历史。准备记录见[统一索引](../../native_error_test_readiness.json)。

代码7e5dca9已交付；174项诊断回归、3项文档检查和c10不做求解的预检通过（6工件/1recipe/8源码，0检查点反序列化或DFN/积分）。新运行未获批准，当前没有数值结果。

39400独立公共后端诊断已在同一REST2失败，运行额度已用完，成功捕获180维有限y/yp；前三步与39394数组相同。见[39400证据](39400/README.md)。当前缺少实际被拒绝试探步的ee/ewt/阶数等数据，返回行不能替代该证据；没有接受态或完整尾段允许。
