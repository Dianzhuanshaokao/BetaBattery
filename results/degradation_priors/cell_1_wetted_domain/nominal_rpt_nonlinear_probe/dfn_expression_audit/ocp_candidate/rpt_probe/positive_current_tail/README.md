# 统一候选设置的RPT100条件尾段

本阶段从已登记的RPT100参数锚点开始，完整执行现有20批/74步计划，不读取39393检查点续跑。每个被积分批次统一使用正极辅助电流消元候选、原安装版IDAKLU及金属锂体积账；原11D/7D/prior/隐态假设/OCP/36选项/容差/网格/物理门保持。此前未模拟的RPT准备前缀继续明确标注，不能称为完整144步实测协议重放。

权威合同是`configs/joule_mj1_7d_native_error_test.json`的`positive_current_candidate.rpt_tail`；入口复用`scripts/joule_mj1_7d_rpt_pilot.py --positive-current-tail`。目前只批准方法/代码与替身回归，执行门为false，未启动新的DFN或积分。完整尾段成功也不在本阶段执行M101、不切换生产solver。

独立数值批准后，每个Slurm job ID单独存储逐批记录、原生接受态、轨迹和来源；失败立即停止，不补抽/重试或覆盖历史。Git仅选择小型索引和报告，原生检查点、曲线及日志本机保留。准备与运行状态见[统一记录](../native_error_test_readiness.json)。

代码入口a4c70bf已交付；23项协议库、29项CLI与3项文档检查以及c10只读预检通过（9输入/9源码/36选项、20批/74步）。实际数值执行尚未批准，未创建job子目录。

39394首次统一尾段运行在batch11 REST2以IDA_ERR_FAIL停止，11批/42步已接受，未完成尾段、0M，预算关闭。见[39394紧凑报告](39394/README.md)。全部11原生接受态和原始summary/曲线本机保留，不从失败内部态继续。
