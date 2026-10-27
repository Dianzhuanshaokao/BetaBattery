# 当前180维候选中的稳定负极OCP表达式探针

本阶段仅复用已批准的同实函数stable负极OCP组件，组合现有正极辅助电流消元与金属体积账。固定来源为39394接受batch10，单独执行batch11四步；使用原安装public IDAKLU和全部原36选项、容差、时钟、网格、prior/隐态与物理门，不启用私有运行时或调整代数误差控制。

常量OCP调用原式以保持数值坐标，状态相关调用`joule_mj1_ocp_expression.anode_ocp_mj1_stable`，仍读取原规格系数；默认参数不改。39394/39400/39408证据提示局部负极jtot误差与时间停滞，尚未证明OCP是根因；旧候选在185模型中的历史失败与标量改善非全网格一致均保留，不预称该180组合能修复。

权威子块为`configs/joule_mj1_7d_native_error_test.json`的`positive_current_candidate.rpt_stable_ocp_probe`，薄引用已关闭39400上下文块及11项代码SHA。入口复用`--rpt-tail-stable-ocp`；新执行门false，代码阶段0实际OCP点/DFN/积分/IC/编译/训练。新的数值实验及选用该候选须明确独立批准。

固定最多1批/4步，原IC/映射/完整接受门，0整段RPT/M。失败停止、不调参/修状态时间/重试/旧预算复用；接受也不自动放行完整尾段/M或生产切换。按Slurm job ID隔离，保留必要小报告，原生状态/数组/日志本机保留。既有基线见[39400](../39400/README.md)与[39408](../native_error_test/39408/README.md)，准备记录见[统一索引](../../../native_error_test_readiness.json)。

入口提交`5d374ff`；217项相关检查、Python/Slurm语法、c10只读输入/11源SHA/空public solver36选项和真实未批准拒绝通过。代码准备未执行实际OCP点、DFN评价、检查点反序列化、IC或积分。数值执行门仍为false，拟议独立预算为c10/4CPU/24h/no-requeue，最多96分配核小时。
