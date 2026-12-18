# 当前180维候选中的稳定负极OCP表达式探针

当前状态：独立39426已FAILED并关闭作业额度，前三步完成、REST2失败；没有接受态或完整尾段/M资格。详见[唯一结果](39426/README.md)与[最终状态检查](39426/terminal_audit.json)。

本阶段复用已有同实函数stable负极OCP组件，组合现有正极辅助电流消元与金属体积账。固定来源为39394接受batch10，只执行batch11四步一次；使用原安装public IDAKLU和全部原36选项/0.33、容差、时钟、误差控制、网格、prior/隐态与物理门，不启私有运行时。

常量OCP调用原式以保持数值坐标，状态相关调用`joule_mj1_ocp_expression.anode_ocp_mj1_stable`。旧185模型候选失败、非全网格一致算术改善均保留；本次180组合仍失败，不证明OCP物理根因，也不证明精度等价。

权威子块为`configs/joule_mj1_7d_native_error_test.json`的`positive_current_candidate.rpt_stable_ocp_probe`，固定public39400来源及11项代码SHA。入口`--rpt-tail-stable-ocp`由5d374ff交付，准备记录8711980，单次批准3d5db50；当前执行门false并保留39426消费记录。217项关闭回归/文档、语法与c10只能读取源/空solver检查及真实关闭拒绝通过。

最多1批/4步，0整段RPT/M/编译/训练。失败不调参、修状态时间、重试或复用作业额度；保留小报告、必要JSON和本机NPZ/日志，不改源39394/39400/39408工件。新科学方法/实际执行须独立确认，准备/关闭记录见[统一索引](../../../native_error_test_readiness.json)。
