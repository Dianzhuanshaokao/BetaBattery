# 39303：c10原生误差采集最终状态

状态：FAILED/1:0，6分11秒；RPT100 batch1的REST1（第2/4步）IDA_CONV_FAIL，后两步未尝试，单次作业额度已关闭。0整场RPT/0M/0重试。

- [唯一最终状态检查与完整异常链](terminal_audit.json)
- [原生失败上下文](idaklu_failure_context.json)
- [运行来源与实际私有加载记录](source_manifest.json)
- [与39262保存返回行比较](returned_row_comparison.json)
- [固定IDAS源码检查及下一观察点](convergence_source_audit.json)

native与Solution flag均−4；同call未捕获主状态error-test拒绝（no_main_state_reject），没有误差向量/贡献排名。末返回t=3140.658969463359 s，y/yp各185项有限，与39262逐元素和指纹及模型metadata一致；它们不是失败Newton态或物理接受。原生stderr报告h=2.70493375774639e−70，报告时间是恢复后内部基准，不声称精确失败态时刻。

同一次运行已确认39302扩展和共享pp C++6.0.34实际映射；c10系统C++依赖差异另存来源，不改原39302产物，不声称旧wheel数值等价。默认36项/0.33、原式OCP/容差/网格/参数/prior/库存门保持。

summary.json含相同上下文向量、trajectories.npz和原始slurm日志保留本机；Git仅选上述小型必要报告，原始文件SHA见最终状态检查，无删除。新方法/作业额度必须另行批准，不复用本次未用步骤，不允许继续后续M或完整RPT。
