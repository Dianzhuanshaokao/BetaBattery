# Positive auxiliary-current static check

作业 39390 在 c10 上执行一次并于 5 秒后 `FAILED/1:0`；本次运行额度已用完，不能重试或复用。两种模型各完成一次登记的四步重建（每个重建观察到 3 个离散步骤），随后在正极输出读取阶段失败。没有积分、代数求解、一致初值求解、状态续接、RPT/M 或训练。

异常来自检查器直接评价仍含 `FunctionParameter` 的未处理 PyBaMM 输出表达式：`Positive electrode exchange-current density [A.m-2]`。因此没有发布 RHS/g/依赖或正极输出的比较结果，也不能据此宣称 185→180 映射、等价性或 REST1 修复。完整 traceback 保存在 [summary.json](summary.json)，输入和执行源哈希保存在 [source_manifest.json](source_manifest.json)，最终状态记账见 [terminal_audit.json](terminal_audit.json)。Slurm stdout/stderr 均为空；实际 CPU 时间和峰值 RSS 未由 Slurm 提供。
