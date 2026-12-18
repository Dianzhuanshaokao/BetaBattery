# RPT100 单批 IDAKLU 对照

## 状态与范围

方法与代码开发及本次独立单批数值运行额度均已获用户批准；**39149 已最终状态 FAILED/1:0**，CPUcompute/c10/4CPU，运行6分14秒（20:54:31–21:00:45 集群本地），运行额度已用完、未用步骤不可复用。执行源码 `30f55b2`，提交前55源/31输入/9安装源码及扩展二进制SHA见[提交清单](../nominal_rpt_solver_comparison_submission.json)。入口仍为 [`joule_mj1_7d_rpt_diagnostic.py`](../../../../scripts/joule_mj1_7d_rpt_diagnostic.py)，规则为 [`joule_mj1_7d_rpt_solver_comparison.json`](../../../../configs/joule_mj1_7d_rpt_solver_comparison.json)，复用现有 Slurm 脚本。准备证据保存在父目录，避免与拒绝覆盖运行产物的入口冲突。

只允许从 39065 的 SHA 绑定 RPT100 batch0 接受态开始，执行 batch1 一次、最多四个计划步骤；0 次整场 RPT、0 次 M。39147 已按用户批准终止，记录为 operator_stop/CANCELLED；其取消前 summary、取证和原运行额度均保留，新规则不消费任何历史余额。

## 保留的物理规则与数值差异

沿用原 draw942、7D prior 众数、11D/隐藏状态、边界映射、空间平均修复、网格及库存/局部物理接受检查。容差直接从 SHA 绑定 base 读取：rtol=1e−7、atol=1e−12；网格 x_n/x_s/x_p/r_n/r_p=5/3/5/10/10，锂量门为 2e−9 mol。

对照使用 PyBaMM 26.4.3 / pybammsolvers 0.6.0 的默认 IDAKLUSolver；有效选项完整登记于 JSON，并在运行前与空构造对象精确比较。IDAKLU 自适应积分、事件定位、一致初值计算及 period=None 时的输出采样与原 Casadi safe 存在差异；原减步上限 5 只保留为参照，不传给 IDAKLU。保留通用 Solution 时间校验观察，Casadi safe 窗口帧对该分支不适用。

## 执行与保留规则

本次独立批准允许在 CPUcompute 使用 4 CPU、24 小时上限（最多 96 分配核小时），no-requeue；首次失败停止，不重试、替补、修时间、调 solver 或训练 posterior。即使单批接受，也不代表整场 RPT 完成或允许进入下一 M。source_matched、parameter_truth_available、verdict_emitted 保持 false。

本目录目前只保留 README；将来的 summary、manifest、轨迹、接受态和日志按项目规则保留，本机大数组/原生态不整体纳入 Git。本次已实际完成首个CC步骤的状态交接与积分，REST1失败，整批物理接受及完整RPT仍未通过；空构造与替身回归不能替代这些验收。


## 39149 实际结果

[最终状态检查](terminal_audit.json)核验55源/31输入/9安装源码及扩展二进制SHA、runtime49源均匹配。实际1批/2步尝试，首个0.5C充电事件完成，REST1第2/4步报 `SolverError: IDA_CONV_FAIL`；2C脉冲与Rest2未尝试，无接受态。原始SUNDIALS stderr报t=3140.65896946336 s、h=2.70493375774639e−70 s，约在Rest1开始252模型秒后；该差值是日志时间减已保存首步末时刻，不是失败轨迹。没有时间顺序ValueError。

原始summary保留完整SolverError traceback：Simulation.solve → BaseSolver.step → IDAKLUSolver._integrate → _post_process_solution。已保存5个有限float64数组、各798点，仅覆盖首个CC步骤；没有失败REST1的状态/机理轨迹，不能由它定位物理根因或验证全过程非负。未到最终库存/物理接受检查，无原生续接状态、0整场RPT/0M/0重试。单纯替换算法未使该候选/批次通过，但不据此断言所有算法或所有候选失败。

约0.416分配核小时；TotalCPU/MaxRSS无有效记账，不能当作实际资源消耗。summary约17.6KB、manifest24.2KB、轨迹24.0KB及完整日志本机保留；小型检查约7KB与本索引入Git。关闭配置的真实CLI已拒绝执行且不改原产物，原批准字节由30f55b2保留。下一步先静态检查失败返回的可观察信息，尚无新增求解或调参批准。
