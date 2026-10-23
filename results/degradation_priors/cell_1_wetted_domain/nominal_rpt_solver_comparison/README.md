# RPT100 单批 IDAKLU 对照

## 状态与范围

方法与代码开发及本次独立单批数值预算均已获用户批准；已单次提交为 **39149**，首查 RUNNING/c10/4CPU，20:54:31 集群本地启动，Requeue=0/Restarts=0；尚无终态结果。执行源码 `30f55b2`，提交前55源/31输入/9安装源码及扩展二进制SHA见[提交清单](../nominal_rpt_solver_comparison_submission.json)。入口仍为 [`joule_mj1_7d_rpt_diagnostic.py`](../../../../scripts/joule_mj1_7d_rpt_diagnostic.py)，合同为 [`joule_mj1_7d_rpt_solver_comparison.json`](../../../../configs/joule_mj1_7d_rpt_solver_comparison.json)，复用现有 Slurm 脚本。准备证据保存在父目录，避免与拒绝覆盖运行产物的入口冲突。

只允许从 39065 的 SHA 绑定 RPT100 batch0 接受态开始，执行 batch1 一次、最多四个计划步骤；0 次整场 RPT、0 次 M。39147 已按用户批准终止，记录为 operator_stop/CANCELLED；其取消前 summary、取证和原预算均保留，新合同不消费任何历史余额。

## 保留的物理合同与数值差异

沿用原 draw942、7D prior 众数、11D/隐藏状态、边界映射、空间平均修复、网格及库存/局部物理接受门。容差直接从 SHA 绑定 base 读取：rtol=1e−7、atol=1e−12；网格 x_n/x_s/x_p/r_n/r_p=5/3/5/10/10，锂量门为 2e−9 mol。

对照使用 PyBaMM 26.4.3 / pybammsolvers 0.6.0 的默认 IDAKLUSolver；有效选项完整登记于 JSON，并在运行前与空构造对象精确比较。IDAKLU 自适应积分、事件定位、一致初值计算及 period=None 时的输出采样与原 Casadi safe 存在差异；原减步上限 5 只保留为参照，不传给 IDAKLU。保留通用 Solution 时间校验观察，Casadi safe 窗口帧对该分支不适用。

## 执行与保留规则

本次独立批准允许在 CPUcompute 使用 4 CPU、24 小时上限（最多 96 分配核小时），no-requeue；首次失败停止，不重试、替补、修时间、调 solver 或训练 posterior。即使单批接受，也不代表整场 RPT 完成或允许进入下一 M。source_matched、parameter_truth_available、verdict_emitted 保持 false。

本目录目前只保留 README；将来的 summary、manifest、轨迹、接受态和日志按项目规则保留，本机大数组/原生态不整体纳入 Git。尚未验证真实模型的 IDAKLU 初始化、积分、跨 solver 状态交接或物理接受；空构造与替身回归不能替代这些验收。
