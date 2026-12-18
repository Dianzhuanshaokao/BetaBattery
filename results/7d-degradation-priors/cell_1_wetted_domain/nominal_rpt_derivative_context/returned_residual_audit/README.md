# 配对返回态的静态DAE残差检查

## 状态与科学差异

experimental：39263已完成（COMPLETED/0:0、9秒、c4/4CPU，无requeue/restart），本次独立作业额度已关闭。执行时约定与源码由5265600保留，原39150/39155/39262作业额度均不可复用。实际185维模型质量矩阵及返回点静态F已评价；完整RPT/7D闭环仍未完成。

[当前约定](../../../../../configs/joule_mj1_7d_returned_residual.json)只能读取继承已关闭39155表达式约定的输入/重建信息，另绑定39262的配对摘要、manifest、最终状态与39155比较报告/最终状态；不恢复旧批准或复用作业额度。区别于39153的RHS/g与39155的backend差值，新检查在绑定真实离散质量矩阵后计算明确约定的自定义未加权F=[(M@yp)[:nrhs]−rhs;g]。M不是默认单位阵，完整185维yp参与乘法；代数质量矩阵底行须为零。

复用[原静态CLI](../../../../../scripts/joule_mj1_7d_failure_equations.py)、[库](../../../../../src/degradation/joule_mj1_failure_equations.py)与[原Slurm](../../../../../slurm/joule_mj1_7d_failure_equations.sbatch)，不增加CLI或脚本。一次原四步模型重建、一次原返回点评价；0积分/0代数及一致初值求解/0native IDAKLU求解调用/0RPT/M，无原生检查点反序列化、状态修改/重排/扰动或重试/训练。[当前约定](../../../../../configs/joule_mj1_7d_returned_residual.json)为execution_approved=false、budget_consumed登记39263，具名批准仅作历史来源保留。

## 输入与资格门

六个显式SHA绑定与十个继承输入逐项核验。39262必须是已关闭的原SolverError，y/yp各185有限且同一t/layout；y/t/样点数/slice/scale/reference须与39150完全一致，与39155静态输入及参考方程匹配。物理源及installed环境沿原链核验；三项固定的诊断/观察身份工程差异逐SHA登记，不放宽旧39155用途的两路径白名单。

准备预检已实际通过：50项原运行源码中47项保持、3项工程差异精确登记；原33输入、9项安装源码/9包版本和native二进制通过继承链核验，另登记4项表达式及3项质量矩阵构建相关安装源码SHA。真实未批准CLI在版本/输入/原模型构造及输出前拒绝，旧39155作业额度仍为关闭状态。

读取实际mass_matrix.entries，维度与状态数匹配、全部有限、代数底行零；记录矩阵指纹/稀疏COO概况，并分别报告Symbol/CasADi的微分差和g。不缺省M/yp，不以截断或重排弥补缺测。缺字段/非有限/溢出/不完整backend均不标为完成。

F只用于该返回样点的方程一致性描述，不是native IDA加权残差、加权误差测试、锂守恒门、失败Newton矩阵或物理验收；不直接对比atol。parameter_truth_available、verdict_emitted、source_matched和physical_acceptance_evaluated保持false；完成此检查也不允许继续完整RPT或下一M。

## 批准前代码与预检（历史准备快照）

库33项、CLI81项回归及语法检查通过；包括非单位/非对角M、代数yp进入微分行、稠密/稀疏一致、错误尺寸/非有限与溢出不完成、历史作业额度拒绝和跨作业点/SHA门。旧独立表达式报告语义保持；新父报告已拥有yp，嵌套expression-only报告不再误称yp未保存。

实际安装版PyBaMM Matrix/StateVector与CasADi六状态算术载体通过：一次CasADi函数调用、实际Matrix接口及F输出；它不是原DFN，没有离散化或求解。首个载体缺少模型变量lookup接口，被参照门拒绝；补齐载体接口后通过，未据此修改生产代码。该六状态检查只验证接口，不代表原185维模型结论。

以上是批准前准备快照；实际执行结果如下，不能把六状态接口检查替代为原模型验收。

## 39263实际结果与边界

[最终状态检查](terminal_audit.json)、[完整返回点报告](returned_residuals.json)、[summary](summary.json)、[运行来源](source_manifest.json)和[提交清单](../returned_residual_submission.json)是本次唯一证据。旧39155批准/作业额度保持关闭；39262的同点y/yp、原39150状态/元数据及39155参照门全部匹配。

实际读取M为185×185稀疏矩阵、152个非零元，逐COO项核验为diag(I₁₅₂,0₃₃)，并非预设单位阵。指纹为`a48c040acfdbb76e47fb04c0812f5c13198e73217563592373985963c834a703`。点为t=3140.658969463359 s；两个backend均得到152个有限微分残差及33个有限代数残差。

| 自定义未加权残差块 | Symbol max abs | CasADi max abs |
| --- | ---: | ---: |
| M_d@yp−rhs（152项） | 1.0303e−13 | 1.1369e−13 |
| g（33项） | 1.1463e−11 | 1.0979e−12 |

数值属于原processed raw scaled方程坐标，没有与atol或物理门比较。结果确认该返回样点的矩阵/方程量可以完整评价，不证明失败Newton状态一致、原生WRMS收敛、物理有效、锂守恒或根因。原始RPT失败仍为IDA_CONV_FAIL，无完整协议或允许继续 M。

关闭回归先失败1项；记账后9个合成测试因夹具继承真实已消费作业额度而失败，已仅修复合成夹具默认值。最终CLI测试82项通过，真实关闭CLI在输入/输出/构建前拒绝。物理源50项、检查源3项、6显式与10继承输入、4项表达式及3项质量矩阵构建安装源码均在关闭前匹配。

stdout/stderr均为空；分配CPU时间36秒，即0.01分配核小时，TotalCPU零占位和MaxRSS空白不作实际零用量解释。当前公开solution字段无Newton/EWT getter，39150/39262的y_term均为空；完整原生失败上下文与installed binary构建身份仍有证据缺口，后续数值方法或binary选择须另行确认。

## 下一方法的源证据

[数值方法源码审阅](numerical_method_source_review.json)同时记录当前公开API、参考tag的logger通道和同实函数标量重排候选。参考tag的logger只发送时刻/调用编号消息；当前留存y_term为空。仅追加现有Python字段无法取得已验证的失败Newton/EWT向量。候选标量表达式尚未验证AD/Newton域，不作为修复或root cause；下一步数值实现或native观测方法须按根AGENTS §7确认。

## 保留与维护

本目录使用独立原子claim拒绝覆盖，保留唯一summary、来源与残差报告；准备证据放父目录。39150/39155/39262历史产物保持不变，原完整y/yp数组不复制。时间只写metadata，不用作文件名/目录名。
