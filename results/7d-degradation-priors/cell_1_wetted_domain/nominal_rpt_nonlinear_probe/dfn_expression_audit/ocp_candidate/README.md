# 保存点的等价OCP候选对照

## 状态与范围

experimental：方法与代码开发已批准，入口准备完成（143项相关检查通过），39264已COMPLETED/0:0、12秒、c4/4CPU，作业额度已关闭；a515811保留执行时约定，未用作业额度不可复用。此目录属于同一OCP表达式问题；父目录保留39155原式比较，原39263返回态残差及所有历史作业额度保持关闭。

复用原静态CLI/Slurm，原式与候选各重建一次原四步实验，仅评价39262同一185维保存y/yp。原式的Symbol量先匹配39263参照；候选在参数副本上只替换负极OCP函数，固定系数、prior、11D/7D/隐态、容差、网格与物理门不变，不改默认绑定。构建参考坐标的常量OCP调用原式，随状态变化的OCP调用稳定式；避免初始OCP浮点差改变raw-state坐标，不设置额外offset或修改状态。两者状态布局及实际M须一致，再比较RHS、g、负极OCP、未加权F及CasADi的代数状态Jacobian块。

这些是同一返回点的数值表达式量，不是失败Newton态、IDA加权残差、完整Newton矩阵或物理通过结论；不与atol比较。0积分、0代数/一致初值求解、0 IDAKLU求解调用、0RPT/M；不加载pickle、修改或扰动状态，不重试或训练。本次批准仅覆盖此独立静态对照，不扩展为积分或训练批准。

## 入口与批准前准备证据

- [运行规则](../../../../../../configs/joule_mj1_7d_ocp_expression.json)：已完成并关闭39264作业额度；历史批准记录范围为原式/候选各一次四步重建、同一保存点各一次评价，CPUcompute/4CPU/1h/no-requeue。
- [CLI](../../../../../../scripts/joule_mj1_7d_failure_equations.py)与[库](../../../../../../src/degradation/joule_mj1_failure_equations.py)：复用原入口，未新增Slurm脚本。
- [准备核验](../ocp_candidate_readiness.json)：143项CLI/库检查、五项显式SHA及继承输入链、50项当前源码和原39262历史链核验通过；真实未批准入口在输入/输出/构建前拒绝。常量/动态OCP路由用真实ParameterValues处理核验，四状态算术载体用真实PyBaMM/CasADi通过接口；均未重建DFN。

成对评价中途失败时保留已确定的pair调用数，部分case数不可得则记null，不记为0；不会重试。数值对照的完成只表示同点表达式可比较，不允许继续RPT或下一M。

## 39264实际结果

[最终状态检查](terminal_audit.json)、[原始对照](ocp_expression_candidate_audit.json)、[summary](summary.json)、[运行来源](source_manifest.json)与[提交清单](../ocp_candidate_submission.json)保留本次唯一结果。原式/候选各一次四步重建、一次同点Symbol/CasADi评价，零积分/IC/代数求解/原生求解调用/RPT/M。

185维slice/scale/reference及实际M完全匹配；M指纹仍为`a48c040acfdbb76e47fb04c0812f5c13198e73217563592373985963c834a703`。负极浓度/sto差值均为0，CasADi代数状态Jacobian块1089项有限，差值max abs为2.9061e−12；该块不是IDA完整Newton矩阵。

| 未加权F max abs | 原式 | 候选 | candidate−baseline max abs |
| --- | ---: | ---: | ---: |
| Symbol | 1.1463e−11 | 1.1463e−11 | 2.0522e−12 |
| CasADi | 1.0979e−12 | 4.8872e−12 | 4.8869e−12 |

候选在原式求解轨迹的此点未降低最大静态残差。OCP差值max abs为Symbol 1.1458e−13 V、CasADi 2.5818e−13 V；其静态结果不证明积分表现、失败Newton态或REST1根因，不与atol比较，也不允许继续完整RPT/下一M。

50项运行源码、3项检查源码和5项直接输入在关闭前匹配；执行提交的53个Git源blob也与manifest吻合。关闭回归先RED失败1项；合成fixture一度使用占位SHA失败1项，改为保留真实SHA的未批准副本后104项CLI回归通过；真实关闭入口拒绝且不创建输出。报告及历史批准记录保留，当前execution_approved=false、budget_consumed已登记39264。

Slurm Requeue/Restarts均0；48分配CPU秒为0.01333分配核小时，实际CPU/峰值RSS不可用。stderr只有ParameterValues.update的弃用警告，无traceback；不据此更改安装环境或本次源码。

## 保留与维护

只保存本次唯一summary、来源与对照报告；同名输出拒绝覆盖。准备证据与运行结果分开标记，不复制原生全数组，不改父目录及39263历史产物。时间只写入元数据。

## 后续受控积分

[候选单批积分入口](rpt_probe/README.md)已执行39265，REST1以IDA_ERR_FAIL失败且作业额度已关闭，运行证据见该索引；从39065接受检查点验证一次batch1，不从本次静态保存点继续积分。39264的约定/报告/最终状态保持历史快照，作业额度不可复用。
