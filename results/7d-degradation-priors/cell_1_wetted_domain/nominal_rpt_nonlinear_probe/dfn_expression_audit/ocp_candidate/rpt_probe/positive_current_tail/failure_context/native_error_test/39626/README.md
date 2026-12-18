# 39626：corrected trial 同点负极电流闭合静态检查

2026-10-28（客户端日期）；执行版本 `0270c4c`，独立批准 `call_46212fac42fa40d5b0358f334c5926b8`。CPUcompute/c10/4CPU/1h/no-requeue；COMPLETED/0:0，9秒，36分配核秒。实际CPU时间与峰值RSS不可得，不将sacct的0解释为实际CPU为0；运行额度已用完，不复用。

## 结果

从39394接受batch10结束boundary重建原batch11四步图一次，仅评价39486/call1189保存的REST2 corrected trial（t=2929.809829525303 s）。180=152+28、完整坐标/scale/reference及方程行映射通过；保留PyBaMM合法父子变量别名，不修改状态或顺序。一次点评价完成，18项登记变量各5值均有限，选定负极5行与5×180原坐标AD Jacobian有限。

- Symbol负极电流闭合最大绝对值：4.358398733063373e−12；CasADi同点：2.3863289816405953e−16。
- 模型反应总和与登记的主反应、SEI、镀锂、裂纹SEI体积电流之和逐元素相同；g与jtot−sum/area逐元素相同。
- 以上是原坐标代数行结果，不是native加权残差或精度门。不同后端的差异集中于第4负极行；本点不能确定差异的整条表达式来源或REST2停止因果。

## 证据与边界

| 文件 | 用途 |
| --- | --- |
| [summary.json](summary.json) | 实际计数、重建与完整元数据门 |
| [source_manifest.json](source_manifest.json) | 执行配置、23输入/22源码、scope_limits与actual_budget_counters |
| [negative_current_trial_audit.json](negative_current_trial_audit.json) | 同点g、18项分量与Jacobian原始数值 |
| [terminal_audit.json](terminal_audit.json) | 最终状态、批准记录、运行额度已用完与保留清单 |

0积分/IC/代数求解/IDASolve/私有运行时激活/编译/训练；未评价RHS、质量矩阵或完整DAE F，未扰动/投影/截断/重排/续接状态。正常pp公共依赖导入不等于私有库激活。没有runtime M指纹，未声称质量矩阵相等。

本点仅说明没有观察到所登记反应分项缺项，不能证明全域闭合或物理正确。39486及原39394的RPT失败判定保持；没有整段RPT、后续M、生产solver切换或7D posterior验收。source_matched=false、parameter_truth_available=false、verdict_emitted=false。

保留上述小型报告与本机空Slurm日志，不复制raw或数组；本轮未创建临时目录。上层入口见[阶段索引](../README.md)。
