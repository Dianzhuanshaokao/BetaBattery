# cell 1 M152接受态到M199的独立续接提案

**状态：38945已COMPLETED/0:0，M153–M199共47次尝试全部接受并保存restart，作业额度已关闭。** 本目录保存本次约定、准备核查和运行证据。7D参数识别、完整两mode RPT及全寿命闭环仍未完成。

[执行入口](../../../../scripts/joule_mj1_7d_coupled_continue.py)、[正式回归](../../../../tests/test_joule_mj1_7d_coupled_continue.py)与[Slurm入口](../../../../slurm/joule_mj1_7d_coupled_continue.sbatch)已实现。数值运行状态仍为planned。

## 输入与范围

- [运行规则](../../../../configs/joule_mj1_7d_continued_trajectory.json)显式绑定38708 `original_solver` 的M152原生状态、summary和本运行manifest SHA；不使用extended_backtracking状态。
- 新入口仅推进M153–199，各圈最多一次，最多47 M、0 RPT；到M199或首次失败立即停止，不执行M200、RPT200准备/放电、不补抽或重试。
- 沿用原joint 11D draw942、7D prior众数、100圈隐藏初态/储液假设、网格、Casadi safe容差和库存门；内部减步上限仍为5。可达域及空间平均修复沿已登记约定，不更改科学值。
- 原生状态保存于已完成DFN末态、外部边界remap之前；共享读取器返回接受的下一边界/Handoff，每圈仅映射一次，完整接受后才保存新原生态及边界账。

## 执行门与资源

CPUcompute、4 CPU、24h上限（最多96 CPU小时）。用户于2026-10-22明确批准本次固定范围，authorization已登记；不扩展至重试、RPT200或posterior。本次47次已消费，execution_approved=false并记录budget_consumed；38705未用47次与38708作业额度仍关闭。原准备阶段false约定由319837b保留，执行时true约定由bcfc487恢复，各自拒绝/执行证据不改写。

本次先保存并核对运行清单，再使用下列单次入口；前置命令非零时停止提交。以下命令已由38945消费，不得在已关闭作业额度下原样重提：

```bash
sbatch slurm/joule_mj1_7d_coupled_continue.sbatch \
  configs/joule_mj1_7d_continued_trajectory.json \
  results/7d-degradation-priors/cell_1_wetted_domain/continued_trajectory
```

原M101–152的接受记录只提供固定候选描述性链，不是7D posterior。该提案若完成，仅能补首个M区间的状态传播/守恒/成本证据；后续RPT准备、源R定义、11D不确定性传播及7D推断仍需验收。原38705 M152失败及38708诊断保留，不改写。

## 产物与维护

准备阶段只选择小型README和检查入Git。执行获批后逐圈保留summary、每步事件/轨迹、原生检查点及独立来源manifest；数组、状态和Slurm日志保留本机，完整接受门前不得发布可续接状态。输出存在时拒绝覆盖，不以此目录名代表最新结论。

循环记录使用唯一的`base_m153`等case标识及`cycle{}`，共享检查点读取器可直接选中；这些是同一个候选的不同周期，不是47个参数候选。summary分别记录已调用M次数、物理接受圈数与成功保存restart圈数；保存失败保留物理账及异常，非零停止，不能把已接受但未保存的周期当作可重载检查点。

## 准备核查

先捕获缺脚本模块RED，随后13项定向CPU替身检查及py_compile通过，覆盖批准状态、固定范围/来源、逐圈状态和LAM交接、首次失败停止、原始错误保留、保存异常与共享loader记录选择兼容。未运行DFN。

[准备检查](readiness_audit.json)核验真实6项源输入SHA、38708 own manifest和父manifest的角色、original_solver/M152及候选元数据，4项安装PyBaMM源码SHA仍与38708一致；实际未批准CLI退出1，目录内容未变、没有summary。该检查不反序列化或构造候选。module avail已在编写sbatch前核实gnu9/9.3.0及Miniforge/3，bash语法通过；这些是原未批准阶段的准备证据，当前已批准运行的数值行为仍待最终状态核验。

## 提交与运行

批准配置及源码提交为bcfc487；[运行清单](source_manifest.json)在单次sbatch前写出并重读核验，包含32项项目源码/约定、11项输入和4项安装backend源码SHA、环境版本、资源与批准。收到job ID后只追加slurm_job_id=38945，快照仍标记pre_submission；没有事后补造提交前清单。

Slurm权威启动记录为2026-10-22 13:35:26（集群本地），初始RUNNING/c11/4CPU、24h上限。Luna按至少60秒间隔只能读取查询，最终状态完成后结束任务；没有因观察超时重提，也没有因RUNNING的ExitCode=0:0声称成功。运行依赖保持到最终状态核验，旧38705/38708作业额度保持关闭。

## 运行中I/O等待快照

[中途诊断](runtime_diagnostic.json)记录Slurm elapsed17:13时主job/batch仍RUNNING/c11/4CPU，summary尚未生成，两日志各0字节。此前计算节点只能读取进程快照显示Python PID121227处于D(disk sleep)、约0.2% CPU，RSS134404kB，read_bytes106434560、write_bytes0；同节点SSH登录的Conda初始化也处D。`/home`为NFS4 hard挂载。这些证据支持I/O等待解释，尚未定位具体Python行、NFS故障或M调用阶段，不能据此判定DFN或物理门失败。

仅使用既有分配内的两个1秒srun步骤执行ps及/proc读取，均正常结束，没有调用DFN；它们的COMPLETED不代表主job完成。登录节点scontrol listpids因本地socket不可用失败，不是作业消失证据；sstat返回异常CPU时长与空RSS，未用其计量。未返回的本轮SSH诊断客户端已精确终止，未向主作业/Python发信号。没有取消、重排、重提或改变solver/输入；32源/11输入仍匹配，Luna继续仅查看进度（不改动）。该JSON是中途快照，不随未来日志变化改称最终状态结论。

同一主作业随后已产出summary；主线程在后续快照独立核实M153–159七圈各6/6事件、局部状态/边界/全锂池门及七份checkpoint实际SHA，最后记录M160/running。原17:13无summary与空日志事实保留为历史，不再解释为持续无进度；恢复原因/准确等待阶段仍未查明。stderr有SciPy插值与Newton/mxstep警告，但这些已完成圈没有solver_error_event，不把警告本身等同最终失败。该快照时作业仍继续，最终47圈结论见下节。

## 最终状态检查与结果

[最终状态检查](trajectory_audit.json)独立核验Slurm及实际记录：2026-10-22 13:35:26–14:20:18，44分52秒，c11/4CPU；M153–199连续47次实际forward调用、47圈接受、47份restart，0RPT/0M200/0重试。两个1秒只能读取诊断step与主batch分列。TotalCPU/MaxRSS没有有效记账，按分配时长折合约2.99核小时，不能当作实测CPU消耗。

| 核查项 | 结果 |
| --- | --- |
| 命名事件 | 47×6＝282步全部完成 |
| 保存轨迹 | 1410个数组的有限值、形状、时间单调及报告端点/容量增量核对通过 |
| 状态/边界 | 每圈局部状态、外部Li/EC及全锂池门接受，47次跨圈native SHA/Boundary/Handoff/LAM/来源记录一致 |
| 最大逐圈全锂余额绝对值 | 6.48398e−13 mol（原门2e−9 mol） |
| 新47圈全锂余额之和 | −2.29319e−11 mol |
| M101–199共99圈余额之和 | −4.41905e−11 mol，原条件锚点后的增量账 |
| M153 / M199放电容量 | 3.100422802 / 3.072582807 Ah |
| 最后原生状态 | m199_state.pkl，186×1有限，shared loader消费通过，SHA ff31eda5829300b91329fcb2ed3faa1e4950ef5f2c31afad12a67e8e2bc20eb6 |

47份原生状态逐一核SHA，最后一份另由公开共享loader读取且cache前后数组不变。它仍位于边界remap前：下一边界可达比例0.9852517017由Handoff另给，不把原生状态当作已重映射。该读取产生15次SciPy插值除法RuntimeWarning，已记录；文件和状态有限不代表完整插值在任意查询点有效。

stdout为空；stderr完整363行/20224B保留SciPy、Newton/Linesearch和mxstep告警。所有47圈solver_error_event及failure字段均null，逐圈最终事件/库存门均通过；不是新的故障重放或“增大减步次数修复”的证据。

将原M101–151、38708原设置M152及本次47圈按接受记录重组，技术链覆盖M101–199，未来容量99/400、未来RPT0/4、未来R0/102（全源R0/136）；RPT100容量锚点单列。该链沿原draw942/7D众数及100圈隐藏初态假设，未传播11D/隐状态不确定性；按新两mode提案，它没有执行RPT100完整0.5C尾段，不能重新命名为完整源协议生命周期。M200/RPT200、7D posterior、网格收敛和全寿命闭环仍未验收。

运行summary约1.46MB、轨迹594723B、47份native共387747737B及日志保留本机；小型检查/清单/索引入Git。当前execution_approved已关闭，实际CLI退出1并拒绝执行，原summary/清单未变；作业额度不得复用或补抽。
