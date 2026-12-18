# M152求解失败的独立受控诊断提案

**最终状态：38708两个case均完成并接受，但未复现原M152失败。** Slurm COMPLETED/0、c4、4分18秒；实际2次M152、0RPT、0M153，无额外重跑。[规则](../../../../configs/joule_mj1_7d_cycle_diagnostic.json)已关闭本次批准，旧38705/38694运行额度不复用。[运行源码/输入快照](source_manifest.json)登记执行提交c2d943a及M151来源。

## 固定对照

| case | 输入 | 唯一控制量 |
| --- | --- | --- |
| original_solver | 同一SHA核验的M151末态与接受边界 | Casadi safe原max_step_decrease_count=5 |
| extended_backtracking | 独立重载同一M151末态与接受边界 | max_step_decrease_count=10 |

原7D prior/向量、11D draw、100圈隐藏状态假设、fixed physics、mesh、rtol/atol、dt_max及2e−9mol/1e−11m³门均保持。本机PyBaMM26.4.3签名核实默认count=5；增大此数只用于检验内部减步次数限制是否影响当前失败，不是已证明的修复。原stderr中的9.375s是safe自适应减步后的值，不是新设置。

每case独立调用一次M152，最多2次M、0RPT，无替补/外部重试，不运行M153或posterior。任一数值/物理检查拒绝只结束该固定case，另case仍是事先登记的对照；程序异常明确记录并返回非零。保存已算步骤与原始callback错误，失败不给continuation checkpoint。某case成功也不等于物理根因已确定或长期模型已验收。

原始SolverError捕获补丁已在38694最终状态后集成为9f64827；与隔离345a145两文件相同，22项组件/替身检查保持有效，临时检出已移除。诊断CLI另外通过10项定向替身检查，含未批准/已消费/源资格/固定case及保存异常保留证据；没有实际求解。源/输出不覆盖38705。

[准备核查](readiness_audit.json)对应70ed7ea未批准规则，仅读取核实实际M151的summary/manifest/state及科学输入SHA、prior来源和Boundary/Handoff重建，并实际调用未批准CLI确认退出1且不写科学产物。原生域比例0.9899109171、目标边界0.9897989672分列，未反序列化或新建候选。用户随后明确批准5/10控制与2M独立运行额度；该批准变更不改写历史准备核查，组件检查不替代数值结果。

## 拟用资源与保留

批准的资源为CPUcompute、4CPU、24h上限，固定2次M。README和小型manifest/诊断报告可选择入Git；完整summary、原生接受态、轨迹和Slurm日志保留本机。当前产物与核查范围见下方最终状态记录。

本次已执行的[独立sbatch](../../../../slurm/joule_mj1_7d_cycle_diagnostic.sbatch)命令如下，运行额度已用完后不得原样重提：

```bash
sbatch slurm/joule_mj1_7d_cycle_diagnostic.sbatch \
  configs/joule_mj1_7d_cycle_diagnostic.json \
  results/7d-degradation-priors/cell_1_wetted_domain/cycle_diagnostic
```

## 实际结果与解释边界

[最终状态检查](diagnostic_audit.json)核实30项源文件、11项输入、4项安装源码及环境版本，12步/60数组的有限值、时间、形状和端点，两个原生检查点SHA及各186维状态读取；原始源/结果未改写。

| case | 六事件/局部状态/边界/锂量门 | M152容量 [Ah] | 全锂池余额 [mol] |
| --- | --- | ---: | ---: |
| original_solver（5） | 全部接受 | 3.101118432318 | −4.38399e−13 |
| extended_backtracking（10） | 全部接受 | 3.101118433174 | −4.13947e−13 |

两个case容量差约8.56e−10 Ah，solver_error_event及failure traceback均为null；内部Newton/linesearch、mxstep及插值warning仍保留在日志。由于原设置5也成功，本次结果不支持将38705失败归因为内部减步上限，或将10作为已验证的必要修复。新批次、节点或初始化数值路径的影响尚未隔离；旧失败点内部状态不可得。

旧M152与本次original_solver的CC1/CV1前缀十分接近：最大容量变化差约2.07e−9 Ah，CV1末时差约1.12e−5 s。来源检查点/参数绑定及聚合初态账相符，仍不能据此前缀判定完整DAE初始化或旧CC2失败路径相同。

保留原始数值设置的original_solver作为描述性链延续：接受记录从38705的M101–151拼接本次M152，未来容量覆盖52/400；RPT100锚点单列，未来RPT和R仍无模型预测，M153及以后保持缺失。该组装仅读取原记录，不新求解、不筛选实测残差，也不是7D参数后验或完整闭环。

## 来源与保留说明

提交清单初次生成因假定第三方Simulation源码位于包根目录而失败；作业已提交一次，因此随后用实际模块定位补记post_submission快照。Git工作区/源码/输入与批准提交c2d943a一致，检查再次核实SHA；没有为补清单重提作业。此时点说明保留在manifest，不重写成提交前快照。

summary的source_manifest_sha256指输入38705的manifest，其路径在source_paths中；本目录source_manifest.json是38708自身运行快照，二者角色不同，输入SHA已核对匹配。当前批准关闭仅改变批准记账字段，执行时true规则可由c2d943a恢复。完整summary、约16.5MB原生状态、轨迹和日志本机保留，索引/manifest/约33KB检查选择入Git。

## 后续共享消费检查

[共享读取器](../../../../src/degradation/joule_mj1_checkpoint.py)从明确的case/cycle和summary/manifest/native SHA读取接受态，重建Boundary/Handoff与机械LAM，不提前应用边界remap。[无求解检查](checkpoint_consumer_audit.json)使用真实38705 base/M151及38708 original_solver/M152：各186×1状态有限、缓存前后数组不变、源文件未改，M151下一边界比例与M152原生域比例一致。该核查在本作业结束后使用新读取器执行，不改写38708执行源码或数值结果。

两次重载各出现15次SciPy `_interpolate.py:501`的`invalid value encountered in divide` RuntimeWarning，定位重读亦相同；警告与状态有限值检查分别记录，不据此推断完整插值轨迹均有效。读取器及诊断定向替身检查33项通过，实际用完运行额度CLI退出1且未创建输出；没有DFN/M153或新的运行额度。后续区间仍须具体执行规则，文件可读不允许续跑。
