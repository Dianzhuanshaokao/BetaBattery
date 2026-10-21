# M152求解失败的独立受控诊断提案

**状态：用户已批准，准备提交，尚无数值结果。** [合同](../../../../configs/joule_mj1_7d_cycle_diagnostic.json)绑定38705已接受M151的原生状态、summary/manifest SHA及原base/domain科学输入；不使用M152失败态，不复用剩余47次预算。

## 固定对照

| case | 输入 | 唯一控制量 |
| --- | --- | --- |
| original_solver | 同一SHA核验的M151末态与接受边界 | Casadi safe原max_step_decrease_count=5 |
| extended_backtracking | 独立重载同一M151末态与接受边界 | max_step_decrease_count=10 |

原7D prior/向量、11D draw、100圈隐藏状态假设、fixed physics、mesh、rtol/atol、dt_max及2e−9mol/1e−11m³门均保持。本机PyBaMM26.4.3签名核实默认count=5；增大此数只用于检验内部减步次数限制是否影响当前失败，不是已证明的修复。原stderr中的9.375s是safe自适应减步后的值，不是新设置。

每case独立调用一次M152，最多2次M、0RPT，无替补/外部重试，不运行M153或posterior。任一数值/物理门拒绝只结束该固定case，另case仍是事先登记的对照；程序异常明确记录并返回非零。保存已算步骤与原始callback错误，失败不给continuation checkpoint。某case成功也不等于物理根因已确定或长期模型已验收。

原始SolverError捕获补丁已在38694终态后集成为9f64827；与隔离345a145两文件相同，22项组件/替身检查保持有效，临时检出已移除。诊断CLI另外通过10项定向替身检查，含未批准/已消费/源资格/固定case及保存异常保留证据；没有实际求解。源/输出不覆盖38705。

[准备核查](readiness_audit.json)对应70ed7ea未批准合同，只读核实实际M151的summary/manifest/state及科学输入SHA、prior来源和Boundary/Handoff重建，并实际调用未批准CLI确认退出1且不写科学产物。原生域比例0.9899109171、目标边界0.9897989672分列，未反序列化或新建候选。用户随后明确批准5/10控制与2M独立预算；该授权变更不改写历史准备核查，组件检查不替代数值结果。

## 拟用资源与保留

CPUcompute、4CPU、24h上限，固定2次M。README和小型manifest/诊断报告可选择入Git；完整summary、原生接受态、轨迹和Slurm日志保留本机。当前目录只含提案索引与准备核查，不存在计算产物。

批准后使用已核验模块的[独立sbatch](../../../../slurm/joule_mj1_7d_cycle_diagnostic.sbatch)：

```bash
sbatch slurm/joule_mj1_7d_cycle_diagnostic.sbatch \
  configs/joule_mj1_7d_cycle_diagnostic.json \
  results/degradation_priors/cell_1_wetted_domain/cycle_diagnostic
```
