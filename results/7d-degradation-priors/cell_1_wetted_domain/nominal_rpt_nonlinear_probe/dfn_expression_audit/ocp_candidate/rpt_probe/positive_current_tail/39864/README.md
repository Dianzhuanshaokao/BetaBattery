# 39864：99圈M接受，RPT200体积边界拒绝

执行提交`a8a20d2`；独立运行额度CPUcompute/c10/4CPU/24h/no-requeue，最终状态FAILED/1:0，耗时679秒，2716分配CPU秒（约0.7544分配核小时）。实际CPU时间及峰值RSS未由sacct有效提供。

## 实际范围与结论

- 从39681接受M101原生状态开始，M102–M200共99圈/594命名事件全部接受，边界/handoff/LAM逐圈传播；没有重跑RPT100。
- RPT200尝试19批，接受18批/70步。batch18的0.1C CC至2.5V、CV至0.05C两事件完成，随后`cycle_boundary_rejected`；无SolverError/异常traceback。
- 拒绝原因`solid_displacement_does_not_match_pore_volume_change`：残差−1.7543464261663085e−11 m³，原体积门1e−11 m³。该批反应Li余额−1.6346814310161384e−14 mol；没有放宽门或续接失败态。
- 原接受前缀最大绝对Li残差7.211176100696548e−13 mol、体积残差3.952135966937399e−12 m³；均在原检查内。接受映射检查664条，包含被拒批次的总检查666条；接受布局180维366条、181维298条。
- 117份接受态的writer往返/cache记录与文件SHA核验通过；117个NPZ共3320个有限数组、664条严格递增时间序列。没有额外反序列化检查点。
- batch18虽得到solver容量合计3.137125707580352 Ah，但不属于通过耦合门的RPT容量观测；未发布该批接受态，不允许M201。

## 运行额度与资格

本次运行额度已用完，余下RPT步骤不可复用。0M201/私有激活/原生编译/训练/production切换。仍是固定draw942、7D众数/迁移隐态的条件技术结果，RPT100前缀未模拟、source_matched=false、无7D posterior。根因尚未确定；正在做源码/保存标量的仅读取计量溯源，不运行新DFN或修正旧判定。

Slurm stderr仅有SciPy `RuntimeWarning: invalid value encountered in divide`，影响未确定；原日志保留。

## 证据与保留

| 文件 | 用途 | 维护 |
| --- | --- | --- |
| [run_audit.json](run_audit.json) | 原检查、失败标量、布局/数组检查与117份状态索引 | 小型可审阅证据，纳入Git |
| [terminal_audit.json](terminal_audit.json) | 调度最终状态、运行额度已用完与产物SHA | 小型证据，纳入Git |
| [source_manifest.json](source_manifest.json) | 本次来源、执行批准、原配方和源码身份 | 原始运行manifest，纳入Git |
| [execution_claim.json](execution_claim.json) | 本作业唯一执行身份 | 原始记录，纳入Git |
| summary.json及117组JSON/PKL/NPZ | 完整逐圈/批次证据；summary约5.98MB、PKL约1.11GB | 本机保留，不入Git；不删除或覆盖 |

所有历史来源与旧失败保留，未清理数据或状态文件。恢复和未来使用必须从有资格的接受态开始，并另行批准方法/计算运行额度。

[保存标量体积检查](volume_ledger_audit.json)逐项复现拒绝值；安装版pp/26.4.3源码显示动态a_k与固定a_typ进入不同体积表达式，属于待检验结构线索，非因果结论。尚缺同点a_k/a_typ、各膜/金属体积贡献与初始层修正；不因线索修改守恒门或旧拒绝。
