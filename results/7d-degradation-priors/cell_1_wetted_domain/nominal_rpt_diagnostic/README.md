# Cell 1 名义RPT单批时间顺序诊断

状态：39146已最终状态**FAILED/1:0，作业额度已关闭**。原批准约定由775521d保留，当前execution_approved=false。39065已耗尽作业额度，不从其未执行的18批或1M借用次数。

## 固定范围

- [约定](../../../../configs/joule_mj1_7d_rpt_diagnostic.json)SHA绑定39065最终状态summary、运行manifest及已接受的batch0原生末态；按原边界重建后只调用RPT100 batch1一次（0.5C首个参考电压点，4个计划步骤），0次全RPT、0次M，不重跑0.1C放电。
- 同一draw942、7D众数、隐态、prior、solver safe/rtol/atol/减步5、网格、边界映射及2e−9 mol门。CPUcompute/4CPU/24h，失败即停，无重试/补抽/替补，不训练；只记录NumPy当前随机状态，不重设seed。
- 步骤callback记录最近start/end和可信失败相位；不把step-end当作命名event或物理接受。作用域内仅包装原PyBaMM26.4.3时间校验，记录ValueError时首个违规段边界的精确值/hex、有界摘要及原异常；不排序、去重、修复时间或改积分器。退出恢复原静态方法，observer失败不遮蔽原ValueError。

## 入口与产物

| 入口/产物 | 用途 |
| --- | --- |
| [CLI](../../../../scripts/joule_mj1_7d_rpt_diagnostic.py) / [Slurm](../../../../slurm/joule_mj1_7d_rpt_diagnostic.sbatch) | 独立单批调用；批准前拒绝、拒绝已有输出 |
| `summary.json`（运行后生成） | 当前步骤、原失败信息、耦合门与实际单批次数 |
| `time_ordering_failure.json`（仅发生对应异常时生成） | 原时间校验的有限性/非法边界/精确浮点表示，不是修复结果 |
| `source_manifest.json`（运行后生成） | 输入/源码/检查点SHA、NumPy随机状态和安装Solution源码SHA |
| `trajectories.npz`及通过门后的native（运行后生成） | 小范围诊断证据，本机保留，失败不伪造轨迹/续接 |

成功也仅证明这一次单批重放，不能证明整个0.5C模式/两mode RPT、M101或7D posterior；失败须以新捕获相位和实际违规时间定因，不从39065缺失solution猜测。代码中的静态时间数组复现只证明一种可能路径，不能替代实际DFN证据。

## 本次提交

执行源775521d；39146于2026-10-23 14:59:49集群本地启动，首查RUNNING/CPUcompute/c10/4CPU，24h上限，Requeue=0/Restarts=0。[提交前快照](../nominal_rpt_diagnostic_submission.json)已在sbatch前落盘重读，固定52源、27输入、5安装PyBaMM文件及包版本；job号和scheduler观测在提交后分字段绑定，不改原快照时间。日志位于`slurm_logs/mj1_7d_rpt_diag-39146.out/.err`。仅启动状态，不代表完成任何步骤或物理接受；Luna仅查看进度（不改动）中。

## 最终状态与实际定位

39146于2026-10-23 15:13:02集群本地结束，CPUcompute/c10/4CPU，13分13秒，Requeue=0/Restarts=0。实际1个batch尝试、0整场RPT/0M，无重试；约0.8811分配核小时，不是实测CPU利用率，TotalCPU/RSS记账无效或缺失。作业额度已消费关闭，后续未执行步骤不可借用。

[最终状态检查](terminal_audit.json)保存完整原异常、精确时间观察、artifact/log SHA及核验范围。REST1（step2/4）是未结束step-start定位的实际活动步骤；pulse/REST2未尝试。首个CC虽先于REST1返回，但没有保留下可核验的step solution，completed_event_count仍为0，不补记命名事件或物理接受。没有接受native，22字节NPZ为空数组包；失败不暴露可续接状态或脉冲R。

原校验在Casadi `solution + current_step_sol`追加处拒绝：1610段全部finite，段1608→1609各为单点，边界同为`3125.4691017031005 s`（`0x1.86af02e1932a1p+11`），差`0.0 s`。这是39146已捕获的时间拼接失败，不是已确定的非线性/物理根因；实际外层dt与失败状态向量尚未采集。39065没有相位观察，不能用本次相位反写旧报告。没有排序、去重、时间修复、solver更改或重跑。

根独立核验52源/27输入/5安装源码与runtime48源对应项，summary/time事件完全一致，精确hex/步序/空NPZ/无native通过；关闭CLI拒绝输出，即使翻回批准flag也因budget_consumed拒绝。summary15921B、runtime manifest19267B、时间事件2980B、原日志本机保留，小型检查/索引纳入Git。下一步先做无求解时间拼接溯源；完整RPT与7D posterior仍未交付。
