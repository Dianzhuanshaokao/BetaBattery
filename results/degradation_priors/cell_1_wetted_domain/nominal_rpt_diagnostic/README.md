# Cell 1 名义RPT单批时间顺序诊断

状态：用户已明确批准本次独立单批诊断，**已单次提交39146，终态待核验**。39065已耗尽预算，不从其未执行的18批或1M借用次数。

## 固定范围

- [合同](../../../../configs/joule_mj1_7d_rpt_diagnostic.json)SHA绑定39065终态summary、运行manifest及已接受的batch0原生末态；按原边界重建后只调用RPT100 batch1一次（0.5C首个参考电压点，4个计划步骤），0次全RPT、0次M，不重跑0.1C放电。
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

执行源775521d；39146于2026-10-23 14:59:49集群本地启动，首查RUNNING/CPUcompute/c10/4CPU，24h上限，Requeue=0/Restarts=0。[提交前快照](../nominal_rpt_diagnostic_submission.json)已在sbatch前落盘重读，冻结52源、27输入、5安装PyBaMM文件及包版本；job号和scheduler观测在提交后分字段绑定，不改原快照时间。日志位于`slurm_logs/mj1_7d_rpt_diag-39146.out/.err`。仅启动状态，不代表完成任何步骤或物理接受；Luna只读轮询中。
