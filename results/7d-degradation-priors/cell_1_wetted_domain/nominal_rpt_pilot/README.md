# Cell 1 名义RPT100尾段与M101独立验证

状态：独立Slurm作业39065已最终状态FAILED/1:0，CPUcompute/c4，4CPU，elapsed01:13:06，2026-10-23 09:02:28–10:15:34（cluster local）。Requeue=0、Restarts=0，无重提；本次作业额度已关闭。提交前源码144df582e82f20a10be9d682e86d02a537060efa，runtime文档HEAD角色见下文；原批准配置可由144df58恢复。

## 运行规则

- [独立约定](../../../../configs/joule_mj1_7d_rpt_pilot.json)固定同一11D joint draw942、7D众数、原100圈隐态、solver/减步5、网格及库存门，4CPU/24h，最多一次RPT100尾段（20批/74步）和完整成功后的一次M101（6步）。
- [方法约定](../../../../configs/internal/joule_mj1_rpt_protocol.json)采用Fresh34点首行电压代理，RPT100的0.1C前缀条件化且未模拟；0.1C容量观测与全部规定步骤完成后的M续接分开，source_matched及源停止/取样时刻资格仍false。
- 每个RPT批次后应用同一可达域/库存边界更新。首次失败停止，不重试、补抽或替补，不M102、不RPT200、不训练，不复用任何历史作业额度。原技术M101–199链不改称已包含该RPT尾段。

## 入口与保留内容

| 内容 | 用途 |
| --- | --- |
| [薄CLI](../../../../scripts/joule_mj1_7d_rpt_pilot.py) / [Slurm入口](../../../../slurm/joule_mj1_7d_rpt_pilot.sbatch) | 已批准单次运行，拒绝重复输出和范围扩展 |
| `summary.json`（运行后生成） | 逐批尝试、事件/库存门、源/模型SOC响应、M101及失败信息 |
| `source_manifest.json`（运行后生成） | 首次数值尝试前的运行源、配置与输入SHA |
| `trajectories.npz`、`*_state.pkl`（运行后生成） | 轨迹与通过耦合门的批次原生末态，保留本机，不整目录纳入Git |

提交前[快照](../nominal_rpt_submission.json)登记48源/20输入/4安装后端SHA与版本，提交后只绑定job39065及关闭默认requeue的scheduler记录，保留pre_submission时间/来源；它存放在父目录，避免触发CLI的空输出门。运行中不修改固定源码/科学输入，结束后登记实际调用数、最终状态和未验证项；失败证据与已消费作业额度不得自动清除或复用。新协议尚无实际DFN通过结论，不能据组件通过宣称7D识别、完整寿命或参数可辨识性成立。

## 已核实的运行前缀（不是整场通过）

elapsed12:13时首次读到运行summary/manifest：batch0的0.1C完整放电2/2事件完成并通过耦合门，容量3.184723918983706 Ah、全锂余额−1.3405665466592609e−12 mol。RPT协议尝试1、M尝试0；elapsed22:36时同一job仍RUNNING/c4，首个0.5C四步批次尚未发布最终状态，不能据此猜测其内部步骤位置或判为失败。stderr同类mxstep/Newton告警保留，尚不等于最终状态SolverError；首次summary之前的启动等待原因未核实。

runtime manifest记录git_head=cdb43c9d8f0904468141137ae987ec468b9f1fe5；提交前head=144df582e82f20a10be9d682e86d02a537060efa。根已逐项核对runtime46源及config SHA与提交前快照相同，两HEAD针对48固定源的Git diff为空；差异只有提交证据/文档，不是科学源码漂移。

batch0原生末态`rpt100_batch_0_state.pkl`为8004851字节、SHA256 `422827c827e996ea6b6361a81039c0377430e56591afcb69f3b88342ac912843`。根以当前SHA绑定summary/manifest、显式batch_index=0经共享loader独立重载，186×1状态全有限；scope=protocol_batch、full_rpt_protocol_complete=false、next_m_cycle=None，并验证M101来源门拒绝该单批状态。此核对没有调用ODE/DAE，只证明这个已接受批次的保存/读取与门语义，不证明后续0.5C模式或M101完成。

独立只能读取数值审阅以提交快照绑定的安装版PyBaMM26.4.3为准：safe积分网格使用`t_eval-t_min`，因此stderr中极小t/h是窗口内部量，不足以证明协议绝对时间未推进；减步上限5不是IDAS最小步长。当前没有最终状态traceback/活动step证据来归因，不能据静态代码风险更改solver。最终状态后需结合forward.failure_traceback、solver_error_event、failed_active_phase及step_results区分初始代数失败、积分减步耗尽和命名事件未完成。

[运行中进程诊断](runtime_diagnostic.json)保留两个在原分配内完成的只能读取步骤39065.0（ps）与39065.1（stdlib /proc采样），各2秒/exit0，不是RPT/M或新作业。Python907839在1.0013346秒样本内保持R态、CPU增加1.0秒，读写计数增量0，证明该样本正在计算；不证明整段协议时间推进或完整CPU成本。诊断时主job仍RUNNING/c4，summary仅1批2步接受、batch1运行、M0。SSH只能读取ps此前20秒超时，未改变主job；启动等待原因和数值困难原因仍未确定，不放宽门或重提。

## 最终状态与证据边界

[最终状态检查](terminal_audit.json)独立核对48源/20输入/4安装后端、10个轨迹数组（550个时间样点）的有限值/形状/严格时序/端点，以及SHA绑定最终状态summary的batch0原生loader。实际1次RPT协议、2批尝试：batch0接受2/2事件，batch1未接受，M0；余18批/1M不可复用，当前execution_approved=false并登记budget_consumed。约8MB原生状态、107842字节summary、12799字节轨迹及原日志继续本机保留，小型检查与本索引纳入Git。

batch1的原始异常为`ValueError: The all_ts time vector must be strictly increasing across all segments of the sub-solutions.` 完整traceback指向CasadiSolver._integrate_single追加`current_step_sol`、Solution.__add__和_ensure_sorted_t的跨segment顺序检查。四个计划步骤均只有missing_step_solution，solver_error_event=null，实际活动步骤/违规时间值没有被当时记录；**不能把第一条缺失记录说成已证实在首个CC步骤失败**，也不能确认是浮点、event处理或物理状态中的哪一个根因。

已接受0.1C容量可单独进入现有局部比较：源RPT100为3.19471Ah，模型3.184723919Ah，模型减源−0.009986081Ah。它是11D条件起点的锚点描述，不是未来验证；未来循环/RPT容量/R覆盖均0，脉冲R0/136，无LLI/LAM补值、无likelihood/posterior或参数真值结论。未改prior、solver、门或原数据；下一阶段先补活动步骤及异常时间向量的观察证据，再另行提出独立数值诊断作业额度。
