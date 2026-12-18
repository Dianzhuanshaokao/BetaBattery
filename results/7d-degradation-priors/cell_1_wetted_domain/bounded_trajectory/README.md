# cell 1 可达域 M101–M199 基准轨迹提案

**最终状态：38705在M152的CC2求解失败后停止，未完成M199。** Slurm为COMPLETED/0、CPUcompute/c5、43分39秒；该退出码表示固定尝试已终止，不能作为轨迹完成证据。本次实际1 RPT＋52 M尝试，其中M101–151共51圈接受；剩余47次不可复用。运行规则[`joule_mj1_7d_bounded_trajectory.json`](../../../../configs/joule_mj1_7d_bounded_trajectory.json)已关闭批准。[源码与输入快照](source_manifest.json)保留执行时a5fe6a2的27项源文件、8项输入SHA、安装backend SHA及环境版本，原summary/轨迹不改写。

## 范围与接受标准

- 固定一个基准候选，沿用同一11D联合draw、RPT100隐藏状态假设、7D prior众数、MJ1参数/几何、solver/网格及`2e−9 mol / 1e−11 m³`逐批门；使用已回归的26.4.3空间平均作用域修复。
- 从该候选自己的RPT100名义完整放电起步，最多1次RPT放电与99次M尝试（101–199）。任一事件、局部状态、侧账或全锂池门拒绝即停止；失败不补抽、不重试；24小时到时不自动续跑。
- 每个接受周期保存六步事件/轨迹、接受边界账、机械LAM、来源来源记录以及SHA绑定的精简DFN末态；核验保存/重载状态逐元素相同，逐圈发布summary。保存末态位于外部边界映射前，不能跳过边界重映射或仅凭pkl启动新作业额度。
- 到M199停止，不执行M200或跨越RPT200；不生成未来RPT电阻/容量预测，不定义误差模型、posterior或参数正确性结论。若99周期全部接受，未来逐圈容量的预期覆盖仅99/400。

本次目标是验证耦合模型在首个较长M区间的守恒、状态传播与计算成本，为7D识别的纵向前向模型提供依据；它不替代7D后验与101–500完整闭环。名义M协议不是实测连续I(t)，未知准备/日历历史继续保留限制。

[执行准备核查](readiness_audit.json)对应提交7ed0f01的未批准约定，核实继承配置 SHA、JSON/AST和未批准CLI拒绝：退出码1，未生成summary、轨迹或状态。用户随后明确批准本次独立作业额度，当前约定批准变更不改写该历史核查。获批后的长区间数值运行尚未验证，未运行测试套件。响应入口的`all_fixed_attempts_terminal`只表示固定尝试最终状态；验收99圈仍须逐项核对实际周期覆盖与接受门。

## 拟用资源与产物

沿用[`joule_mj1_7d_response.sbatch`](../../../../slurm/joule_mj1_7d_response.sbatch)：CPUcompute、4CPU、24小时、mem=0。既有精简检查点约8MB/圈；99圈约0.8GB是根据现存产物的量级估计，不是硬性输出上限。原状态、raw和历史报告均保留。

已获批的提交命令（执行状态以Slurm和后续运行记录为准）：

```bash
sbatch slurm/joule_mj1_7d_response.sbatch \
  configs/joule_mj1_7d_bounded_trajectory.json \
  results/7d-degradation-priors/cell_1_wetted_domain/bounded_trajectory
```

本目录README及小型manifest/检查可选择入Git；native状态、轨迹、完整summary和Slurm日志保留本机复现。失败保留完整traceback和最后已接受记录，不能将开始记录当作完成事件。

本次stdout/stderr为`slurm_logs/mj1_7d_response-38705.out/.err`。38705与38694交同一GPT-6-Luna-Max代理至少60秒间隔只能读取监控，失败不自动重提；27项运行源和输入保持不变，最终状态后才核对实际覆盖、接受门、检查点与作业额度已关闭。

首次权威查询已确认38705为RUNNING/c5、4CPU/1任务、24h上限（elapsed00:01:15）；该调度状态不代表RPT或任一M周期完成。27项源与8项输入SHA复查一致。

## 运行中的首两圈检查点核查

[交接检查](checkpoint_handoff_audit.json)读取本作业实际接受的M101/M102精简状态，核实SHA、186维有限状态、缓存不改数组、边界与handoff重建、机械LAM及来源记录，M101边界目标与M102原生起点比例一致。未新建模型、运行ODE/DAE或restart作业；27项源/8项输入SHA保持。检查的summary哈希只标识当时读入的运行快照，后续summary会更新；首两圈核查不替代99圈最终状态验收。

## 最终状态证据与失败边界

[最终状态检查](trajectory_audit.json)核实310个已保存事件步骤、1550个数组的有限值/形状/时间/端点与51个原生检查点SHA；最后M151的186维状态另行读入、核对有限且缓存后数组不变。51个检查点约408MB，完整summary/轨迹/日志留本机，仅本索引、manifest及小型检查入Git。

| 项目 | 已观察结果 |
| --- | --- |
| RPT100 | 2/2命名事件完成，放电容量3.1847239138 Ah |
| 接受M区间 | M101–151，共51圈，各6/6事件并通过既定保存轨迹局部状态/侧账/全锂池门 |
| M101/M151容量 | 3.1570035343 / 3.1018194263 Ah，固定候选描述量，不是参数真值 |
| 最大逐圈反应Li/全锂池残差 | 约7.9842e−13 / 7.9842e−13 mol |
| M151累计全锂池残差 | −2.0820e−11 mol；门限仍是逐圈2e−9 mol |
| M151原生域→下一边界比例 | 0.9899109171→0.9897989672 |
| M152 | CC1、CV1完成，CC2积分失败；无合格M152末态，未执行后续周期 |

stderr中的原始错误为IDAS `IDACalcIC`返回`IDA_LINESEARCH_FAIL`，位置`t=6236.429744 s`（本批次模型时间），并非实测时间；该点位于CV1完成之后的CC2内。原JSON只有随后合成的2/6 `NamedForwardEventError`，因为PyBaMM对非首步错误调用callback后返回部分解。该记录只能证明求解失败，不能归因为负浓度、库存破坏或某个机理参数。

响应入口随后修复了数值拒绝时丢失接受前缀指标/预测的问题；15项定向替身检查通过。检查中的无求解回放使用本次51条接受记录，覆盖未来逐圈容量51/400、未来RPT0/4、未来R0/102（全源轴0/136），RPT100容量锚点单列；M152预测为None/false，原失败状态和原summary保持。该回放不重跑DFN，也不产生posterior。

执行时批准配置在a5fe6a2保留；当前execution_approved=false和budget_consumed仅登记关闭，不是运行时源码漂移。后续诊断需独立约定和批准，不能使用剩余47次。缓存读入保留SciPy插值除法warning，求解日志保留Newton/linesearch与mxstep告警，不宣称无数值问题。
