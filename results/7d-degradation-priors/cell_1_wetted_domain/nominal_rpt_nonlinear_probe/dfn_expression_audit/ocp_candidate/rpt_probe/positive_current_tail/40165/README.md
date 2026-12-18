# 40165：固定候选的 M201–M500 与 RPT300–500

## 已核实结果

2026-11-01 13:20:31–14:05:09（Asia/Shanghai），CPUcompute/c9、4CPU，Slurm **COMPLETED / 0:0**。耗时2678秒（44分38秒）、10712分配CPU秒（约2.98分配核小时）；实际CPU和峰值RSS未知。总时长含初始化、模型与I/O，不当作纯DFN成本或新候选时长保证。

从40113接受的完整RPT200末态进入，M201–M500共300圈/1800步骤全部接受；RPT300、400、500各完成38批/144步骤，合计114批/432步骤全部接受；0M501/训练/私有激活/原生编译。432个RPT步骤包括126个事件终止步骤、204个定时静置和102个10秒2C脉冲，不把合法协议定时结束误判成求解时限终止。本次独立作业额度已关闭，不复用余量。

414份接受态字节SHA/大小和记录中的往返检查匹配；414份NPZ中11,160个数值数组有限，2232条步骤时间严格递增；2232条分量容差映射和所有原接受/初态库存/边界/外账门通过。整电芯Li残差最大绝对值约8.24e−13 mol，原Li门2e−9 mol；孔体积候选残差最大绝对值约2.43e−21 m³，原门1e−11 m³。最低局部镀锂浓度约−1.45e−14 mol/m³，在既定1e−12非负容许量内，未裁剪。最终状态检查未反序列化pickle或追加DFN/solver/方程评价。

## 全窗口证据与观测

39945条件RPT100尾段→40090 M101→40113 M102–200/RPT200→40165后段构成四作业条件证据链。现有builder接受405条有序记录（400M＋5RPT）；这是明确的多作业序列化证据组合，不改各作业原始scope，也不拼成实测时间。本作业的`full_cell_1_trajectory_complete=false`保持原值，因为它只覆盖RPT200之后；四作业组合另行核验100–500条件窗口。

比较覆盖400/400逐圈容量、5/5 RPT容量及119/136源R点；严格未来覆盖400个M容量、4个RPT容量、102个R点，共506点。RPT100的0.1C脉冲前缀17点未模拟，保持不可用；RPT500额外34个模型R点从源比较轴排除。LLI/LAM缺测不填补。逐圈容量模型−源残差均值−0.05428 Ah、范围约−0.07637至−0.03398 Ah。R与实际SOC响应分组摘要见比较报告，仍非已核实10秒末端同一计算方式下的 R。

| RPT | 源容量 / Ah | 模型容量 / Ah | 模型−源 / Ah |
| --- | ---: | ---: | ---: |
| 100 | 3.194710 | 3.184730 | -0.009980 |
| 200 | 3.138818 | 3.137101 | -0.001717 |
| 300 | 3.098091 | 3.092551 | -0.005540 |
| 400 | 3.062061 | 3.055646 | -0.006415 |
| 500 | 3.028213 | 3.023036 | -0.005177 |

## 文件与资格

| 文件 | 用途与保留 |
| --- | --- |
| [run_audit.json](run_audit.json) | 原接受门、414状态/NPZ、事件与定时步骤、源码和来源检查；纳入Git |
| [terminal_audit.json](terminal_audit.json) | Slurm最终状态、执行/闭合摘要、作业额度及资格；纳入Git |
| [observation_comparison.json](observation_comparison.json) | 四作业405条证据视图、覆盖、容量/R残差及SOC响应；纳入Git |
| [source_manifest.json](source_manifest.json) / [execution_claim.json](execution_claim.json) | 原执行来源/批准字节；纳入Git，字段缺项保持原样 |
| `summary.json`、414份状态/轨迹及逐记录JSON | 原科学产物，本地约4GB保留；不纳入Git、不删除或复制数组 |

执行提交`a292f7f`，23份登记运行源码与Git快照匹配，配置SHA为`6ad97aa7…`。提交日志曾误用ASCII转义形式计算含中文的方法摘要，已更正为项目UTF-8 canonical并保留原登记值；运行配置/产物不变。旧39945/40090及本作业的部分material/git_head字段缺项在比较报告逐项登记，使用已存在的前向检查、参数bundle和提交/Git源码链核验，不伪造原字段。

日志有1条SciPy插值warning，触发点未定位；最终RPT500末批模型`total_lithium_lost`端点有符号下降约3.659e−4 mol，原样保留，不解释成不可逆LLI真值。未模拟的RPT100前缀、source_matched=false、非144步实测波形重放、无参数真值/verdict等限制保持。500圈是数据端点，不是EOL；这是固定prior-mode候选的前向技术证据，**不是7D posterior完成或物理适用性验收**。

## Deterministic difference observation postprocessing

After separate method approval `call_95042a95896b42c495e53f59586f903a`, [difference_observation_audit.json](difference_observation_audit.json) verifies the composed39945→40090→40113→40165 serialized view through the independent488D operator. Raw506 and difference488 paired values are all available and finite, with Ah/ohm units and distinct references. This adds only deterministic array postprocessing: zero model construction, IC, integration or training; original run flags, states and earlier reports are unchanged. Neither representation defines a likelihood or fixes source pulse/SOC mismatch.
