# 40113：守恒孔隙率候选 M102–M200 → RPT200

## 已核实结果

2026-10-30 15:47:03–15:59:32（Asia/Shanghai），CPUcompute/c9、4CPU，Slurm **COMPLETED / 0:0**。总耗时749秒（12分29秒）、2996分配CPU秒；实际CPU和峰值内存未知，不能将总耗时视为纯DFN计算成本。

从40090接受的M101状态接续，M102–M200共99圈、594步全部接受；随后从原生M200状态完成两mode名义RPT200的38批、144步。738条分量容差映射和137条接受记录的原物理、边界、Li/体积门通过；0M201/训练。本次独立运行额度已用完，余量不可复用。

| 文件 | 用途与保留 |
| --- | --- |
| [run_audit.json](run_audit.json) | 逐记录事件/来源/原检查、137状态字节SHA和NPZ检查；纳入Git |
| [terminal_audit.json](terminal_audit.json) | Slurm最终状态、执行/关闭规则摘要、运行额度和资格；纳入Git |
| [source_manifest.json](source_manifest.json) / [execution_claim.json](execution_claim.json) | 原执行来源与批准快照；纳入Git，保留原字节 |
| [observation_comparison.json](observation_comparison.json) | 39945→40090→40113的显式三作业视图与容量/R描述性比较；纳入Git |
| `summary.json`、137个状态/轨迹及对应JSON | 原始科学产物与接受态，本地保留，不纳入Git |

最终状态检查仅读取JSON、NPZ和状态文件字节，没有反序列化pickle或追加模型/solver调用。137个状态的SHA/大小匹配；3690个数值数组有限，738条步骤时间严格递增。整电芯Li残差最大绝对值约4.55e−13 mol，外账体积残差最大绝对值约4.22e−22 m³，均在原检查内。

日志保留1条SciPy插值warning，无traceback；瞬态输入尚未定位。`total_lithium_lost_mol`在最终RPT批的序列化端点下降约3.74855e−4 mol，按有符号事实保留，不据此宣称不可逆LLI单调性或物理正确性。

material/正极候选、原prior/OCP/参数/网格、公有IDAKLU36选项和局部分量atol保持。RPT100未模拟前缀的全局资格仍在；RPT200自身144步名义计划已完成，但source_matched=false，不能称为实测波形重放、参数真值或7D posterior验收。M201及后续实际求解须新独立运行额度。

现有观测比较器在显式三作业JSON视图下覆盖100/400个逐圈容量、2/5个RPT容量与51/136个R点（含锚点）；未来覆盖100/1/34。M101–200容量残差范围−0.04992至−0.03398 Ah，RPT200容量残差约−0.001717 Ah。未模拟的17个RPT100 0.1C脉冲不填补，R仅作描述，不设likelihood。
