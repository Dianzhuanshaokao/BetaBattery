# 40090：守恒孔隙率候选的M101接续

## 已核实结果

2026-10-30 13:34:17–13:48:26（Asia/Shanghai），CPUcompute/c9、4CPU，Slurm `COMPLETED / 0:0`。总耗时849秒、3396分配CPU秒；实际CPU/峰值内存未取得，当前日志不能把初始化/IO与纯DFN求解耗时分开。

从39945已接受的完整RPT100条件尾段末批19/结束boundary接续M101，只有一次状态映射与原初态库存检查。六个注册步骤CC1、CV1、CC2、CV2、discharge_CC、discharge_CV全部完成，六条分量容差映射一致，三条CV电流atol保持1e−12；0RPT重跑/0M102。material候选、公有IDAKLU36选项、原prior/OCP/参数/网格及Li/体积门保持。

| 文件 | 用途与保留 |
| --- | --- |
| [run_audit.json](run_audit.json) | 六步骤、状态SHA、数组与原接受检查的小型报告；纳入Git |
| [terminal_audit.json](terminal_audit.json) | Slurm最终状态、运行额度已用完、执行/关闭后规则SHA和资格；纳入Git |
| [source_manifest.json](source_manifest.json) / [execution_claim.json](execution_claim.json) | 原执行来源与批准快照；保留原字节，纳入Git |
| `summary.json`、`trajectories.npz`、`m101_state.pkl` | 原始科学产物与接受态；本地保留，不纳入Git |

整电芯Li残差−2.439159985101469e−13 mol，体积残差−1.780506268520392e−22 m³，均在原检查内。30个保存数值数组有限、6条步骤时间严格递增；最终状态核对仅读JSON/NPZ/文件字节SHA，未反序列化状态或追加模型求解。SciPy插值warning保留，瞬态触发输入未定位。

本次独立运行额度已用完，未用额度不可复用。M102–M200/RPT200须另批新的运行额度；现有代码不自动允许。源RPT100前缀未模拟，source_matched=false；不称144步实测重放、物理正确性或7D posterior完成。

生成器的README曾误写legacy39640来源，现改为实际39945并修正生成逻辑；manifest/summary的来源自始为39945，科学产物未改写。
