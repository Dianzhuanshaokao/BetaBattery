# 39681：完整条件RPT100后M101接续完成

2026-10-28（客户端日期）；执行版本`d84294b`，独立批准`call_536fac6285ae4ca6ab080eaac90e87a1`。CPUcompute/c10/4CPU/24h/no-requeue；COMPLETED/0:0，42秒，168分配核秒；实际CPU时间/RSS不可得。运行额度已用完，不复用余额。

## 本次验证

仅读取取SHA绑定的39640接受batch19原生状态、结束boundary/handoff和聚合20批/74步完成资格，0RPT重跑。消费门保留源batch19单批来源记录；M runner一次现有状态映射后通过初态库存对齐检查。M101六个命名事件CC1/CV1/CC2/CV2/discharge_CC/discharge_CV全部完成，6条分量容差检查通过。

- 三个CC步骤180=152+28，三个CV步骤181=152+29；5个jtot索引152:157使用1e−10，其他N−5项原坐标1e−12，CV current index180保持1e−12。
- 原public IDAKLU36选项/rtol1e−7、原式OCP/正极候选/V_Li账/prior/隐态/网格与接受检查保持。新权重可影响NLS/IC/LTE，不声称精度或数值路径等价。
- 物理状态与边界门通过。整电芯Li残差−6.492029136495603e−14 mol（原检查2e−9 mol），体积账残差−3.182721498581301e−13 m³（原检查1e−11 m³）。
- 30个导出数组有限，6条步骤时间严格递增；M101接受态由原作业内writer逐元素往返核验及有限状态cache，本轮只核对SHA，未额外反序列化或求解。
- 模型M101完整放电容量3.1514107746308535 Ah；该值是当前固定候选/显式隐态/名义协议下的描述性输出，不是实测参数真值或7D识别结果。

`39640条件RPT100 tail→已验证跨作业交接→M101`技术链已完成。本次M102尝试0且未获批准，不执行M102、不切换production、不训练posterior。source_matched=false、未模拟前缀和非144步来源重放限制继续保持，7D posterior未训练。

## 证据与保留

| 文件 | 用途 |
| --- | --- |
| [summary.json](summary.json) | M101六事件、逐步容差、原物理/边界与接续元数据 |
| [source_manifest.json](source_manifest.json) | 15源码、独立M批准、RPT聚合/原单批来源与solver recipe |
| [run_audit.json](run_audit.json) | 原检查残差、数据有限性、接受态SHA与范围核验 |
| [terminal_audit.json](terminal_audit.json) | 最终状态、运行额度已用完与原文件SHA |
| [execution_claim.json](execution_claim.json) | 作业声明 |

本机保留约8.85MB `m101_state.pkl`、trajectories.npz及Slurm日志，不入Git，不复制原始输入。stderr保留一条SciPy插值除法RuntimeWarning，原因未确定；有限输出不等于证明警告无害。

首个未来RPT200需M200完成态；从M101往后是M102–M200共99圈，再执行38批/144步RPT200。旧止于M199的运行额度与旧Casadi入口不自动扩展；新方法/代码和独立数值运行额度须另行确认。[阶段入口](../README.md)。
