# 39640：统一RPT100条件尾段完成

2026-10-28（客户端日期）；执行版本`d3b8b56`，独立授权`call_4f5419f7c6c64eb486b52a22fc58e8f7`。CPUcompute/c10/4CPU/24h/no-requeue；COMPLETED/0:0，175秒，700分配核秒。实际CPU时间与峰值RSS不可得；预算关闭，未用额度不可复用。

## 完成范围

从原登记11D posterior draw942、7D prior众数与显式迁移隐态/储液参数锚点执行20批/74步RPT100条件尾段，全部接受。没有读取旧运行检查点续跑、基线重跑、私有扩展或新训练。

- 74条逐步容差审计通过：71条180=152+28、3条CV181=152+29；CV电流index180保留原坐标1e−12，5个jtot index152:157为1e−10，其余N−5项原值不变。
- 原public IDAKLU36选项、rtol1e−7、原式OCP、正极候选、V_Li账、prior/网格/隐态与原物理门保持。N×ΔV/V实现只统一原收支浮点顺序；batch5完全取尽时volume/Li/EC余额均为精确零，没有裁剪。
- 20次物理/边界接受门通过。每批整电芯Li残差最大绝对值2.7228219678931964e−14 mol，原门2e−9 mol；体积账残差最大绝对值2.1718438334594965e−13 m³，原门1e−11 m³。
- 370个导出数组有限，74条局部步骤时间严格递增；20份接受态由原writer逐元素往返核验及有限物理状态cache，本轮只复核SHA，不额外反序列化或求解。

## 描述性模型输出

0.1C完整CC-CV容量3.18472955895662 Ah，其中CC3.1709684397663778、CV0.013761119190242255 Ah。0.5C模式17个脉冲电阻候选值为0.0274215–0.0298193 Ω，模型charge-normalized SOC响应44.35%–82.70%。0.1C脉冲前缀未模拟；这些电阻尚无已核实源取样时刻/对齐资格，`cross_source_dcir_likelihood_qualified=false`，不作为已冻结7D likelihood或参数正确性的证据。

`full_rpt_protocol_complete=true`只指注册的`conditioned_rpt100_tail`计划完成，**不是完整144步实测协议重放**。`conditioned_prefix_not_simulated=true`、`full_144_step_replay_complete=false`、`source_matched=false`保持。7D仍是固定众数候选，posterior未训练；无参数真值或模型适用性/verdict结论。

## 接续与证据

聚合provenance记录`rpt100_two_mode_protocol_complete`、20/74及`next_m_cycle=101`；最后batch19自身仍是单批provenance，不能把它单独升级为完整RPT。保存状态位于该批DFN结束、接受boundary remap之前。M101具备技术接续资格，但本预算`m_execution_authorized=false`、M尝试0，production solver不变。

| 文件 | 用途 |
| --- | --- |
| [run_audit.json](run_audit.json) | 20批/74步、实际布局、容量/R诊断、最终boundary与聚合/单批provenance |
| [source_manifest.json](source_manifest.json) | 配置/源码、原solver与分量容差来源 |
| [terminal_audit.json](terminal_audit.json) | 终态、授权、原始summary SHA、预算关闭 |
| [execution_claim.json](execution_claim.json) | 作业声明 |

本机保留约1.82MB原始summary.json、约183.7MB的20份接受态及trajectories.npz，不入Git、不复制源数组。stderr保留一条SciPy插值除法RuntimeWarning，原因未确认；有限输出不等于证明该警告无害。

下一步跨作业消费须同时核验完整tail资格、20批/74条审计及最后state/boundary/source身份；当前通用批次loader只识别技术单批。M方法/代码与独立数值预算另行确认。[阶段入口](../README.md)。
