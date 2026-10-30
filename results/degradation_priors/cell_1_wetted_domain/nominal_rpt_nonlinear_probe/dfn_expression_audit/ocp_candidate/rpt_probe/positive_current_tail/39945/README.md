# 39945：守恒孔隙率 RPT100 条件尾段

## 已核实结果

- 2026-10-30 05:23:25–05:26:06（Asia/Shanghai），CPUcompute/c9，4 CPU，Slurm `COMPLETED / 0:0`；161 秒、644 分配 CPU 秒。实际 CPU 用量和峰值内存未从记账取得。
- 原 draw942、7D 众数及机理/储液参数锚点；20 批/74 步全部接受，74 条分量容差映射匹配，0M。仅本次预算关闭，未用额度不可复用。
- 各批使用守恒孔隙率、正极局部消元、公有 IDAKLU 原 36 选项/0.33、原 OCP/rtol/网格；五项负极 jtot atol=1e−10，其余原坐标 1e−12，原 Li/体积门保持。

## 审计与产物

| 文件 | 用途与保留方式 |
| --- | --- |
| [run_audit.json](run_audit.json) | 逐批接受、残差、数组与来源核验；小型报告纳入 Git |
| [terminal_audit.json](terminal_audit.json) | Slurm 原始终态、预算关闭、SHA、验证范围和限制；纳入 Git |
| [source_manifest.json](source_manifest.json) / [execution_claim.json](execution_claim.json) | 执行前来源及授权快照；保留原字节，纳入 Git |
| `summary.json` / `trajectories.npz` / 20 个 `*_state.pkl` | 完整科学产物、轨迹和接受态；本地保留，不纳入 Git |

stderr 有一条 SciPy 插值 RuntimeWarning；保存 JSON 和 370 个轨迹数组未见 NaN/Inf，74 条步骤时间严格递增。警告触发输入未定位；不追称警告已修复，也未为定位追加求解。复核仅读 JSON/数值 NPZ/文件字节 SHA，未反序列化状态或重建 DFN。

## 适用边界与下一门

这是从 RPT100 有效放电起点开始的条件尾段，前缀未模拟，`source_matched=false`；不是完整 144 步实测协议重放，也不是物理正确性、参数真值、可辨识性或 7D posterior 验收。17 个候选电阻为描述性模型诊断，来源样点事件/时刻未验证，不具备跨来源 likelihood 资格。

仅登记 M101 技术资格，尚未执行候选 M。旧 M101 loader 绑定39640、runner 默认不启用 material；旧 to-RPT200 同样缺接线。聚合 provenance/manifest 标识 material=true，74 步模型审计一致，但单批 continuation provenance 未保存该字段。下一阶段须在显式来源消费门保留此历史事实并贯穿同模型，不改写旧记录或直接套用旧 M 入口/预算。方法与新数值预算依根 AGENTS.md §7 分别确认。
