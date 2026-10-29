# 39872：RPT200同批体积分解诊断

执行提交`9a8b63b`；CPUcompute/c10/4CPU/24h/no-requeue单次预算。终态FAILED/1:0，耗时10秒、40分配CPU秒；实际CPU时间/峰值RSS未由sacct有效提供。预算关闭，余量不可复用。

## 实际结果

从39864的batch17接受态只运行batch18一次，两步CC至2.5V、CV至0.05C均到命名事件。原体积门仍拒绝：`solid_displacement_does_not_match_pore_volume_change`，残差−1.7543464261663085e−11 m³，门1e−11 m³。两步标量记录与39864原失败批逐项相同；仅此比较，不宣称全域数值等价。

新增32字段、64起止标量全部有限，实际CC180/152/28及CV181/152/29布局已记录；公开IDAKLU36/原容差保持。NPZ中10数组有限、两条时间严格递增。没有发布接受态、下一M资格或完整RPT200；0M/整场RPT/私有激活/原生编译/训练，无额外求解或事后unpickle。

## 同点差异分解

符号统一为“外部库存体积增量−原生孔隙固体位移增量”，单位m³。

| 分项 | 外部−原生 | 来源 |
| --- | ---: | --- |
| 金属锂（plated+dead） | −1.7494020985394857e−11 | 库存体积V_Li Δn与原生a_k/a_typ加权膜体积不同，解释残差约99.72% |
| 平面SEI | −4.944327659918419e−14 | 动态a_k乘初始层L0的参考项变化 |
| 裂纹SEI | −4.122978365693997e−24 | 数值上接近零 |

原生三项之和与`pore_before−pore_after`相差3.35e−22 m³；三项口径差重建原拒绝残差的误差同为约3.35e−22 m³。负极平均a_k/a_typ从0.9960907858857331变为0.9960846561509472。独立只读算术复核得到相同结果。

这定位了**本批模型/外部账的计量不一致来源**，没有判定哪一物理口径正确，也没有验证修正模型。机械LAM对应可达活性物质变化，不能仅凭本数据把它解释为电极物质溶解；相关原始模型说明见[O’Kane等§3.4](https://arxiv.org/html/2112.02037)。该文献不是本MJ1迁移修正的验证证据。

## 下一科学选择（未批准）

建议保留独立物质体积账与原门，先开发隔离的守恒孔隙率候选，核验膜/金属库存对应关系、初始层基准和旧态交接差异；这会改模型本构与反馈，不能假定旧接受态兼容。按报告展示的候选式作纯端点代数预测，同一旧起点的孔隙体积会偏移约+1.35205e−11 m³，已高于原体积门；这不是实际候选图评价或获准的状态转换，因此交接/重新起算范围必须先审计。另一条路线是保留原ReactionDriven模型并改变外部几何映射账，但会改变原物质体积门的含义。两者均须科学选择确认，不能靠放宽门、加残差偏置或继续枚举solver常数代替。

当前只有已完成的只读观察方法获批，没有任何修正模型、默认切换或新计算预算。

## 证据与保留

| 文件 | 用途 | 保留 |
| --- | --- | --- |
| [volume_mapping_audit.json](volume_mapping_audit.json) | 同点分解、公式、独立复核与候选差异 | 小型报告，Git |
| [run_audit.json](run_audit.json) | 实际范围、事件、布局、数组与来源核验 | 小型报告，Git |
| [terminal_audit.json](terminal_audit.json) | Slurm终态、预算关闭和文件SHA | 小型报告，Git |
| [summary.json](summary.json)、[rpt200_batch_18.json](rpt200_batch_18.json) | 原始诊断标量与拒绝记录 | 小型原始JSON，Git |
| [source_manifest.json](source_manifest.json)、[execution_claim.json](execution_claim.json) | 原来源与授权身份 | 原始小型JSON，Git |
| rpt200_batch_18_trajectory.npz、Slurm日志 | 数值轨迹/警告 | 本机保留，不入Git；未删除 |

stderr仅有SciPy interpolation divide RuntimeWarning，无异常traceback，其影响未确定。历史39864判定及所有已关闭预算保持不变。
