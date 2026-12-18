# 39885：守恒孔隙率候选符号图检查

COMPLETED / 0:0；CPUcompute/c10、4 CPU、4秒（16分配CPU秒），独立作业额度已关闭，不复用余量。执行提交`74c406d`，用户批准`call_5529813d57964af98c311785eb9749d9`。

原式和候选的wetted DFN工厂各调用一次，共2次。两图均有14个RHS键、4个代数键及18个IC键；这是未离散符号键数，不是标量状态维数。符号状态坐标、82个类型/名称参数键、其他41个子模型类匹配，porosity类与表达式改变；全图扫描节点数1143→1152。原图与候选均使用既有正极辅助电流消元设置。

0参数处理、离散化、方程评价、真实状态/pickle读取、solver构造、IC、积分、编译或训练。未证明数值精度、离散180/181布局、旧接受态兼容或物理正确性，不允许继续RPT/M或production切换。完整RPT200和7D posterior仍未完成。

| 文件 | 用途 |
| --- | --- |
| [graph_audit.json](graph_audit.json) | 两图符号坐标、参数键、子模型类及表达式摘要 |
| [summary.json](summary.json) | 工厂进度和零数值操作范围 |
| [source_manifest.json](source_manifest.json) | 执行配置、7份源码SHA与批准 |
| [execution_claim.json](execution_claim.json) | 单次消费身份 |
| [terminal_audit.json](terminal_audit.json) | Slurm最终状态、Git blob/SHA核验、边界与保留清单 |

stdout/stderr均为空。sacct未提供可信实际CPU用量/RSS，16秒是分配CPU时间，不作实际计算利用率。全部文件保留用于复现，不新增状态数组；新实际模型评价或求解须独立作业额度。
