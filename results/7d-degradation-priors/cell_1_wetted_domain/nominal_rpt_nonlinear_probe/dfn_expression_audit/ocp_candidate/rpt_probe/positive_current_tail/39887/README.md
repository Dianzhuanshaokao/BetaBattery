# 39887：同锚点孔隙率初态库存静态对照

COMPLETED / 0:0；CPUcompute/c10、4 CPU、4秒（16分配CPU秒），独立作业额度已关闭，不复用余量。执行提交`2ff7df8`；批准`call_d59c3aedb35f41ae8692c0443d177c59`。

沿用原RPT100 draw942、7D众数、机理/储液参数和网格。1次标准DFN参数键检查＋2次wetted工厂（原式/候选各1），1次公共IDAKLU主对象构造（含root对象但未调用），两套参数处理/离散化及初始库存评价。显式dead-Li初态接线保留。

原式与候选的六池固体Li、液相Li及总孔体积逐项相同。二者液相Li为0.0049945680000000004 mol、总可达孔体积为4.1621307606714355e−6 m³；相对原边界的差分别为+8.673617379884035e−19 mol和−9.239328564242732e−12 m³，在原2e−9 mol/1e−11 m³两门内，未修改锚点或边界来消除差值。

本报告只核验该参数锚点的上述库存/总孔体积，不证明局部孔隙率、代数一致初态、物理正确性或旧演化态兼容。0代数/IC求解、积分、旧接受态/pickle读取、编译和训练；不输出续接态，不允许继续RPT/M或production切换。完整RPT200及7D posterior仍未完成。

| 文件 | 用途 |
| --- | --- |
| [initial_state_audit.json](initial_state_audit.json) | 两模型库存、原边界差及描述性两门 |
| [summary.json](summary.json) | 实际构造/静态评价计数、进度、输入与solver来源 |
| [source_manifest.json](source_manifest.json) | 15份源码、7输入SHA及批准来源 |
| [execution_claim.json](execution_claim.json) | 单次消费身份 |
| [terminal_audit.json](terminal_audit.json) | Slurm最终状态、执行Git blob/SHA核验及限制 |

stdout包含8个构造/评价进度事件，stderr为空。sacct没有可信实际CPU/RSS，16秒仅表示分配CPU时间。保留报告和本机日志，不创建或删除状态数组；任何后续求解须独立作业额度。
