# 正极候选单批39392：四步积分完成，边界体积账拒绝

39392在c10/4CPU运行5秒后`FAILED/1:0`，本次运行额度已用完。1次候选batch1、4步均完成命名终止：充电至代理电压、REST1 1800s、2C放电10s、REST2 1200s。REST1本次积分完成；随后`cycle_boundary_rejected`，未保存接受的原生续接状态，0整场RPT/M/重试/训练/原生编译。

失败原因是`solid_displacement_does_not_match_pore_volume_change`：固体位移与孔隙体积变化残差−8.310837264373791e−10 m³，原检查1e−11 m³。锂库存对总损失残差4.3368e−18 mol、对侧反应+LAM残差2.9501e−17 mol；这些结果不覆盖体积拒绝。初态六个固相Li对齐残差均0，液相−8.67e−19 mol，孔隙0；完整185→180数组映射未另行保存或验收。

[保存标量与源码检查](boundary_volume_audit.json)发现当前DFN孔隙计入镀锂与死锂，外部bridge沿用源迁移假设把该固体体积项设为0。以已登记金属锂偏摩尔体积和本次净plated+dead增量计算，缺项8.310888639928147e−10 m³；加回该项的纯算术残差为5.137555435663426e−15 m³。这里只定位计量定义差异，不改写本次拒绝、不宣称修复或恢复可续接状态；该计量方法变更仍须批准。

[summary](summary.json)、[manifest](source_manifest.json)、[最终状态记账](terminal_audit.json)与本机`trajectories.npz`保留。4步20个时间/电压/电流/容量数组全部有限；stderr记录SciPy插值RuntimeWarning，其触发点未额外观测。没有SolverError/native失败快照或异常traceback；实际CPU/RSS未知，分配CPU时间20秒。

只选择小型报告/索引入Git，保留本机曲线和Slurm日志；不覆盖或删除历史39390/39391。原模型/solver默认路径未切换，source_matched=false、verdict_emitted=false，完整7D闭环未验收。
