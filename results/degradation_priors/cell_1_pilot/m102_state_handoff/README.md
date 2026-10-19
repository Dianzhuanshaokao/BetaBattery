# M102 跨进程状态交接诊断

本目录沿用`solver_precision/`的M101保存状态和`m102_projection/`登记的局部近零投影界限；原文件不变。读取后从已保存的离散状态向量、切片、scale和reference恢复有名物理初值，供新PyBaMM步骤模型交接。诊断结果记录于`summary.json`，提交源码哈希记录于`source_manifest.json`。

这是对38621裂纹长度变量映射失败的技术修复，不改变7D prior、11D抽样或solver容差；即使M102完成，也仍需检查其全周期局部状态非负性。外部干涸反馈、101–500圈以及7D posterior仍未实现。

作业38622在CPUcompute/c9完成有名状态交接（24个状态变量）及M102全部6个事件，保存轨迹与状态并登记SHA。全时空局部镀锂浓度最小值为`−9.78e−11 mol/m³`，超过`−1e−12 mol/m³`非负门；因此`summary.json`为`physical_state_rejected`，M102状态不能作为物理合格的下一圈起点。M102模拟放电容量3.157832Ah，实测3.18375Ah，差`−25.92mAh`，仅为描述性比较。

本目录的`projected_m101_state.pkl`与上一次失败诊断中的同名文件SHA完全相同，因此改为指向`../m102_projection/projected_m101_state.pkl`的相对链接以避免重复存储；读取链接后的SHA仍与本次summary一致。M102自身状态文件和轨迹仍独立保留。
