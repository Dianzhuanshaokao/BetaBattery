# cell 1 名义RPT模型脉冲探针

从已保存的RPT100模型放电末态出发，分别以0.1C/0.5C充入“模型RPT容量×源首个实际SOC标签”的容量，再执行对应静置–2C/10s–静置步骤。两模式各一次独立尝试，失败不补抽；预充电与脉冲保存点均须通过局部状态门。该SOC与准备历史是容量定义的模型假设，不能冒充源电芯的准备状态；模型时间来自求解，不是实测时间。

使用RPT100已接受账的固定润湿比例和面积反馈，预充电/脉冲期间不更新外部Li/EC账；本探针核验数值接口及模型首样点/10秒末端压差的区别，不定义同口径电阻似然。入口`scripts/joule_mj1_7d_pulse_probe.py`及`slurm/joule_mj1_7d_pulse_probe.sbatch`。

38690在CPUcompute/c4终态FAILED，2分22秒、退出码1。两个模式均在预充电结果与序列化历史拼接时触发`Negative particle crack length`离散键失配，未生成脉冲诊断；完整traceback和来源SHA保存在`summary.json`/`source_manifest.json`。原状态向量数值scale较小，PyBaMM在拼接历史后的大数值状态检查会遍历旧模型，暴露了仅在Solution实例层建立缓存的不足。后续修复从每个历史模型自己的切片及scale/reference重建物理状态表达式，不更改状态向量；组件测试先复现同一失败位置，再验证拼接与状态保持。

本失败不删除、不替换为成功记录；相同候选的修复回归另见[状态交接回归](../cell_1_pulse_state_handoff/README.md)。小型summary/manifest保留，日志在本机复现，未生成轨迹数组。
