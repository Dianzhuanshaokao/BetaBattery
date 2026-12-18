# 镀锂状态数值尺度诊断

本目录只把`solver_precision/`候选的PyBaMM镀锂状态scale由`0.1`改为`0.001 mol/m³`，保留同一cell 1／RPT100联合11D draw、7D prior众数、100圈机理初态、Casadi safe容差、网格和RPT100→M101协议。结果须检查所有命名事件及全时空局部镀锂/死锂非负门；越零变化只说明数值尺度敏感性，不能自动认定机理或7D后验正确。

作业38623完成RPT100 2/2、M101 6/6事件，但M101局部镀锂最小`−1.11854e−11 mol/m³`，按`−1e−12`门标为`physical_state_rejected`；容量与`solver_precision/`差仅纳安时量级。详情见`summary.json`、`source_manifest.json`。
