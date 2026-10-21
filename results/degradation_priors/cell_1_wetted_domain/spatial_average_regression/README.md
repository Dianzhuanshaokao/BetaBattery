# 空间平均修复的双候选回归

用户已明确批准：仅base与negative_lam_rate，最多2次RPT100放电＋4次M101/M102，CPUcompute、4 CPU、24小时，失败不补抽，不复用38703。显式启用项目内PyBaMM26.4.3辅助域/变量分母平均修复；原prior、11D draw及隐状态、solver、2e−9 mol/1e−11 m³门保持不变。

合同：`configs/joule_mj1_7d_spatial_average_regression.json`。入口：`scripts/joule_mj1_7d_response.py`及既有Slurm脚本。修复作用域覆盖本进程符号构建/参数处理/离散化，退出恢复，不编辑安装环境。原38703结果与拒绝保持原状，当前只验证修复后的库存/两圈行为，不训练posterior。

已提交作业38704，实际状态与终态待核验；小型索引/审计/来源清单保留，原始summary/轨迹按体量留本机复现。
