# 当前任务

在 `feat/cccv-engine` 推进 Issue #31 的 Stage A CCCV 闭环。一次运行先做到映射后起点容量误差 **<5 mAh**，再做到 100 圈容量**逐圈严格下降**，最后做到终点容量误差 **<5 mAh**。两端都以同芯同 RPT 的实测容量为参照。[验收定义](AGENTS.md#stage-a-cccv-闭环)

Phase 3 已用条件 11D 和 CCCV 7D-B 实跑 12 个区间。M1、M2 各通过 12 个，M3 和联合各通过 9 个。c29 的 M1 为 **−1.969 mAh，已通过**，四个百圈诊断锚点的 M3 均超差。[实跑证据](results/CCCV/README.md)

本分支已接入 Phase 3 的 M1 检查、CCCV 7D-B 与 M1–M3 联合评分。下一项聚焦冻结基线中三个 M3 超差区间，按现有误差分解确定下一轮开发方案。独立 test 继续封存，新增实算按已授权预算执行。[实现与模型位置](Achieve.md)
