# 成果与验证

- Phase 3 冻结基线完成 12 个百圈区间。M1、M2 各 12/12，M3 与联合各 9/12。三个终点超差，独立 test 0/48。[CCCV 结果索引](results/CCCV/README.md)
- 闭环合入当前分支的提交为 `6faff9f`。可从 [区间 CLI](scripts/joule_mj1_cccv_interval.py) 载入 [冻结模型](model/README.md)，依次进行起点检查、7D-B 前推和终点评分。
- CCCV 源码位于 [src/cccv_simulation](src/cccv_simulation)，运行参数位于 [CCCV 配置](configs/joule_mj1_cccv_simulation.json)。MSCC 运行器和旧控制研究可从 `3c300b6` 恢复。迁移后 270 项定向检查通过，12 份冻结原生检查点均按新包名成功加载，重评仍为 9/12 联合达标。
