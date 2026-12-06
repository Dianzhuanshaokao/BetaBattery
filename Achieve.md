# 成果与验证

- Phase 3 冻结基线完成 12 个百圈区间。M1、M2 各 12/12，M3 与联合各 9/12。三个终点超差，独立 test 0/48。[CCCV 结果索引](results/CCCV/README.md)
- 闭环合入当前分支的提交为 `6faff9f`。可从 [区间 CLI](scripts/joule_mj1_cccv_interval.py) 载入 [冻结模型](model/README.md)，依次进行起点检查、7D-B 前推和终点评分。
- CCCV 源码位于 [src/cccv_simulation](src/cccv_simulation)，运行参数位于 [CCCV 配置](configs/joule_mj1_cccv_simulation.json)。MSCC 运行器和旧控制研究可从 `3c300b6` 恢复。迁移后 270 项定向检查通过，12 份冻结原生检查点均按新包名成功加载，重评仍为 9/12 联合达标。
- Wave 1 离线诊断已完成并经 `claude-opus-5-5` 跨家族盲审（`PASS_WITH_CAVEATS`，0 P0 / 0 P1，零新 Slurm 实算，`test` 0/48 封存、`val6` 零调参）：确认 7D-B 误差由 Stage-1 主导（dev 双 LOO 等芯 MAE 11.83 mAh）且协议切换/log10 轴两候选均恶化双 LOO（暂不开 Wave 2C）；复现评论 #10 全部 1C 基准并核实组 2 慢松弛尾段（`600–1798 s`）与边界回升 $J$ 控制 RPT 阶段后偏相关 `r=0.916–0.921`（注：信号量级 ~2.0–3.5 mV）；锁定 Wave 2A/2B 正交配对 `c29@RPT200` + `c14@RPT300`。[CCCV 结果索引](results/CCCV/README.md)
