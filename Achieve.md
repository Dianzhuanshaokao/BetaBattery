# 成果与验证

- Phase 3 冻结基线完成 12 个百圈区间。M1、M2 各 12/12，M3 与联合各 9/12。三个终点超差，独立 test 0/48。[CCCV 结果索引](results/CCCV/README.md)
- 闭环合入当前分支的提交为 `6faff9f`。可从 [区间 CLI](scripts/joule_mj1_cccv_interval.py) 载入 [冻结模型](model/README.md)，依次进行起点检查、7D-B 前推和终点评分。
- CCCV 源码位于 [src/cccv_simulation](src/cccv_simulation)，运行参数位于 [CCCV 配置](configs/joule_mj1_cccv_simulation.json)。MSCC 运行器和旧控制研究可从 `3c300b6` 恢复。迁移后 270 项定向检查通过，12 份冻结原生检查点均按新包名成功加载，重评仍为 9/12 联合达标。
- Wave 1 离线诊断已完成并经 `claude-opus-5-5` 跨家族盲审（`PASS_WITH_CAVEATS`，0 P0 / 0 P1，零新 Slurm 实算，`test` 0/48 封存、`val6` 零调参）：确认 7D-B 误差由 Stage-1 主导（dev 双 LOO 等芯 MAE 11.83 mAh）且协议切换/log10 轴两候选均恶化双 LOO（暂不开 Wave 2C）；复现评论 #10 全部 1C 基准并核实组 2 慢松弛尾段（`600–1798 s`）与边界回升 $J$ 控制 RPT 阶段后偏相关 `r=0.916–0.921`（注：信号量级 ~2.0–3.5 mV）；锁定 Wave 2A/2B 正交配对 `c29@RPT200` + `c14@RPT300`。[CCCV 结果索引](results/CCCV/README.md)
- Wave 2A 数值收敛 8 路 `CPUcompute` 实跑（`59631_[0-7]` + `59639`）已由 Lead A（`gpt-6.2-sol xhigh`）终审归档收口：`gate_passed=false`、`wave2b_triggered=false`（0/12）、`numerical_convergence_verified=false`（零重试；`feat/wave2a-convergence @ ec6a94b` 继续隔离未合入，`configs/` 零改动）。有效留档 B 档 4/4 RPT 复现（Li `≤9.69e-15 mol`）、Arm4 2/2 尾态精确往返（`exact_roundtrip=true`）及 Arm3 2/2 152→500 守恒重映射与单次 DAE 一致化（`alg_inf=9.427e-11` / `6.674e-12`）；B 档受驱动属性名 `engine.pending_handoff` 阻断未进老化，S 档 4/4 在统一 `atol=1e-14` 且关闭 `jtot` 分量容差下触发 `IDA_ERR_FAIL`，收敛性待新预算按 Lead A 处方复验。[CCCV 结果索引](results/CCCV/README.md)
