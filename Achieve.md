# 成果与验证

## Stage A CCCV（Issue #31，成果冻结保留）

- **Wave 9 一次性独立 test48 终验**：44/44 可运行区间完成，M2 严格递减 4,400/4,400，守恒与反混并均 44/44；固定分母 48 下 M3 `<5 mAh` 为 34/48、`<10 mAh` 为 41/48，可运行区间 MAE 2.9898 mAh。T1（RPT200–400）与 T2（RPT100→200）使用不同的 11D/P1 起点与 7D-E 口径，不能合并解释为统一的百圈开环性能；4 条 `cell_74` 排除项保留在分母。
- Stage A 的 M1/M2/M3 定义与旧运行结果见[项目合同](AGENTS.md#stage-a-cccv-闭环)和[CCCV 结果索引](results/CCCV/README.md)。Wave 9 test48 已消耗并冻结，不能再用于新模型选择。默认 7D-C、11D 条件映射及 405 端点/324 区间总账保留；`release_ready=false, parameter_truth_available=false, verdict_emitted=false, exact_waveform_match=false`。

## Issue #33 数字孪生阶段证据

| Track | 已交付证据 | 验收状态与限制 |
| --- | --- | --- |
| A — 观测与状态 API | [观测/状态合同](src/cccv_simulation/twin_observation.py)，分离观测历史、信念状态、候选动作与状态转移上下文；保留旧读取适配器。 | 接口与因果切片已交付。真实同化拒绝模拟 Q–V/retention，状态上下文按观测时点截断。 |
| B — 反事实分叉与多区间前推 | [原生 CCCV 引擎](src/cccv_simulation/cccv_engine.py)、[最小真实 DFN 冒烟报告](results/CCCV/issue33_digital_twin/track_b_physical_smoke/summary.md)。 | 最小分叉验证了父状态隔离、可复现性、守恒及 H/D/M 充电时长排序。完整 M→H 两个百圈、模拟 RPT200/300 与重载续接运行 `60377` 已提交一次；现存运行报告仍为 `running`、无区间结果，故整条链待核验。 |
| C — 动作条件化退化预测 | [纯 dev57 审计](results/CCCV/issue33_digital_twin/offline_audit/summary.md)、[Track C 报告与复算器](results/CCCV/issue33_digital_twin/track_c_degradation/summary.md)。 | 170 个 RPT200–400 区间、57 芯外层五折按芯留出，内层训练/校准芯组互斥。Ridge+ExtraTrees 候选 MAE：K=0/20/50 为 7.78/4.80/3.69 mAh。1C 轨迹指标与既有审计精确复算一致，只验证指标实现；候选预测评分是 dev57 内端到端按芯交叉验证，不是独立外部验证。历史 B4 K=50 的 90.6% 名义 90% 覆盖因跨折校准复用仅作探索性诊断。 |
| D — 早期寿命与控制衔接 | [Track D 报告](results/CCCV/issue33_digital_twin/track_d_early_rul/summary.md)，含多区间传播和 M/D/H 模拟排序。 | Retention 观测止于 500 圈；80% SOH 达标/右删失率在 0.1C 名义容量口径为 1/57、98.2%，在 1C 名义口径为 7/57、87.7%，不足以监督 80% EOL RUL。RPT200→500 的同化前评分、策略奖励排序都只是 dev 模型结果；无实芯寿命收益或热安全结论。 |
| E — 工程一致性 | [Issue #33 阶段验收索引](results/CCCV/README.md#issue-33-数字孪生阶段证据)、[模型与归档入口](model/README.md)。 | 默认仍为 7D-C；7D-E v7 的 RPT100 K=0 与冻结 v6 等价性及评分/数据访问边界保留。`b0/e0` 偏移已记录，公式未改，最终复核仍为 pending。 |

八组集成回归记录为 **291 passed in 28.64 s**，`compileall` 与 `git diff --check` 通过。阶段结果及限制集中见[Issue #33 证据索引](results/CCCV/README.md#issue-33-数字孪生阶段证据)；完整运行产物位于本机忽略目录 `results/CCCV/issue33_digital_twin/`。

## 尚未满足的阶段条件

- Track B 的 `60377` 完整多区间物理运行尚无终态报告；不将提交或启动记录计为运行验收。
- Track C/D 仅为开发集交叉验证、重算和模型反事实结果。Track C 不释放第二个物理自由度；Track D 不把 500 圈外推当作 EOL 实测标签，也不声称真实策略寿命收益。
- Issue #33 新终审仍为 **pending**；`parameter_truth_available=false`、`verdict_emitted=false`、`release_ready=false`、`exact_waveform_match=false` 继续保持。Stage A 合同与 Wave 9 冻结结果不因 Issue #33 改动。
