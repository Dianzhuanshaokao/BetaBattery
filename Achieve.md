# 成果与验证（Achieve.md）

## Stage A CCCV（Issue #31，已收尾）

- Wave 9 独立 test48 终验：44/44 可运行区间完成，M2 严格递减 4,400/4,400，守恒与反混并均 44/44；固定总数 48 下 M3 `<5 mAh` 为 34/48、`<10 mAh` 为 41/48，可运行区间 MAE 2.9898 mAh。T1（RPT200–400）与 T2（RPT100→200）使用不同的 11D/P1 起点与 7D-E 定义。4 条 `cell_74` 排除项保留在总数中。
- 定义与旧结果见 [AGENTS.md Stage A](AGENTS.md#stage-a-cccv-闭环) 和 [CCCV 结果索引](results/issue-index.md)。test48 已用完并封存，不能再用于新模型选择。默认 7D-C、11D 条件映射及 405 端点/324 区间总盘保留。

## Issue #33 数字孪生边界

- Track A 观测与状态接口：观测历史、信念状态、候选动作、状态转移上下文（`src/cccv_simulation/twin_observation.py`）。
- Track B 反事实分叉与多区间前推：原生 CCCV 引擎 200/200 圈完成，两次模拟 RPT 各 38 批、144 步；父状态隔离（`track_b_physical_smoke/summary.md`、`track_b_full_rollout/summary.md`）。
- Track C 动作条件化退化预测：170 个 RPT200–400 区间、57 芯外层五折按芯留出；Ridge+ExtraTrees 候选 MAE 在 K=0/20/50 为 7.78/4.80/3.69 mAh（`track_c_degradation/summary.md`）。
- Track D 早期寿命：retention 观测止于 500 圈，80% SOH 达标/右删失率 0.1C 定义 1/57、98.2%，1C 定义 7/57、87.7%；不足以监督 80% EOL RUL。
- 第二轮至第五轮：控制环境与多区间递推、真实观测绑定、RPT400/sham 对照、Dev51 边界签名等，详见 `results/issue-33-digital-twin/` 与 [CCCV 结果索引](results/issue-index.md)。关键结论：现有既定 25°C 等温 11D+7D 模型没有复现 H/D 差异，也没有经验证的 11D 精度修复。

## Issue #36 单核优化与多进程基准

- 新增 `src/cccv_simulation/step_runtime_cache.py`、`perf_profiler.py` 及 `scripts/joule_mj1_perf_*.py`；在 `ageing_forward.py`、`wetted_domain_forward.py`、`cccv_engine.py`、`rpt_protocol.py` 中强制启用运行时缓存，保持 PyBaMM 26.4.3 + CasADi + IDAKLU 方程、网格、容差、守恒检查不变。
- 单核：Step 1 基线（`62357`）构建+求解器设置占 93–94%；Step 2 消融（`62365`）单核热态单圈 5.304→1.977 s（2.68×），完整 RPT400 111.606→68.416 s（1.63×），数值差全部为 0。
- 多进程：Step 3（`62371`，c6 32 核）16/16 条开发轨迹完成，P=2/4/8/16 吞吐 243/469/887/1542 轨/小时（相对未优化单核 26.3×），与单进程结果位级一致。
- 报告：`results/issue-36-perf/`。限制：未改物理模型与积分器；边界保持 `release_ready=false`。

## Issue #37 / #38 / #39（进行中）

- #37 已关闭：双支路 P2D 小试未复现实测膝点，局部 LAM 异质性与固定接触电阻在测试条件下是弱负反馈；结论已发到 #37/#38 评论。
- #38 进行中：非等温/可逆容量机制；Wave 1B 四个作业 62545–62548 失败，A-6 探针和图表修复已合回 `feat/issue-38`（`31bc6b03`、`f230afc5`）；Track A/B 均未达到关闭条件。
- #39 进行中：非均质老化机制；三芯 clean 11D + prior 7D 轨迹 cycles 101–500 完成，未复现 late knee；正式 clean 7D 标定待审批。

## 工作流（已停用）

- V2.5 / V2.4.2 T3 工作流（`workflows/` 与 `~/.t3/workflows/`）已于 2026-12-16 停用并从仓库移除；代码保留在 git 历史（`git show 4ac76cd` 等）和备份 bundle 中。