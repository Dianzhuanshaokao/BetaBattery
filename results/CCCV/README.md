# CCCV 专题结果索引

2026-12-17 清理：阶段 A 的旧 wave（stage_a_wave3/4/5/7、stage_a_7dc_closed_loop）和更早的 wave 已删除，历史数值保留在 git 历史与 `pre-governance-20261216` 标签中；当前源码默认模型为 `model/7D/joule_mj1_cccv_interval_model.json`（7D-C）与 `model/11D/joule_mj1_stage_a_m1_conditional_11d_r1r2/`（条件 11D）。CCCV 引擎与 M1/M2/M3 门槛的定义见 [AGENTS.md Stage A 一节](../../AGENTS.md#stage-a-cccv-闭环)。

## 目录

| 目录 | 作用 | Issue | 入口 |
| --- | --- | --- | --- |
| `issue33_digital_twin/` | 数字孪生：反事实分叉、动作条件化退化预测、早期寿命、第 2–5 轮实测精度 | #33 | [第二轮](issue33_digital_twin/round2/summary.md)、[第三轮](issue33_digital_twin/round3/summary.md)、[第四轮](issue33_digital_twin/round4/summary.md)、[第五轮](issue33_digital_twin/round5/round5_round2_controls_report.md)、[Track B](issue33_digital_twin/track_b_full_rollout/summary.md)、[Track C](issue33_digital_twin/track_c_degradation/summary.md)、[Track D](issue33_digital_twin/track_d_early_rul/summary.md)、[离线审计](issue33_digital_twin/offline_audit/summary.md) |
| `issue36_perf/` | 加速仿真基准：单核 2.68×、完整 RPT400 1.63×、16 核 26.3×，结果位级一致 | #36 | [基线](issue36_perf/round1_baseline/baseline_report.md)、[消融](issue36_perf/round2_ablation/ablation_report.md)、[扩展](issue36_perf/round3_scaling/scaling_report.md) |
| `issue37_nonlinear_degradation/` | 非线性衰减双支路小试（已关闭，作为 #39 历史证据） | #37 | [README](issue37_nonlinear_degradation/README.md) |
| `issue39_heterogeneity/`、`issue39_first_round/`、`issue39_development/` | 非均质老化机制的机制轨迹、配对分析、首轮筛查与开发记录 | #39 | [机制报告](issue39_heterogeneity/clean7d_early_conditioning_report.md)、[首轮报告](issue39_first_round/issue39_first_round_report.md) |

## 结论摘要

- **#31 Stage A（已冻结）**：一次性预登记 test48 终验 44/44 可运行完成，M3 `<5 mAh` 固定分母 34/48、`<10 mAh` 41/48，可运行 MAE 2.9898 mAh；test48 已消耗，不再用于选模。
- **#33 数字孪生（Path 1 边界）**：现有冻结 25°C 等温 11D+7D 模型没有复现 H/D 差异；`test48` 与预登记六芯本阶段零新增读取。
- **#36 加速仿真**：运行时缓存 `StepRuntimeCache` 已强制启用，单核与多核基准见上表。
- **#37 / #39**：#37 双支路小试未复现膝点；#39 三芯 clean 11D + prior 7D 轨迹未复现 late knee，正式 clean 7D 标定尚未执行（进行中）。
- **#38**：非等温/可逆容量机制，本机结果未合入主树（见 issue 与独立工作树）。

## 运行约定

- 新结果写入本目录对应 issue 子目录，不再新建 wave/stage 顶层目录。
- 旧 wave 运行脚本已随结果删除；可用 `git show pre-governance-20261216:<路径>` 查看。
