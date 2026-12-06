# Stage A CCCV 结果索引

同芯相邻 RPT 的同一次运行按[项目合同](../../AGENTS.md#stage-a-cccv-闭环)评分。M1 比较 11D 映射后模拟起点与实测起点，M2 检查百圈容量严格递减，M3 比较模拟终点与实测终点。M1、M3 的绝对误差均须小于 5 mAh。

## 已有证据

| 运行 | M1 | M2 | M3 | 证据范围 |
| --- | ---: | ---: | ---: | --- |
| [P1 六芯留一](../MSCC/joule_mj1_cccv_stage_a_uniform_native/p1_02_stage2/summary/stage2_summary.json) | 6/6 | 6/6 | 4/6 | RPT100 容量锚定及候选搜索的开发结果。M2 按该次报告口径，终点 MAE 2.985 mAh。 |
| [Phase 3 冻结开发运行](../MSCC/joule_mj1_stage_a_closed_loop/verify_summary.json) | 12/12 | 12/12 | 9/12 | 12 条区间均实际串接了条件 11D、CCCV 7D-B 和终点 RPT。联合 9/12，两组为 5/6、4/6，冻结整批验收未通过。 |
| [c29 四锚点开发对照](../MSCC/joule_mj1_stage_a_nonlinear_m3/c29_shape_comparison/shape_scoring_summary.json) | 4/4 | 4/4 | 0/4 | 同一个 RPT200 起点的四个显式 7D 锚点。另一个锁定 11D 对照在 M1 停步。 |

Phase 3 的三个终点超差都发生在 M1、M2 已通过的区间。c60 的 RPT200→300 为 −6.41 mAh，c12 的 RPT300→400 为 +24.13 mAh，c26 的 RPT300→400 为 −8.70 mAh。[逐区间结果与 7D-B 拟合证据](../MSCC/joule_mj1_stage_a_closed_loop/README.md)

**c29 的 M1 通过。** 映射后的模拟起点为 3.118672 Ah，实测为 3.120641 Ah，误差 −1.969 mAh。3.180018 Ah 来自同一满充检查点未应用该次 11D 映射的原生模拟对照，两次模拟之差 −61.345 mAh 仅供诊断。c29 的 1C 形状使用更正件，M3 仍为 0/4。[M1 原始记录](../MSCC/joule_mj1_stage_a_nonlinear_m3/c29_shape_comparison/c29_rpt201_projection_protocol_contrast/m1_gate.json) · [原生模拟对照](../MSCC/joule_mj1_stage_a_nonlinear_m3/c29_shape_comparison/c29_rpt200_short_contrast/B1/rpt_200/rpt_protocol_record.json) · [1C 形状更正](../MSCC/joule_mj1_stage_a_nonlinear_m3/c29_shape_comparison/shape_scoring_1c_verified.json)

**Wave 1 离线诊断（零新求解，跨家族盲审 `PASS_WITH_CAVEATS`，0 P0 / 0 P1）。**
- 7D-B 开发集误差分解：57 dev 芯 / 170 区间 Stage-1 LOO MAE 11.74 mAh（最大 77.64 mAh），18 折双 LOO 等芯 MAE 11.83 mAh（Stage-1 主导 13.67 vs 截断 2.17 vs Stage-2 代理 2.11 mAh）；协议切换与 Stage-2 归一化 `log10(D_sei)` 两候选均恶化双 LOO，均不进入 Wave 2C（含探索期读取共享 `roster.json` 的 P2 程序性披露）。[7D-B 误差诊断](stage_a_diagnostics/seven_d_error_audit/summary.md)
- 1C 分段与原始松弛窗对齐：完整复现 Issue #31 评论 #10 全部基准；57 dev 芯 228 段实测中位 $J=+27.83$、$E_{10}=12.66$ mAh；18 芯 × 6 RPT 确认 `0..901` 行有效时钟、行 `902..1501` 缺钟、RPT500 缺 SOC 表；可核实组 2 慢松弛尾段（`600–1798 s`，量程 ~2.0–3.5 mV）压降与实测 $J$ 在控制 RPT 阶段后仍强相关（偏相关 `r=0.916–0.921`）；冻结 Wave 2A/2B 配对为 `c29@RPT200` + `c14@RPT300`。 [1C 与松弛窗诊断](stage_a_diagnostics/one_c_and_relaxation_audit/summary.md)

**Wave 2A 数值收敛归档（`59631_[0-7]` + `59639`，Lead A 终审签认 `gate_passed=false` / `wave2b_triggered=false` / `numerical_convergence_verified=false`）。**
- 8/8 预算用尽且零重试（另保留 `59622` 0 秒启动前日志路径失误归档于 `stage_a_wave2/wave2a_failed_launch_59622/`）；仅完成 12/296 项（Arm4 vs Arm1 RPT 0.1C/0.5C 差 `0.0 mAh`），余 284 项缺失。有效留档 B 档 4/4 RPT（74/74 步，Li `≤9.69e-15 mol`，孔体积 `0`）、Arm4 2/2 尾态精确往返（`exact_roundtrip=true`）与 Arm3 2/2 152→500 守恒重映射及单次 DAE 一致化（`alg_inf = 9.427e-11` / `6.674e-12`）；B 档在老化入口因 `engine.pending_handoff` 报错中止，S 档 4/4 在统一 `atol=1e-14` 且关闭负极 `jtot` 分量容差下触发 `IDA_ERR_FAIL`（单因果未证实），时间/网格/10 圈重载收敛仍 `UNVERIFIED`。[冻结合同](stage_a_wave2/wave2a_frozen_contract.json) · [Wave 2A 归档摘要](stage_a_wave2/wave2a/summary.md)

## 运行与归档

- 新 CCCV 结果写入本目录。默认起点检查点路径为 `CCCV/cell_<id>/rpt_<cycle>/endpoint_full_charge/endpoint_checkpoint.json`。存于旧目录的 CCCV 原生检查点用 `--checkpoint-path` 显式指定。
- CCCV 7D-B 和配套条件 11D 已接入主分支的区间入口。运行时选用 `--seven-d-mode cccv_model`，模型位置见 [模型索引](../../model/README.md)。
- 全量总账仍为 405 个端点、324 个区间，保留缺测、排除和失败。Phase 3 独立 test 为 0/48，继续封存，`release_ready=false`。留出终点仅用于评分。
