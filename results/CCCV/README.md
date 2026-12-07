# Stage A CCCV 结果索引

同芯相邻 RPT 的同一次运行按[项目合同](../../AGENTS.md#stage-a-cccv-闭环)评分。M1 比较 11D 映射后模拟起点与实测起点，M2 检查百圈容量严格递减，M3 比较模拟终点与实测终点。M1、M3 的绝对误差均须小于 5 mAh。

## 已有证据

| 运行 | M1 | M2 | M3 | 证据范围 |
| --- | ---: | ---: | ---: | --- |
| [P1 六芯留一](../MSCC/joule_mj1_cccv_stage_a_uniform_native/p1_02_stage2/summary/stage2_summary.json) | 6/6 | 6/6 | 4/6 | RPT100 容量锚定及候选搜索的开发结果。M2 按该次报告口径，终点 MAE 2.985 mAh。 |
| [Phase 3 冻结开发运行](../MSCC/joule_mj1_stage_a_closed_loop/verify_summary.json) | 12/12 | 12/12 | 9/12 | 12 条区间均实际串接了条件 11D、CCCV 7D-B 和终点 RPT。联合 9/12，两组为 5/6、4/6，冻结整批验收未通过。 |
| [Phase 4 36 区间闭环与盲测对照](stage_a_7dc_closed_loop/summary.md) | 36/36 | 36/36 | 7D-C 11/24 / 7D-B 3/12(盲测) | 作业 `59733`/`59779`，Lead A 终审 `PASS_WITH_CAVEATS`。36/36 M1/M2/守恒全通，`test` 0/48 封存；18 验证区间 7D-C 全面优于 7D-B（联合 8/18 vs 7/18，MAE 12.59 vs 14.41 mAh）；官方 `verify=failed`。 |
| [Wave 3 纯开发 7D-D 13 区间闭环](stage_a_wave3/dev_7dd_closed_loop/summary.md) | 13/13 | 13/13 | 5/13 (p1_6 4/6) | 作业 `59871`/`59897`，严格纯开发（`val=0/test=0`），Opus 5.5 复核 `PASS`。1,300 圈守恒全通、饱和 `0/13`；7 路既往饱和膝盖段 MAE `17.98→11.06 mAh`（最大 `60.56→20.44 mAh`）。 |
| [Scheme 3A 7D-D 18 区间前瞻盲评](stage_a_wave3/val18_7dd_blind/summary.md) | 18/18 | 18/18 | 6/18 (`<10 mAh` 13/18) | 作业 `59898`/`59899`，Lead A 终审 `PASS_WITH_CAVEATS`。1,800 圈守恒全通（max Li `8.335e-14 mol`）、饱和 `0/18`、`test` `0/48` 封存；`val_all18` MAE `11.83` / RMSE `18.94` / max `59.49 mAh` 均优于 7D-C/7D-B，`7D-C` 严格 `<5 mAh` 仍为 `8/18` 领先。 |
| [Wave 4 纯开发 7D-E (K=20) 15 区间闭环](stage_a_wave4/dev_7de_closed_loop/summary.md) | 15/15 | 15/15 | 8/15 (`<10 mAh` 13/15) | 作业 `60023`/`60024`/`60025`（`7bb6afd`），独立口径 `online_causal_cycle_20`（严格 `val=0/test=0/roster=false`），Lead A 终审 `PASS_WITH_CAVEATS`。1,500 圈守恒全通（max Li `8.088e-14 mol`、孔体积 `0`）、反混并 `15/15`；全 15 区间 MAE `5.43 mAh`（同区间 13 路 `8.12→5.96 mAh`）、极端压力 `c13@400` 5 步缓降 `+1.16 mAh` 与 `c9@200` 拐点 `+2.83 mAh` 双过。 |
| [Wave 5 5A 冻结 7D-E (K=20) 18 区间前瞻盲评](stage_a_wave5/val18_7de_blind/summary.md) | 18/18 | 18/18 | 11/18 (`<10 mAh` 16/18) | 作业 `60046`/`60047`（`8e9e00e`），`online_causal_cycle_20` 独立口径，Lead A 终审 `PASS_WITH_CAVEATS`。1,800 圈守恒全通（max Li `9.384e-14 mol`、孔体积 `0`）、0 饱和、反混并 `18/18`、`test 0/48` 封存；`val_all18` MAE `6.52` / 中位 `3.07` / RMSE `11.43` / Max `39.49 mAh`（`val6` `5/6`、MAE `2.04 mAh`），全面大幅领先 7D-D/C/B。 |
| [Wave 5 5B 纯开发 RPT100→200 6 芯双留一闭环](stage_a_wave5/rpt100_dev6_closed_loop/summary.md) | 6/6 (P1) | 12/12 | K=0 6/6 / K=20 5/6 | 作业 `60121`/`60122`（6×4 锚点池，`cubic_u` LOO `0.18 mAh`，`alpha_20=0.6859`）+ `60150`/`60151`（12 路双留一闭环），Lead A 终审 `PASS_WITH_CAVEATS`。100% 注册 Li2025 先验 `[-20,-17]` 内、3,600 圈守恒与单调全通；`open_loop_k0` 联合 `6/6`（MAE `1.79 mAh`），`online_causal_cycle_20` 联合 `5/6`（MAE `2.42 mAh`）。 |
| [c29 四锚点开发对照](../MSCC/joule_mj1_stage_a_nonlinear_m3/c29_shape_comparison/shape_scoring_summary.json) | 4/4 | 4/4 | 0/4 | 同一个 RPT200 起点的四个显式 7D 锚点。另一个锁定 11D 对照在 M1 停步。 |

Phase 3 的三个终点超差都发生在 M1、M2 已通过的区间。c60 的 RPT200→300 为 −6.41 mAh，c12 的 RPT300→400 为 +24.13 mAh，c26 的 RPT300→400 为 −8.70 mAh。[逐区间结果与 7D-B 拟合证据](../MSCC/joule_mj1_stage_a_closed_loop/README.md)

**c29 的 M1 通过。** 映射后的模拟起点为 3.118672 Ah，实测为 3.120641 Ah，误差 −1.969 mAh。3.180018 Ah 来自同一满充检查点未应用该次 11D 映射的原生模拟对照，两次模拟之差 −61.345 mAh 仅供诊断。c29 的 1C 形状使用更正件，M3 仍为 0/4。[M1 原始记录](../MSCC/joule_mj1_stage_a_nonlinear_m3/c29_shape_comparison/c29_rpt201_projection_protocol_contrast/m1_gate.json) · [原生模拟对照](../MSCC/joule_mj1_stage_a_nonlinear_m3/c29_shape_comparison/c29_rpt200_short_contrast/B1/rpt_200/rpt_protocol_record.json) · [1C 形状更正](../MSCC/joule_mj1_stage_a_nonlinear_m3/c29_shape_comparison/shape_scoring_1c_verified.json)

**Wave 1 离线诊断（零新求解，跨家族盲审 `PASS_WITH_CAVEATS`，0 P0 / 0 P1）。**
- 7D-B 开发集误差分解：57 dev 芯 / 170 区间 Stage-1 LOO MAE 11.74 mAh（最大 77.64 mAh），18 折双 LOO 等芯 MAE 11.83 mAh（Stage-1 主导 13.67 vs 截断 2.17 vs Stage-2 代理 2.11 mAh）；协议切换与 Stage-2 归一化 `log10(D_sei)` 两候选均恶化双 LOO，均不进入 Wave 2C（含探索期读取共享 `roster.json` 的 P2 程序性披露）。[7D-B 误差诊断](stage_a_diagnostics/seven_d_error_audit/summary.md)
- 1C 分段与原始松弛窗对齐：完整复现 Issue #31 评论 #10 全部基准；57 dev 芯 228 段实测中位 $J=+27.83$、$E_{10}=12.66$ mAh；18 芯 × 6 RPT 确认 `0..901` 行有效时钟、行 `902..1501` 缺钟、RPT500 缺 SOC 表；可核实组 2 慢松弛尾段（`600–1798 s`，量程 ~2.0–3.5 mV）压降与实测 $J$ 在控制 RPT 阶段后仍强相关（偏相关 `r=0.916–0.921`）；冻结 Wave 2A/2B 配对为 `c29@RPT200` + `c14@RPT300`。 [1C 与松弛窗诊断](stage_a_diagnostics/one_c_and_relaxation_audit/summary.md)

**Wave 2A v4 数值收敛通过（Lead A 签认 `numerical_convergence_verified=true`）。**
- 经 v1（`59631`）→ v2（`59646`/`59654`，5/8 通过）→ v3（`59656`/`59659`，7/8 通过）→ v4（`59660`/`59661`，单路 `c29_arm2` 补齐）闭环收口，最终 **`gate_passed=true`、`8/8` 有效、`296/296` 严格 `< 1.0 mAh`、最大差 `0.204324 mAh`**（c29/c14 152→500 细网 `Arm3−Arm1` `0.2043 / 0.1770 mAh`；`Arm2−Arm1` `1.08e-4 / 8.19e-5 mAh`；双芯 `Arm4−Arm1` `0.0 mAh`；最大 Li 残差 `3.345e-14 mol`、孔体积 `0`）。通用引擎修复已跨家族终审合入 `feat/cccv-engine @ 3c8b5ae`（`122 passed`）。[v4 冻结合同](stage_a_wave2/wave2a_v4_frozen_contract.json) · [v4 评估摘要](stage_a_wave2/wave2a_v4/summary.md)

**Wave 2B（`11/12` 预算）与纯开发集 7D 升级诊断完成。**
- Wave 2B（`59666` + `59684`）：在 `c29@RPT200` + `c14@RPT300` 证实标准 11D 热加载偏移仅 `-4.3 / -8.4 mAh`，后验分散度主导 1C CC/CV 劈裂，但均无法复现 1C 实测边界回升 $J$ 与早段弯曲（`curv10_mid 0.085–0.756` vs 实测 `4.57–5.69 mAh`）。[Wave 2B 摘要](stage_a_wave2/wave2b/summary.md)
- 纯开发 57 芯 7D 预测上限审计（零 `validation`/`test` 读取）：`F_phys_compact` 将 Stage-1 整芯 LOO MAE 由 `11.74` 压至 `7.36 mAh`（`102/170 < 5 mAh`），Stage-2 `quad_u + u*(is_D, is_H, log L_SEI)` 将 4 锚点代理 LOO MAE 由 `2.67` 压至 `1.23 mAh`。[dev 7D 审计](stage_a_diagnostics/dev_7d_predictability_audit/summary.md)
- Stage-2 高衰减 7D 先验轴百圈探针（`59667_[0-5]`，`c29@RPT300` 6/6 完成、M2 101/101 严格递减）：证实注册先验内 `k_pl/beta_p/k_cr` 在 `D_sei=-17.0` 之上仅增 `≤0.13 mAh`，确认 1D `D_sei` 为现行注册先验最大有效衰减轴。[高衰减轴探针](stage_a_diagnostics/stage2_high_fade_axis_probe/summary.md)

**Phase 4 36 区间 M1–M2–M3 闭环验证与 `7D-C` vs `7D-B` 盲测对照（Lead A 终审 `PASS_WITH_CAVEATS`）。**
- 纯开发 57 芯 `7D-C`（`F_curated23 + ExtraTrees + quad_u`，Opus 5.5 盲审 `APPROVE_WITH_CAVEATS`，零 `validation`/`test` 读取）将 Stage-1 LOO MAE 由 `11.741` 压至 `6.757 mAh`（`-42.4%`），Stage-2 四锚点代理 MAE 由 `2.67` 压至 `1.081 mAh`（`-59.5%`）。[7D-C 拟合报告](stage_a_7dc_closed_loop/seven_d_fit_report_7dc.json) · [7D-C 归档模型](stage_a_7dc_closed_loop/model_7dc/joule_mj1_cccv_interval_model.json)
- 实跑验证（`59733` 36 路 `0:0`、`59735` 回归 `149 passed`、`59779` 评估）：**M1 36/36（最大 `|e0|=3.5301 mAh`）、M2 36/36（100/100 步严格递减）、连续守恒 36/36（最大 Li 残差 `1.112e-13 mol`、孔体积 `0`）、`test` `0/48` 封存**。18 条跨芯验证（`val6 + val_new12`）7D-C 全面优于 7D-B（联合 `8/18 vs 7/18`、`<10 mAh` `13/18 vs 11/18`、MAE `12.59 vs 14.41 mAh`；两臂均非饱和 14 条为 `7.41 vs 9.34 mAh`；共享 `c73` 两条 `D_sei=-17.0` 饱和段精准同为 `+81.50/+39.11 mAh`）。官方 `verify=failed`（`p1_6+val6` 7D-C 7/12 vs Phase 3 7D-B 9/12），后续经 Dispatcher 1B 批准已提升 `7D-C` 至 `model/7D/`（`a12dd09`），Issue #31 保持 `OPEN`。[封存清单](stage_a_7dc_closed_loop/phase4_sealed_manifest.json) · [官方 verify](stage_a_7dc_closed_loop/verify_7dc_summary.json) · [头对头汇总](stage_a_7dc_closed_loop/phase4_head_to_head_summary.json) · [Phase 4 摘要](stage_a_7dc_closed_loop/summary.md)

**Wave 3 方案 2A 纯开发 `7D-D` 扩展先验突破（Opus 5.5 代码盲审 `APPROVE` + `59897` 整改复核 `PASS`，衔接 Lead A 原始复算）。**
- 物理探针 `59780`（16/16 `0:0`）证实 1D 扩展 `log10(D_sei) ∈ [-17.75, -16.25]` 是唯一无干涸、M2 100% 严格单调解锁 `-100 ~ -250 mAh` 膝盖衰减的路径；Track 3B（Opus 5.5）确认 Stage-1 保持 `F_curated23 | resid | ExtraTrees`。[高衰减探针](stage_a_wave3/high_fade_physics_probe/summary.md) · [Stage-1 研究](stage_a_wave3/dev_stage1_wave3_study/summary.md)
- 180 路 6 锚点池（`59799` 60/60 上锚点 + 120 路硬链接）拟合 `7D-D`（`59869` / `59870` `151 passed`，`--allow-extended-7d-prior` 默认 fail-closed，零改动 `configs/`）：6 锚点代理 LOO MAE `1.793 mAh`（先验内 4 锚点 `1.254 mAh`），30 上下文双 LOO MAE `8.934 / 等芯 8.237 mAh`（上饱和 `7/30 → 0/30`）。[7D-D 拟合报告](stage_a_wave3/model_7dd_fit/seven_d_fit_report_7dd.json) · [冻结 7D-D 模型](stage_a_wave3/model_7dd_fit/model_7dd/joule_mj1_cccv_interval_model.json)
- 13 区间单核纯开发全闭环（`59871`/`59897`，严格 `val=0 / test=0 / roster_json_read=false`）：**M1/M2/守恒 13/13**（1,300 圈 max Li 残差 `1.604e-13 mol`、孔体积 `0.0 m³`）、饱和 `0/13`；`p1_6` 实跑 `4/6`（MAE `4.69 vs 5.18 mAh`），7 路既往饱和膝盖段 MAE `17.98→11.06 mAh`（`-38.5%`）、最大误差 `60.56→20.44 mAh`（`-66.2%`）。冻结 `7D-D` 已完成 Scheme 3A 18 区间前瞻盲评。[封存清单](stage_a_wave3/dev_7dd_closed_loop/phase5_7dd_dev_manifest.json) · [Wave 3 闭环摘要](stage_a_wave3/dev_7dd_closed_loop/summary.md)

**Wave 4 方案 4C 纯开发 `7D-E (K=20)` 在线同化与 `RPT100` Stage-1（Opus 5.5 代码盲审 `APPROVE` + Lead A 终审 `PASS_WITH_CAVEATS`）。**
- 可行性探针：Track 4A（`59946`，57 芯 LOO）证实 `K=20`（`Ridge+ExtraTrees` 残差叠加）将 `RPT200–400` Stage-1 MAE 由 `6.757` 压至 `4.594 mAh`（`<5 mAh` `119/170`），`RPT100` 零伪造 `RPT0` 达 `3.099/3.1025 mAh`（`49/56`）；Track 4B（`59947`/`59955`）证实 `cycle 20→21` 原生 `D_sei` 更新守恒全通并确定 `alpha_20=0.7725` 与 `≤0.12 dex/cycle` 向下缓降。[Track 4A 研究](stage_a_wave4/online_assimilation_and_rpt100_study/summary.md) · [Track 4B 物理探针](stage_a_wave4/mid_interval_assimilation_probe/summary.md)
- 纯开发拟合与 15 区间闭环（`60006`/`60023`/`60024`/`60025`，`7bb6afd`，严格 `val=0 / test=0 / roster_json_read=false`）：30 上下文严格双 LOO MAE `8.934→4.975 mAh`（`-44.3%`）；15 区间单核实跑达成 **完成/M1/M2/守恒/反混并 15/15**（1,500 圈 max Li `8.088e-14 mol`、孔体积 `0`；`Q[21]-Q[20] ∈ [-1.6125, -0.1441] mAh`）、严格 M3 与联合达标 **`8/15`**（`<10 mAh` **`13/15`**，MAE **`5.4315 mAh`**）、同区间 13 路对照 `7D-D (K=0)` MAE `8.1209→5.9603 mAh`、`dev12_stress2` 双过（`c13@400` 5 步缓降 `+1.16 mAh`、`c9@200` 拐点 `+2.83 mAh`）。[7D-E 拟合报告](stage_a_wave4/model_7de_fit/seven_d_fit_report_7de.json) · [封存清单](stage_a_wave4/dev_7de_closed_loop/phase6_7de_dev15_manifest.json) · [Wave 4 闭环摘要](stage_a_wave4/dev_7de_closed_loop/summary.md)

**Wave 5（5A 跨芯盲评 + 5B 纯开发 `RPT100` 同域标定与闭环，双获 Lead A `PASS_WITH_CAVEATS`）与 Wave 6 Track C 只读盘点。**
- Scheme 5A（`60046`/`60047`）：冻结全开发 `7D-E (K=20)` 在 `val6 + val_new12` 达成完成/M1/M2/守恒/反混并 `18/18`、联合 `11/18`、`<10 mAh` `16/18`、MAE `6.52 mAh`（`val6` `5/6`、MAE `2.04 mAh`），`test 0/48` 严格封存。[5A 封存清单](stage_a_wave5/val18_7de_blind/val18_7de_sealed_manifest.json) · [5A 四臂汇总](stage_a_wave5/val18_7de_blind/summary.md)
- Scheme 5B（`60121`/`60122` + `60150`/`60151`）：P1 6 芯 × 4 注册先验锚点 `[-18.25, -17.00]` 达成 `cubic_u` LOO `0.1826 mAh`、`alpha_20_net=0.6859`；6 芯双留一闭环 `open_loop_k0` **`6/6`（MAE `1.79 mAh`）**、`online_causal_cycle_20` **`5/6`（MAE `2.42 mAh`）**。[5B 锚点池](stage_a_wave5/rpt100_stage2_anchor_pool/summary.md) · [5B 闭环汇总](stage_a_wave5/rpt100_dev6_closed_loop/summary.md)
- Wave 6 Track C（Hydrogen 只读盘点）：证实 PyBaMM 26.4.3 双相与 `"SEI on cracks"` 冲突且现有观测不可辨识，结论 **`STOP / HOLD`**。[Track C 盘点](stage_a_wave6/track_c_composite_anode_audit/summary.md)

## 运行与归档

- 新 CCCV 结果写入本目录。默认起点检查点路径为 `CCCV/cell_<id>/rpt_<cycle>/endpoint_full_charge/endpoint_checkpoint.json`。存于旧目录的 CCCV 原生检查点用 `--checkpoint-path` 显式指定。
- CCCV 7D-B 和配套条件 11D 已接入主分支的区间入口。运行时选用 `--seven-d-mode cccv_model`，模型位置见 [模型索引](../../model/README.md)。
- 全量总账仍为 405 个端点、324 个区间，保留缺测、排除和失败。Phase 3 独立 test 为 0/48，继续封存，`release_ready=false`。留出终点仅用于评分。
