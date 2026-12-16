# 结果入口（先看这里）

本页按**科学问题与活跃状态**给出当前结论、代表图/报告、可追溯证据与边界。新运行一律写入既有 `results/CCCV/`、`results/MSCC/` 等用途目录；不再新增 "wave/stage/round" 顶层目录，历史运行标签只作为内部目录名保留。

本页是结果导航，不是批准或发布声明。除特别注明外，冻结物理证据保持 `parameter_truth_available=false, verdict_emitted=false, release_ready=false, exact_waveform_match=false`。

## 当前活跃问题

### #39 推进非均质老化机制（`feat/heterogeneous-model`，工作树 `feat-issue-37-nonlinear-7503a4cc2ea1f5ca`）

- **当前结论**：已建立 clean Dev51 三芯（54/55/71）cell-conditioned 11D + 固定注册 7D 先验参考的连续机制轨迹（cycles101–500，含真实 RPT200/300/400），并对固定 k 机械暴露、空间/平均 LAM 配对与 Weibull 机制做离线筛查。结果**仅机制与工具证据**：三芯均未复现实测 late knee（Cell54 约 308 圈、Cell55 约 427.5 圈），各 100 圈阶段衰减整体减速；Σ 配对在 f=0.2/λ=3 下空间增量 T3−U3 近零（Cell54/81 在数值一致性尺度内，Cell55 约 0.2% 平均效应）且呈弱负反馈/自限，按预定停止条件不扩展 λ/f，不启动 DFN 耦合或正式 R1。
- **状态**：`OPEN / 进行中`；正式 clean 7D 标定/整芯留出预测尚缺 clean 7D cell-conditioned 参数与经批准的 clean holdout，当前**未执行**，不得把 11D 辨识、prior-7D 轨迹或合成测试说成正式验证。
- **代表报告**：[最新机制与 clean 7D 工具报告](CCCV/issue39_heterogeneity/clean7d_early_conditioning_report.md)、[clean 初态/早期输入审计](CCCV/issue39_heterogeneity/clean_cell_conditioned_input_audit.md)、[固定 k 驱动审查与换算](CCCV/issue39_heterogeneity/weibull_fixed_k_driver_audit.md)、[连续配对报告](CCCV/issue39_heterogeneity/continuous_pairing_analysis_t3u3_101_339/issue39_continuous_pairing_report.md)、[Cell55 历史连续续接 101–458](CCCV/issue39_heterogeneity/cell55_rpt100_101_458_merged_analysis/issue39_cell55_101_458_continuation_report.md)、[首轮证据与最小试验设计](CCCV/issue39_first_round/issue39_first_round_report.md)。
- **代表图**：[clean11d 固定 k 驱动筛查](CCCV/issue39_heterogeneity/clean11d_weibull_driver_screen.png)、[clean11d 共享 Dc/φ 敏感性](CCCV/issue39_heterogeneity/clean11d_weibull_dc_sensitivity.png)、[固定 k 累计驱动](CCCV/issue39_heterogeneity/continuous_pairing_analysis_t3u3_101_339/weibull_mechanism_fixed_k_driver_cumulative.png)、[Cell54 配对效应](CCCV/issue39_heterogeneity/continuous_pairing_analysis_t3u3_101_339/cell54_reference_DDHHH_pairing_effects.png)、[Cell55 101–458 容量](CCCV/issue39_heterogeneity/cell55_rpt100_101_458_merged_analysis/cell55_101_458_capacities.png)、[首轮 Dev51 容量表型筛查](CCCV/issue39_first_round/issue39_cell54_55_81_measured_screening.png)。
- **可追溯证据与限制**：
  - 输入/授权：[clean 输入审计](CCCV/issue39_heterogeneity/clean_cell_conditioned_input_audit.md)、[clean 7D 审批请求](CCCV/issue39_heterogeneity/clean7d_early_approval_request.md)、[输入就绪核查](CCCV/issue39_development/clean_input_readiness.json)。只使用 Dev51，未读 `test48`/预登记六芯；三芯均属 #38 训练电芯，不当作独立 holdout。
  - 运行原始工件：`issue39_heterogeneity/continuous_pairing_analysis_t3u3_101_339/`、`issue39_heterogeneity/cell55_rpt100_101_458_merged_analysis/`、`issue39_heterogeneity/clean_cell_conditioned_11d_*`、失败保留见 [failed_runs/](CCCV/issue39_heterogeneity/failed_runs/)（62505/62506 及 62544 数值求解失败保留，chunk/adaptive 续接后完整覆盖 101–500）。
  - 测试/调试材料只在 `issue39_heterogeneity/failed_runs/` 与各原始运行目录；未迁移、未删改。
  - Issue：#39 https://github.com/Dianzhuanshaokao/BetaBattery/issues/39 。
- **历史证据（仅作 #39 线索，不是当前正式验证）**：#37 双支路小试（`feat/issue-37-nonlinear-degradation` 已合入 #39 起点）结果显示 Cell55 各阶段最小容量跳水/配对效应均接近零，未出现膝点；详见 [Issue #37 结果索引](CCCV/issue37_nonlinear_degradation/README.md)、[Stage 3 晚期摘要](CCCV/issue37_nonlinear_degradation/late_rpt400_stage3_summary/stage3_summary.md)、[代表图](CCCV/issue37_nonlinear_degradation/final_capacity_comparison.png)、[实测诊断代表图](CCCV/issue37_nonlinear_degradation/measured_diagnosis/dev51_representative_degradation.png)。

### #38 非等温/可逆容量机制与规则清理（`feat/issue-38`，工作树 `feat-issue-38-1cd9999ff4dbca83`；本机结果未合入主树）

- **当前结论**：Issue 仍 `OPEN`；本轮工作聚焦非等温/可逆容量物理扩展、clean Dev51 11D+7D 重建与条件评估。Round 0/1/2 已交付本机隔离的纯合成 11D 候选（仅诊断级同曲线回放，尚无干净 RPT100 检查点/clean manifest）、11D 运行基准与图 5 修订。**尚无已合入主树的正式验收结论；本页不引用未合入的本机报告/图作正式证据。**
- **状态**：`OPEN / 进行中`；正式结论、clean 起点与 7D cell-conditioned 标定未完成，不得把合成候选或初步图件称作正式验证。
- **可访问入口**：Issue https://github.com/Dianzhuanshaokao/BetaBattery/issues/38 ；T3 Leader 线程 `t3-thread://v2/cea9093d-8592-4b09-b64f-87eec55a2bab/mcp:launch:dd41a578be3bb7d52233c9cb7ff8fde45fed8fbd90b365e276b4766daec47368`；#38 活跃工作由该 Issue 与 T3 Leader/Worker 线程跟踪（本机隔离结果在工作树 `feat-issue-38-1cd9999ff4dbca83` 的 `results/CCCV/issue38_round*/`，未合入主树）。

## 已完成 / 冻结交付（可引用）

- **Stage A CCCV 引擎（Issue #31，已关单、成果冻结）**：Wave 9 一次性预登记独立 test48 终验 44/44 可运行完成；M3/联合 `<5 mAh` 固定分母 **34/48**、`<10 mAh` **41/48**、可运行 MAE **2.9898 mAh**；`test48` 已消耗并冻结，不再用于选模。入口见 [CCCV 结果索引](CCCV/README.md#stage-a-cccvissue-31) 与 [Achieve](../Achieve.md#stage-a-cccvissue-31成果冻结保留)。
- **Issue #33 数字孪生（Path 1 科学边界，已冻结，保持 `release_ready=false`）**：观测/信念/动作合同、原生反事实分叉/续接、动作条件化预测与早期 RUL 开发集结果、第五轮实测精度边界（含 RPT/sham 对照、H/D 四臂停止规则与 clean Dev51 来源审计）见 [Issue #33 第五轮](CCCV/README.md#issue-33-第五轮实测精度) 及 [Stage A/阶段证据](CCCV/README.md)。不是独立外部验证或全精度通过。
- **Issue #36 单核优化与吞吐（已合入冻结）**：单核热态单圈 `5.304→1.977 s`（2.68×）、完整 RPT400 `111.61→68.42 s`（1.63×）、16 物理核 `1,541.6 轨/小时`（26.3× 相对未优化单核且位级一致），运行时缓存强制启用。入口见 [Issue #36 基准索引](CCCV/README.md#issue-36-单核优化与多进程吞吐基准)。

## 分层约定

- **正式交付/结论索引**：本页、`results/README.md`、`results/CCCV/README.md`、各领域 `README.md`（[11D](11D/README.md)、[7D](7D/degradation_priors/README.md)、[MSCC](MSCC/README.md)）以及各完整报告的 `*.md`；只链接已复核的结论、图与边界。
- **运行工件**：`results/CCCV/issue39_*` 等原始运行目录、`results/MSCC/`、`results/11D/`、`results/7D/` 下的 `full_report.json`、`run_summary.json`、CSV/图/检查点；依赖既定数据血缘，不因目录名为 `wave/stage/round` 而迁移或删除。
- **测试/调试/失败档案**：明确放在 `failed_runs/`、`scratch/`、`diagnostics/`、`*_diag.json` 等（如 [issue39_heterogeneity/failed_runs](CCCV/issue39_heterogeneity/failed_runs/)）；保留原始日志、失败与部分状态作为审计证据，不混入正式结果摘要。
- **运行标签规范**：新输出按科学问题/用途命名到既有领域目录（如 `results/CCCV/<issueN>_<purpose>/` 或既有运行目录），不再新建顶层 "wave/stage/round" 目录；`Wave/Stage/Round` 仅作为内部运行文件名或历史目录名，不作一级导航。
- **维护审计**：本次开工/收尾只读清单见 [results_hygiene_audit_20261216.json](workflows_cleanup_v25/results_hygiene_audit_20261216.json)（本机忽略目录）。

## 归档与历史

既有阶段结果和原生检查点继续从原路径读取；部分名义 CCCV 历史运行存放在旧实验目录，使用时按产物协议来源核对。迁移前归档清单与恢复命令保存在 `3c300b6:results/README.md`。CCCV 运行与回归入口见 [CCCV 结果索引](CCCV/README.md#运行与归档)，模型工件归属见 [模型路径](../model/README.md)。