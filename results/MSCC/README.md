# 历史仿真结果索引
> 归档说明（2026-12-16）：joule_mj1_mscc_capacity_acceptance 与 joule_mj1_phase2_mscc_chains 已压缩归档至 /home/zxsun/archive/betabattery-pre-gov-20261216/，文中相关链接需解压后查看。

本目录保留历史运行原路径。当前分支的运行方式、验收标准和开发状态见 [CCCV 结果索引](../CCCV/README.md)。

## Issue 31 Stage A CCCV 与 P1

- 两段 CCCV 工程基线包含六步 M/D/H、完整 RPT、原生热续接和冻结 Gr–SiOx 同质有效力学。L8 完成 `100/100` 圈，路线 A 完成两组 10 圈力学对照，路线 B 完成 `48/48` 路百圈 7D 开发扫描。历史 N8 扫描的模型路径见[模型索引](../../model/README.md)。[路线 A](joule_mj1_cccv_stage_a_gr_siox/summary/stage_a_screen_summary.json) · [路线 B](joule_mj1_cccv_stage_a_7d_scan/summary/stage_a_7d_scan_summary.json) · [扫描 LOO](joule_mj1_cccv_stage_a_7d_scan/summary/stage_a_7d_loo_report.json)
- P1 六芯中，M1 `6/6`，热加载误差 −0.130 至 +3.491 mAh，资格检查 `24/24`。M2 `6/6`，每折 101 个分叉点严格单调。M3 六折均完成，严格 `<5 mAh` 为 `4/6`，MAE `2.985 mAh`。P1 的代码与实验仍归属 `feat/mj1-p1-stage2-loo@3277b36`，试跑及搜索数据恢复见[归档索引](../README.md#issue-30-与-issue-31-阶段归档)。[M1 汇总](joule_mj1_cccv_stage_a_uniform_native/p1_02/summary/m1_summary.json) · [Stage 2 汇总](joule_mj1_cccv_stage_a_uniform_native/p1_02_stage2/summary/stage2_summary.json) · [Issue 签认](https://github.com/Dianzhuanshaokao/BetaBattery/issues/31#issuecomment-7316106846)
- 证据覆盖 18 个已验证满充端点和 6 个百圈留一区间，对应 Stage A 总账 `18/405`、`6/324`。六芯的 RPT100 锚、原生满充与续接尾态、RPT 和逐圈来源记录继续用于复放。SOH 已在 6 个区间实评，R 与 LLI/LAM 通道尚无区间实测验证。独立 test 仍封存。
- c60/RPT300 与 c47/RPT400 的终点容量误差较小，原生重放与实测的 Q–V 截止尾段仍有曲率差异。冻结 OCP 下的窗口变化与固定原生轨迹下的 OCP 诊断限于这两个端点。[电压分账](joule_mj1_cccv_stage_a_uniform_native/p1_02/summary/joule_mj1_rpt_voltage_components.json) · [固定 OCP](joule_mj1_cccv_stage_a_uniform_native/p1_02/summary/joule_mj1_rpt_fixed_ocp_tail_holdout.json) · [固定窗口](joule_mj1_cccv_stage_a_uniform_native/p1_02/summary/joule_mj1_rpt_fixed_window_ocp_holdout.json)

## Issue 30 分阶段证据

- N8/B2 冻结验证为 `28/33`，旧 `n8_s44` 起点上的 v5 百圈验证为 `13/24`。B2+v5 组合仍未跑。原试验的固定范围、证据索引和细分指标可由 `git show c22c366:Achieve.md` 查阅。[B2 端点验证](joule_mj1_mscc_capacity_acceptance/endpoint_reload_summary_n8_qeq_capmedoid64_s0_hash_val.json) · [v5 百圈汇总](joule_mj1_mscc_capacity_acceptance/n8_s44_holdout_validation_runs_v5_rpt/validation_acceptance_summary_provenance.json)
- E1–E3 通用引擎改动由 `7531ac1` 合并，记录的合并回归为 `260 passed`。Direction A 的 33 个新任务均完成百圈与终点 RPT，32 项有完整 101 点，1 项命中双门槛。观察限于具名 MSCC 改写和对应力学设置。[E1](joule_mj1_mscc_capacity_acceptance/diagnostic/e1_intermediate_lam/e1_summary.json) · [E2](joule_mj1_mscc_capacity_acceptance/diagnostic/e2_plating_porosity_graphite_lam/e2_summary.json) · [E3](joule_mj1_mscc_capacity_acceptance/diagnostic/e3_mixed_sei_reservoir/e3_summary.json) · [Direction A](joule_mj1_mscc_capacity_acceptance/diagnostic/direction_a_asym_stress_reservoir/direction_a_summary.json) · [Issue 签认](https://github.com/Dianzhuanshaokao/BetaBattery/issues/30#issuecomment-7316104536)

## 运行记录

| 运行 | 起点与输入 | 已核实结果 | 证据 |
| --- | --- | --- | --- |
| 47011 | cell1/RPT200；100→200 log10后验均值；动作[1.5,1,0.75,0.5] | Slurm FAILED/1:0，9分08秒；63完成、1失败、36未尝试。第64圈返回放电单批残差2.006314824e-9 mol触发原2e-9限制 | `47011/`（已于 2026-11-16 清理） |
| 47012 | 恒定 SEI 快照 11D、100→200 的 7D log10 均值、RPT100 迁移隐态；动作[1.5,1,0.75,0.5] | Slurm COMPLETED/0:0，13分31秒；100/100完成，600个命名事件完成。这是引擎长期执行证据，不是固定 7D 后重做的终点 11D SBI | [summary](47012/summary.json)、[输入](47012/inputs.json)、[第100圈](47012/action_1p5_1_0p75_0p5_cycle_100.json) |
| 47013 | 与 47012 相同的三类输入；一次新准备，目标1000圈 | 已完成：1000/1000圈，失败0、未尝试0，准备完成；这是同一固定7D均值/动作/假设下的长期执行证据，不是终点SBI或EOL | [summary](47013/summary.json)、[运行说明](47013/README.md)、[输入](47013/inputs.json)、[配置](47013/config.json) |
| 47026 + 47030 终点验证 | cell1/RPT100 11D后验均值、100→200区间后验均值7D、显式隐态假设；RPT200 0.1C满充checkpoint；校正后RPT200 tail + 0.5C到10% + 动作[1.5,1,0.75,0.5] | 47026的interval阶段完成100圈M和完整RPT200并保存checkpoint，整个作业随后因模块导入错误FAILED；47030完成校正tail/准备/MSCC单圈，无违规。校正Q–V电压RMSE 31.97mV、容量相对误差1.52%；interval RPT200 RMSE 31.16mV。不是终点SBI或EOL | [运行说明](endpoint_rpt200_interval_mean/README.md)、[validation_summary_small](endpoint_rpt200_interval_mean/validation_summary_small.json)、[checkpoint](endpoint_rpt200_interval_mean/interval/endpoint_full_charge/endpoint_checkpoint.json)、[plots](endpoint_rpt200_interval_mean/interval/plots/) |
| 47033 端点SBI先验数据 | RPT200 checkpoint；200个注册11D先验候选；每候选只跑0.1C完整放电 | 116 completed / 84 forward_failed / 0 mapping/配置错误；104 train/12 validation；51:32；未训练 | `endpoint_sbi_prior_200_47033/`（已清理；跟踪元数据见 Git 历史） |
| 47031 长跑验证 | 47030 checkpoint；校正后 RPT200 tail + 0.5C 到 10%；3 圈示例动作表 | 3/3 completed、失败0、未尝试0、无违规；逐圈 SOC 10%、电压约3.2916–3.2917 V；非策略/EOL结论 | `47031/`（已清理；跟踪元数据见 Git 历史） |
| 47039 端点SBI 200D 修复 | 47033 数据集；整列 NaN 与零方差条件列丢弃（23 常量 + 1 NaN），输入 200D；2000 epochs/CPU/seed 0 | training_complete；train NLL -17.77 / validation 30.93；原始样本 82% 在 box 内，拒绝采样成功；104 行上过拟合，7/11 维无单曲线签名 | `endpoint_sbi_train_fixed_47039/`（已清理；见 Git 历史） |
| 47041 端点SBI 5000-epoch 预算 | 同上；5000 epochs/CPU/seed 0 | training_complete；train NLL -28.77 / validation 63.56（差距从 48.7 增至 92.3）；原始样本 88% 在 box 内；延长训练加重过拟合，瓶颈是 104 行 | `endpoint_sbi_train_budget5000_47041/`（已清理；见 Git 历史） |
| 47040 端点SBI扩展数据 | 同一RPT200 checkpoint、固定7D；1000个注册11D先验候选 | 531 completed / 469 forward_failed；477 train/54 validation；映射失败/配置错误0，失败不补抽 | `endpoint_sbi_prior_1000_47040/`（已清理） |
| 47042 端点SBI 5000步训练 | 47040成功样本；200D Q–V，CPU/seed0 | training_complete，5000 optimizer steps；最终训练批损失−11.7454；完整验证NLL 19.6997，劣于2000步和prior-only基线 | `endpoint_sbi_train_formal1000_47042/` 与旧权重 `47042`（已清理；见 Git 历史） |
| 47043 端点SBI 2000步训练 | 计划使用同一47040数据 | 输出路径在训练开始前被误拒，FAILED；没有训练工件 | `joule_endpoint_sbi_train-47043.err`（已随 `<47400` 日志清理） |
| 47045 补齐原2000步训练 | 同一47040数据、477/54切分、CPU/seed0、200D Q–V | COMPLETED/0:0，2:15；2000 optimizer steps，最终训练批损失−6.26235；完整验证NLL 13.5511，按预定规则被选中，仍劣于prior-only基线 | `model/11D/endpoint_sbi_epochs_two_thousand_47045/`（已清理；见 Git 历史） |
| 47046 后验评价首次接线 | 47042/47045模型与47040固定切分 | FAILED/1:0，9秒；CLI错误读取inputs顶层input_dim导致KeyError，尚未NLL/后验采样/P2D | `endpoint-sbi-eval-47046.err`（已清理） |
| 47047 固定endpoint后验评价 | 47042/47045，47040完整477/54配对，raw各1000，固定seed | COMPLETED/0:0，16秒；2000步val NLL 13.551优于5000步19.700，但均差于prior-only 6.251；选2000步导出draw0，仅作描述性诊断 | `endpoint_sbi_evaluation/`（已清理） |
| 47048 所选posterior draw0 P2D诊断 | 47045模型、seed20261014 draw0；同一RPT200原生checkpoint/固定7D/动作 | FAILED/1:0，53秒；显式映射返回，RPT tail报IDA_ERR_FAIL，rpt_failed；准备和MSCC未尝试，不重试/不换候选 | `endpoint_rpt200_endpoint_draw0_47048/` 与 `47048.err`（已清理） |
| 47423 任意相邻RPT热加载MSCC验证 | cell8/RPT200→300；RPT200原生满充checkpoint+cell8 RPT200 11D+共享7D后验均值；动作[1.5,1,0.75,0.5]×100+终点0.1C充放 | COMPLETED/0:0，22:33 (c4)；100/100圈completed、失败0、非有限0；600批全池Li残差绝对值≤2.712e-9 mol、100圈和−1.372e-9 mol；anchor 3.1472 Ah→终点0.1C 3.1202 Ah (99.14%)；跨协议诊断，非M实测协议/EOL/参数真值 | [inputs](47423/inputs.json)、[summary](47423/continuation_summary.json)、[rpt200_tail](47423/rpt200_tail.json)、[终点0.1C](47423/endpoint_0p1c_diagnostic.json)、[stdout](../../slurm_logs/mj1_adj_mscc-47423.out) |
| 47859 + 47860 MSCC 7D 预检根容差重验 | `REGISTERED_ALGEBRAIC_ROOT_TOL=1e-10` 后 40 样本 × 5 圈零 oracle 预检重跑 | `40/40` 完成（`completion_rate=1.0`, `early_cv_triggered=0/40`），原 `cell_33`（idx=31）`RPT tail IDA_ERR_FAIL` 已消除；Fisher 主导结论不变 | [verified摘要](mscc_7d_precheck_40_verified/precheck_summary.json)、[agg stdout](../../slurm_logs/mj1_mscc_7d_precheck_agg-47860.out) |
| 47861 + 47862 多 RPT 原生状态生产 | 12 颗共享电芯沿既有 M/D/H 候选轨迹前推生成 RPT300 与 RPT400 原生检查点 | `RPT300` `12/12` 与 `RPT400` `12/12` COMPLETED，合计 `36/36` 原生端点检查点（`endpoint_shared_native/multi_rpt/rpt_{300,400}`） | [RPT300 cell_8](endpoint_shared_native/multi_rpt/rpt_300/cell_8/interval/endpoint_full_charge/endpoint_checkpoint.json)、[RPT400 cell_8](endpoint_shared_native/multi_rpt/rpt_400/cell_8/interval/endpoint_full_charge/endpoint_checkpoint.json) |
| 47948 / 47972 / 47974 / 47976 + 47977 + 47978..47995 多 RPT 11D 全链 | 36 端点 × 1000 先验池 → GPU 训练 `204D` SVD-4 模型 → 验证+盲测 6 芯 × 3 RPT `0.1C` P2D 回放 | `34,793/36,000` 样本；GPU 训练 `train/val/test NLL=1.7192/1.8396/1.8489`；`18×5=90/90` P2D 回放完成（`42.15–47.81 mV`, `0.0643–0.0764 Ah`） | [训练报告](endpoint_sbi_multi_rpt_deepened/training_report.json)、[评价报告](endpoint_sbi_multi_rpt_deepened/evaluation_report.json)、[c22_r200回放](endpoint_sbi_multi_rpt_deepened/p2d_replay/cell_22_rpt_200/replay_summary.json) |
| 47996 相邻 RPT 默认端到端验收 | `cell_8` RPT200→300，默认多 RPT `conditional_sbi + track_a` + `--export-terminal-rpt-checkpoint`，动作 `[1.0,1.0,1.0,0.75]` × 5 圈 | COMPLETED/0:0 (`18:47`)；5/5 圈及两 mode 终点名义 RPT 完成（`3.3804 Ah`, `nominal_soh=0.9658`），导出可读可再推理 RPT300 原生检查点 | `adjacent_rpt_mscc_cell8_default_verify/`（已于 2026-11-18 清理） |
| 47999 + 48002 RPT 门控多区间滚动双闭环 | `cell_8` RPT200→300→400，`p2d_anchor_nominal_rpt`（`sei_shifted_benchmark` `-17.65, -4.18`）与孪生多 RPT 11D+Track A+Twin 滚动对照 | `47999`（`--eleven-d-mode draw`）于第 81 圈真实触发 `2.5V` 截断 `protocol_infeasible`；`48002`（`pm50` + 32 粒子）COMPLETED/0:0 (`02:25:39`)，两区间 `200+200` 圈及 RPT300/400 门控重辨识全部完成（`ESS=1.3020 → 8.7867`） | `closed_loop_cell8_rpt200_400/`（47999 已于 2026-11-18 清理）、[48002 闭环摘要](closed_loop_cell8_rpt200_400_pm50/closed_loop_summary.json)、[48002 stdout](../../slurm_logs/mj1_mscc_closed_loop-48002.out) |
| 48174–48177 `cell_20` 四起点 100 圈/段真实硬件 0.1C 滚动双闭环与容量差可视化 | `cell_20`（`DMHMD`→MSCC 改写 `M/H/M/D`，`exact_waveform_match=false`），起点 `RPT100/200/300/400` 至 `RPT500`，Mode B（`SBI_0.1C pm50`）→ Mode A（`endpoint_sbi_multi_rpt_deepened pm50`）→ 终点 `RPT500 snapshot_0p1c` 回退，Track A 32 粒子同化真实硬件 `0.1C RPT` | 四组均在 `c10`/`c11` `COMPLETED/0:0`（`02:29:32`、`01:33:49`、`01:14:10`、`00:29:41`；前置 1 圈预检 `48173` `00:12:51` 已验证后移除）；全部 10/10 区间与 32/32 Track A 粒子完成，起点 MAE 分别为 `0.093 / 0.104 / 0.139 / 0.094 Ah`，终点 Q–V RMSE `19.89–77.21 mV`；保留 `noise_calibrated_from_hardware=false` 与 `track_b_status="frozen"`（注：4 份 JSON 中顶层元数据 `start_capacity_ah` 受当时闭包 Bug 记成末次 `current_qv=2.99645 Ah`，已随后在源码中修复且未影响仿真或容量对比图口径） | [RPT100起点](closed_loop_cell20_rpt100_500_hw/closed_loop_summary.json)、[RPT200起点](closed_loop_cell20_rpt200_500_hw/closed_loop_summary.json)、[RPT300起点](closed_loop_cell20_rpt300_500_hw/closed_loop_summary.json)、[RPT400起点](closed_loop_cell20_rpt400_500_hw/closed_loop_summary.json)、[容量对照摘要](closed_loop_cell20_capacity_comparison/README.md)、[容量对照图](closed_loop_cell20_capacity_comparison/cell_20_rolling_capacity_comparison.png)、[Q-V诊断图](closed_loop_cell20_capacity_comparison/cell_20_qv_and_track_a_diagnostics.png) |
| Issue #30 cell_20 容量漂移诊断 | 从四批闭环产物重绘逐段起终点及同 RPT 交接变化 | 10 个终点及四组 MAE 逐值一致。物理归因待同状态受控对照 | [报告](closed_loop_cell20_capacity_drift_diagnostics/README.md) |
| Issue #30 固定检查点与条件 11D 重训 | 两轮 123 端点训练与验证样本池、A–K 的纯 `draw 0` P2D 0.1C CC+CV 回放 | 11 个模型各完成 33 个验证端点，最高达标 23/33，留出验收未启动 | [对照与回放](#issue-30-固定检查点与条件-11d-重训) |
| MSCC 引擎架构图与跨电芯双闭环精度 / OOD 漂移图（图 3a / 图 3b） | 基于 `48002`、`48174–48177` 与 `endpoint_shared_native`（36 个 M/D/H 端点）汇总绘制纯矢量状态迁移原理图（`183 × 144 mm`）及 2×2 跨电芯双闭环精度/Track A/吞吐量/SVD-4 漂移对照图（`150 × 150 mm` 面板），严格保持 `parameter_truth_available=false` 与 `verdict_emitted=false` | 图 3a（SVG 规范/PDF 字号/几何碰撞 `PASS`）与 图 3b（多面板对齐 `0.0 pt`、`ready=true`、PDF 字号 `≥14 pt`、几何碰撞 `0 fail / 0 warn PASS`）及 Origin CSV 均已输出，脚本置于 [`scratch/mscc_figs/`](../../scratch/mscc_figs/README.md) | [图件说明](engine_visualization/README.md)、[引擎原理图](engine_visualization/mscc_engine_state_architecture.png)、[精度与OOD图](engine_visualization/mscc_closed_loop_accuracy_ood.png)、[区间CSV](engine_visualization/mscc_closed_loop_intervals_origin.csv)、[流形CSV](engine_visualization/mscc_endpoint_manifold_origin.csv) |

47011旧summary把未尝试数重复统计为72；本轮按100个周期索引核实实际为36，CLI已补回归修复，原summary不改写。47012计数与逐圈文件一致。47038 是修复前的 20000-epoch 诊断，在根因定位后取消，无发布产物；不再保留其权重或结论。47040已COMPLETED/0:0（3:15:19），1000次尝试得到531成功、469前向失败，477/54 train/validation；映射失败与配置错误均0。47042已COMPLETED/0:0（8:59），完成5000次Adam更新，实际200D Q–V输入，每轮随机256/477训练行；最终训练批损失−11.7454；这不是完整训练集NLL或验证性能。47043在训练前因输出标签`formal1000e2000_47043`被日期式路径检查误拒而FAILED/1:0（6秒），原日志保留。本轮按用户确认修正标签，47045已完成原定2000次更新训练；训练后README生成的shell展开提示保留在原stderr，README已按实际报告重写、后续脚本已修正，不重跑训练。47047已完成完整验证NLL比较及基线评价，不改变科学配方。

47013终态由`summary.json`核实：`expected/attempted/completed_cycle_count=1000`，`failed_cycle_count=0`，`not_attempted_count=0`，`preparation_status=completed`。它只覆盖cell 1、单一动作`[1.5,1,0.75,0.5]`、固定7D均值和既有隐态/边界假设；不表示EOL、多动作稳定性或参数重新辨识，也不把长时漂移线性外推为确定失败点。

47026/47030 的 Q–V 误差只读分解见[qv_diagnostic.md](endpoint_rpt200_interval_mean/qv_diagnostic.md)：主导项是末端膝部/中压平台形状错配，不是容量或起点偏置；30 mV 判据保持未通过，未调参、未放宽阈值。

47031 用长跑入口从同一校正 checkpoint 连续执行 3 圈示例动作，3/3 completed、无违规；它验证了长跑模块的重放/断点停止规则，但动作表是示例，不是训练策略，也没有 EOL 结论。

47026/47030 是首次实际跑通“RPT100→RPT200 满充 checkpoint → 显式 eps_s/theta 校正 → RPT200 tail → 0.5C 到 10% SOC → 一圈 MSCC”的链路。47026 interval 完成 100/100 圈和完整 RPT200，RPT200 0.1C Q–V RMSE 31.16 mV；47030 校正后 Q–V 电压 RMSE 31.97 mV、容量相对误差 1.52%，校正颗粒锂合计 +1.162e-3 mol、SEI/裂纹/镀锂/死锂差额 0，tail/准备/MSCC 单圈均 completed 且无违规。两个 RMSE 均略高于 30 mV 开发阈值，故只记为实际完成和诊断，不是 Q–V 逐项通过、终点条件 posterior、参数真值或 EOL。47025/47027–47029 为前置失败尝试，原因和修复保留在[运行说明](endpoint_rpt200_interval_mean/README.md)与Slurm日志中。

## Issue 30 固定检查点与条件 11D 重训

固定检查点对照中，`cell_22` 使用 M/D/H 检查点，`cell_20` 使用 MSCC 仿真检查点。两者以 Joule 实测 Q–V 为参照，约束搜索分别得到 −0.88、−0.57 mAh 的重载误差，仅说明这两个对照存在可行解。旧多 RPT 后验各 10 个样本在包括合成锚点在内的三个检查点均未达标。两个低起始电压算例仅改变放电前满充准备即可增加约 151–174 mAh。八个完整同协议第 0 和第 10 圈对照均出现净容量下降，另一个算例未完成该对照，百圈逐圈趋势仍待测。[固定检查点对照](joule_mj1_issue30_phase1_fixed_ckpt_diagnostics/README.md)

两轮各合并 27 个 M/D/H、96 个 MSCC 训练和验证端点的样本池。R1 有 137,405/147,600 条成功前向，R1+R2 合计 282,202/295,200 条，其中训练 206,546 条、验证 75,656 条。A/B 消融在相同 33 个端点上得到 6/33 对 0/33，后续配方保留吞吐量 `y[1]` 并排除放电容量积分 `y[0]`。[R1 训练报告](joule_mj1_phase2_ablation/model_g_pcv16_vdrop_qf285/training_report.json) · [R1+R2 训练报告](joule_mj1_phase2_ablation/model_i_r1r2_pcv16_vdrop05/training_report.json)

| 验证候选 | 5 mAh 达标 | M/D/H 实测 | MSCC 合成 | 容量绝对误差中位 / 最大 | 电压 RMSE 中位 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [G](joule_mj1_phase2_ablation/val_replay/model_g_pcv16_vdrop_qf285/aggregate_summary.json) | 23/33 | 5/9 | 18/24 | 2.97 / 28.46 mAh | 21.00 mV |
| [I](joule_mj1_phase2_ablation/val_replay/model_i_r1r2_pcv16_vdrop05/aggregate_summary.json) | 23/33 | 4/9 | 19/24 | 3.27 / 18.91 mAh | 9.06 mV |
| [K](joule_mj1_phase2_ablation/val_replay/model_k_r1r2_pcv16_qdom_vdrop15/aggregate_summary.json) | 22/33 | 5/9 | 17/24 | 3.74 / 15.87 mAh | 18.12 mV |

I/K 的 `cell_26` MSCC 合成端点在 RPT300–500 的纯 `draw 0` 中均低估 11.2–18.9 mAh。在四个共有诊断端点上按 16 个种子复算，I 的容量误差样本标准差为 3.22–7.21 mAh，G 为 13.04–15.98 mAh。I 在 `cell_26/RPT500` 的平均有符号偏差仍为 −9.21 mAh（4/16 达标）。原始后验落在联合物理域外的比例偏高，原因待核查。验证回放已执行物理域拒绝采样，多种子结果仅用于归因。[I 多种子回放](joule_mj1_phase2_ablation/diag_i_multiseed/) · [G 多种子回放](joule_mj1_phase2_ablation/diag_g_multiseed/) · [I 训练日志](../../slurm_logs/jmj1_p2_train_ijk-49854_0.err)

对 `cell_26/RPT300/400/500` 原池只读复算，R1 容量误差严格小于 5 mAh 的行数为 1/2/2，R2 为 34/25/36。R2 同时满足归一化容量网格上电压 RMSE ≤15 mV 的行数为 4/3/0。RPT500 的两项观测同时接近的样本仍偏少，15 mV 仅用于描述池覆盖。[R1 样本池](joule_mj1_phase2_pools/pools/mscc/) · [R2 样本池](joule_mj1_phase2_r2_pools/pools/mscc/)

验证门槛为双来源 33/33。Phase 2 留出清单包含 `cell_22/43/66` 的 21 个端点（M/D/H 实测 9，MSCC 合成 12），尚无留出模型回放结果。`cell_22/RPT200` 曾用于 Phase 1 固定检查点对照，留出范围限定于 Phase 2 模型的训练与选模。A–K 均属开发候选。[验证清单](joule_mj1_phase2_ablation/eval_manifests/validation_manifest.json) · [留出清单](joule_mj1_phase2_ablation/eval_manifests/test_manifest.json)

## Issue 30 高精度热加载与百圈验收

### 全电芯联合验收基线

固定预期范围为 81 颗电芯 × 5 个 RPT 的 405 个端点，以及 81 颗 × 4 个相邻区间的 324 个区间。逐例分别检查 **起点 RPT 的 11D 热加载 0.1C 容量 <5 mAh** 和 **用同协议辨识的 7D 前推 100 圈后，终点 RPT 的 0.1C 容量 <5 mAh**。以下是既有产物的只读盘点。

| 现有证据 | 覆盖与缺口 |
| --- | --- |
| [324 区间 MSCC 转换清单](joule_mj1_mscc_capacity_acceptance/mscc_intervals/roster.json) | 81 颗×4 段（`100→200` 至 `400→500`）全部按 `mdh_to_mscc_action` 转换为显式 4D MSCC 动作（M/D/H 来源各 108 段，`exact_waveform_match=false`；按 `sbi_0p1c_real_split` 划分为 development 228 / validation 48 / test 48）；320 段起终点实测 Q–V 齐备，4 段（`cell 67/74/75/78` 的 `100→200`）因缺 `RPT100` 实测 Q–V 标 `unavailable_observation` 保留在 324 分母；`checkpoint_path` 置 `null`，不自动绑定旧名义 M/D/H 检查点。 |
| [观测与旧 11D 全量回放](../11D/closed_loop/metrics.csv) | 405 条记录中 401 条有可用编码 Q–V。旧快照后验均值的 401 次放电均完成，0/401 小于 5 mAh。这一行评价旧有效 11D 回放。 |
| [原生检查点](endpoint_shared_native/native_checkpoint_index.json) | 按 cell/RPT 去重，有状态文件且具备登记满充相位的检查点共 135 个，RPT100/200/300/400/500 分别为 0/36/36/36/27。来源包括名义 M/D/H 和合成 MSCC，需按对应协议配对。 |
| [7D 名义 M/D/H 同区间回放](../7D/interval_posterior/formal_seed7_corrected/summary.json) | 324 个预期区间中 317 个完成、3 个失败、4 个排除。317 个完成区间中，按 5 mAh 重算有 11 个终点达标，起点与终点同时达标为 0 个。已登记 7D 权重适用于名义 M/D/H，MSCC 暂无完整 7D 条件权重。 |

现有[整芯留出仿真恢复诊断](../7D/parameter_identifiability/README.md)显示，容量和 Q–V 对两项 SEI 参数提供了部分恢复信息。重新辨识需按实际协议和可用观测检验额外参数的证据。评估退化模型时先固定达标的 11D 起点与协议。

- [验收入口](../../scripts/joule_mj1_mscc_capacity_acceptance.py) 支持 `--split all` 生成全量 [324 个 MSCC 转换区间](joule_mj1_mscc_capacity_acceptance/mscc_intervals/roster.json)（`run-one` 支持 `--checkpoint-path` 显式指定 MSCC 起点检查点），并从 Phase 2 清单生成 [27 个验证区间](joule_mj1_mscc_capacity_acceptance/validation/roster.json) 与 [18 个留出区间](joule_mj1_mscc_capacity_acceptance/test/roster.json)。单个开发区间以本例热加载误差严格小于 5 mAh 放行，Joule 实测与合成 P2D 终点分组评分。留出仍要求热加载验证 33/33、留出热加载 21/21 和百圈验证 27/27。模型 I 在 `cell_12/RPT200` 的新旧入口得到完全相同的 11D 坐标。[11D 回放核对](joule_mj1_phase2_ablation/api_equivalence_check_model_i/mdh_cell_12_rpt_200.json)
- 诊断 `50045/50046` 的两个模型 I 算例均在第 1 圈触发 2.5 V，先于回到 10% SOC。首次第 0 圈测量还暴露了底层 RPT 状态识别缺陷，故 `50047` 没有产出 101 点分辨率标定。[Joule 诊断](joule_mj1_mscc_capacity_acceptance/diagnostic/mdh_cell_73_rpt_200_300/continuation_summary.json) · [P2D 诊断](joule_mj1_mscc_capacity_acceptance/diagnostic/mscc_cell_5_rpt_200_300/continuation_summary.json)
- 修复后复用 `47423` 的 `cell_8/RPT200` 输入做单圈实算 `50048`，测得第 0、1 圈容量为 3.1252242188、3.1252111310 Ah，各自两次同态测量完全一致。第 0 圈执行名义 0.1C 段，末圈完整 RPT 的同态复测与正式导出容量一致。该作业验证测量路径和跨阶段交接，百圈分辨率标定仍待双来源实算。[容量测量](joule_mj1_mscc_capacity_acceptance/diagnostic/cell_8_one_cycle_47423/capacity_measurement_summary.json) · [终点 RPT](joule_mj1_mscc_capacity_acceptance/diagnostic/cell_8_one_cycle_47423/terminal_nominal_rpt.json)
- 模型 I 仅改用重要性加权，`49990` 完成 16,000 次训练更新，`50037` 的 33 个单核 P2D 回放全部完成，严格小于 5 mAh 为 **4/33**（Joule 2/9，同协议 P2D 2/24）。容量绝对误差中位 8.97 mAh、最大 17.30 mAh。大报告已无损压缩并校验解压内容，单因素训练包装器归档到本次实验目录。常规训练沿用既有 CLI 和相应配置。[训练报告](joule_mj1_phase2_targeted/importance_weighted/training_report.json) · [验证汇总](joule_mj1_phase2_targeted/val_replay/importance_weighted/aggregate_summary.json) · [归档复现入口](joule_mj1_phase2_targeted/importance_weighted/README.md)
- 仅 R2（`50082_1`）和电压分支 dropout 0.15（`50083_2`）均完成数据装载，训练中的验证损失计算在 proposal 校正的后验样条逆采样触发判别式断言，退出码均为 1。两组均未产出权重或验证回放。单核数值对照用有限正斜率构造出 float32 原始判别式 −0.0625、等价稳定表达式 +0.04121，说明舍入抵消能触发该断言。实际失败批次的张量未保存，NaN 和训练发散仍需排查。[R2 traceback](../../slurm_logs/jmj1_p2_target_r2_only-50082_1.err) · [dropout traceback](../../slurm_logs/jmj1_p2_target_v_dropout_015-50083_2.err)
- proposal-CV 的实际 nflows 回归先复现 float32 逆样条异常，再用同一输入和同一参数做局部 float64 重算。非有限结果保留失败，回归核对重复抽样结果和模型参数。定向测试 10 项通过。`50114` 重验旧模型 I 的真实 `draw 0`，11 个坐标与档案逐值一致。该验证覆盖数值路径，原两项完整训练尚待复验。[回归测试](../../tests/test_joule_mj1_endpoint_sbi_phase2.py) · [既有抽样复核](../../slurm_logs/jmj1_legacy_draw_check-50114.out)
- 两锚点 7D 研究（`49992`、`50032`）以 40 为分母，21 个完成百圈，17 个在起点 RPT 放电失败，2 个任务被 SIGKILL 且无样本文件。可用恢复证据为 `cell_8` 三个成对维度，归一化 SNR 最大约 0.00714，五个盲合成真值的诊断恢复均未优于先验众数。`cell_33` 中心点失败，无法构造同态差分。支持维度仍按现有 Track A 与注册先验处理。[试验设计](joule_mj1_mscc_7d_recovery/precheck_design.json) · [固定分母汇总](joule_mj1_mscc_7d_recovery/precheck_summary.json)

对 `cell_73/RPT200` Joule 与 `cell_5/RPT200` 合成 MSCC 的早停，固定检查点、各自 7D、参考和动作，沿用 `50045/50046` 原始纯 `draw 0` 作对照。下表列出实际 0.1C 重载的有符号误差和第一圈 1C 返回状态。新增八次 P2D 作业均为单核。

| 11D 对照 | Joule `cell_73` | 合成 MSCC `cell_5` |
| --- | --- | --- |
| 原始纯 `draw 0` | −1.25 mAh，22.48% SOC 触发 2.5 V | +0.55 mAh，22.03% SOC 触发 2.5 V |
| 仅正极固相扩散设为先验对数中点 −13 | −0.93 mAh，22.48% SOC 截止 | +0.86 mAh，22.02% SOC 截止 |
| 仅负极固相扩散设为先验对数中点 −13 | +27.87 mAh，完成首圈 | +28.77 mAh，完成首圈 |
| 固定负极扩散，按锂量估算调低负极初始化学计量 `theta_n` | +17.11 mAh，完成首圈 | +17.56 mAh，完成首圈 |
| 同一维度按前两次重载结果作一步割线校正 | **+0.072 mAh**，10% SOC 返回时 3.3516 V | **−0.458 mAh**，10% SOC 返回时 3.3492 V |

最后一行的坐标均通过注册联合物理域检查。该对照使用已知起点容量，证实两例存在热加载小于 5 mAh 且完成首圈的解。纯 `draw 0` 验收和百圈演化另行验证。[正极对照](joule_mj1_mscc_capacity_acceptance/diagnostic_ds_p_midpoint/) · [负极对照](joule_mj1_mscc_capacity_acceptance/diagnostic_ds_n_midpoint/) · [初始锂量对照](joule_mj1_mscc_capacity_acceptance/diagnostic_ds_n_inventory/) · [联合可行性](joule_mj1_mscc_capacity_acceptance/diagnostic_ds_n_feasibility/)

### 两例百圈起终点对照

作业 `50117`（Joule `cell_73`, `c10`）与 `50118`（合成 MSCC `cell_5`, `c11`）分别固定上表最后一行的 11D、各自 7D、原生检查点与动作，每个任务一核，两例均完成 100/100 圈及末圈完整名义 RPT。通过 `run_start_only_capacity_measurement=True` 只记录第 0 和第 100 圈的名义 0.1C 容量。终点容量预测落盘后才读取各自参照。

| 对照 | 热加载有符号误差 | Q0 [Ah] | Q100 [Ah] | 参照终点 [Ah] | 仿真净变化 [mAh] | 参照净变化 [mAh] | 终点有符号误差 [mAh] |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [Joule cell_73](joule_mj1_mscc_capacity_acceptance/diagnostic_ds_n_100_cycles/mdh_cell_73_rpt_200_300/endpoint_diagnostic_summary.json) | +0.072 mAh | 3.13150 | 3.12743 | 3.01984 | −4.07 | −79.46 | +107.60 |
| [合成 MSCC cell_5](joule_mj1_mscc_capacity_acceptance/diagnostic_ds_n_100_cycles/mscc_cell_5_rpt_200_300/endpoint_diagnostic_summary.json) | −0.458 mAh | 3.23300 | 3.22298 | 3.18758 | −10.03 | −6.98 | +35.40 |

热加载门槛比较直接放电回放与 RPT200 的参照 0.1C 放电容量，两例均通过。终点门槛比较百圈后 RPT300 的预测 0.1C 放电容量与 RPT300 参照，两例均超限。准备到 10% SOC 后在分叉上测得的 `Q0` 只用于 `Q100 − Q0` 和逐圈容量演化诊断。

两项差值可用于拆解终点误差，即 `Q0 − Q_ref,start_rpt` 和 `(Q100 − Q0) − (Q_ref,end_rpt − Q_ref,start_rpt)`。合成组分别为 +38.45 和 −3.05 mAh，Joule 组为 +32.21 和 +75.39 mAh。第一项是测量基线差，第二项是两段净变化的差，两项仅作诊断。Joule 老化采用 M/D/H 到 MSCC 的改写。两点证明这两个仿真区间的净下降，逐圈单调性和冻结模型的留出验收仍待验证。[Joule 容量测量](joule_mj1_mscc_capacity_acceptance/diagnostic_ds_n_100_cycles/mdh_cell_73_rpt_200_300/capacity_measurement_summary.json) · [合成 MSCC 容量测量](joule_mj1_mscc_capacity_acceptance/diagnostic_ds_n_100_cycles/mscc_cell_5_rpt_200_300/capacity_measurement_summary.json)

### cell_5 的 RPT100→200 同区间回放

已归档的 `candidate_0016` 使用本区间的 7D `draw 0`，按 Joule 名义 M 协议完成 100 圈。RPT100 的预测/实测 0.1C 放电容量为 3.1979266/3.1797759 Ah，误差 **+18.15 mAh**。RPT200 对应 3.1919396/3.1243570 Ah，误差 **+67.58 mAh**。仿真/实测区间容量变化为 −5.99/−55.42 mAh。起点以有效 11D 与显式隐态初始化，当前归档缺少该电芯的 RPT100 原生检查点，因此起点结果记为回放误差。RPT200 的实测端点参与同区间 7D 辨识。此前将这组参数带入下一段的 `50119` 已取消，保留八圈中间记录。[同区间回放](../7D/interval_posterior/formal_seed7_corrected/candidates/cell_5/rpt_100_200/candidate_0016/summary.json) · [7D 候选](../7D/interval_posterior/formal_seed7_corrected/selection/candidate_specs/cell_5_rpt_100_200_draw_0.json)

## 47012只读核查

逐圈检查了全部100个周期JSON、600个带锂账的批次：四个CC SOC事件、4.2V CV的0.175A电流事件及1C返回10%事件，各100次。所有accepted批次的physical_state_valid和boundary accepted为true。模型累计时间递增，返回SOC与0.1最大差约1.03e-14。两次作业stderr均保留SciPy插值RuntimeWarning；没有把无错误退出等同于全域连续时间证明。

| 统计量 | 第64圈 | 第100圈 |
| --- | ---: | ---: |
| 返回放电的单批Li identity差额 [mol] | 2.006314824e-9 | 3.127366960e-9 |
| 整圈Li identity带符号和 [mol] | 1.471787094e-11 | 1.456387386e-11 |
| MSCC充电时间 [s] | 3931.7243 | 3930.4792 |
| 1C返回放电时间 [s] | 2899.8124 | 2896.2066 |

100圈逐圈Li identity和范围为1.456387386e-11至1.508965916e-11 mol，累计+1.478251275e-9 mol。37个单批的绝对差超过2e-9，最大3.127366960e-9；通过依赖圈内有符号抵消，不代表所有单批都小于该阈值。

独立锂池重算包括湿区固体、干池固体、卷芯液相、储液池及机械LAM账：准备后首圈输入总量0.1554155339533425 mol，第100圈末0.15541553247509143 mol，变化-1.478251077e-9 mol。该值与600批whole-cell残差之和一致，与Li identity累计近乎反号；单批两量反号闭合最大差约1.12e-16 mol。相对初始总锂的变化约-9.51e-9。

## RPT200长期算例的非辨识输入

以下已逐项对照[47013实际inputs](47013/inputs.json)及当前合并后的[MSCC配置](../../configs/mscc_simulation.json)、[参数解析模块](../../src/mscc_simulation/config.py)与[通用运行器](../../src/mscc_simulation/arbitrary_rpt_runner.py)核实（原早期内部配置 `joule_mj1_7d_plating_scale_0p00001.json`、`joule_mj1_7d_wetted_domain_pilot.json` 与 `src/degradation/joule_mj1_mscc_inputs.py` 已归并重构）。11D来源仍为cell1/RPT200的等效参数后验，7D为100→200的log10动力学后验均值；表中机理隐态和求解设置不属于这两份后验的辨识坐标。

| 输入 | 实际初始化/设置 | 来源含义 |
| --- | --- | --- |
| 平面/裂纹SEI | 内、外SEI各2.433530288 nm；裂纹面SEI为5e-13 m（0.5 pm） | 原RPT100可行性种子，直接加载；未由本次RPT200的R_f重新反演厚度 |
| 镀锂与死锂 | 镀锂0.1 mol/m³；死锂1e-6 mol/m³ | 显式初态假设，不是测量或后验恢复的浓度 |
| 裂纹几何 | 长2e-8 m、宽1.5e-8 m、密度3.18e15 m⁻² | 配置标注为Li2025 Table 9的M50T参考迁移 |
| 卷芯与外部储液 | 卷芯液体4.16214e-6 m³，Li为0.004994568 mol，EC为0.01890027774 mol；外部体积/Li/EC均为0 | 按1200 mol/m³及名义孔隙体积等设置的初始假设；不是储液量辨识结果 |
| 润湿、干池与机械LAM | 初始accessible/wetted fraction为1；干孔及干区固体增量为0；机械LAM增量锚点为0 | 未从RPT100积分至RPT200；相对账本增量为0不证明电芯历史损失为0 |
| 负极体积函数 | PyBaMM OKane2022 / graphite_volume_change_Ai2020 | 显式本构迁移假设 |
| 镀锂数值尺度 | plating_state_scale_mol_m3=1e-5 | 求解变量尺度，与物理镀锂初值0.1分开，不是实测浓度 |
| 账本容差与EC体积 | Li容差2e-9 mol、体积容差1e-11 m³、EC偏摩尔体积6.667e-5 m³/mol | 数值允许量与迁移常数，不是观测误差估计 |
| 求解器及离散 | IDAKLU；rtol=1e-7、基础atol=1e-12；x_n/x_p=5、x_s=3、r_n/r_p=10；单段模型时长上限48 h | 工厂只复用旧JSON的数值字段，不使用其CasadiSolver标签；既有分量容差适配继续沿用 |

这些是准备过程之前的输入；随后求解得到的SEI、库存、储液量及边界会继续演化，不应把初始0/1假设描述为全程恒定或实测事实。47013检验的是“11D等效参数 + 7D动力学均值 + 显式旧锚点隐态/边界假设 + 指定数值设置”的长期执行，不是RPT200完整机理状态的辨识或历史重建。

## 接受规则与证据边界

MSCC的record策略同时将单批反应Li identity和whole-cell Li残差幅度设为仅记录；非有限值仍拒绝。圈末实际检查前者带符号和，容差2e-9 mol。EC反应、储液池混合、体积、非负状态、物理有效性及命名事件判断仍运行；累计whole-cell变化是诊断，不是另一个已定义接受门。

47012的独立锂账审计覆盖100圈；47013另提供同组输入与动作下1000圈完成证据。历史动力学用于后续循环属于外推假设；尚无多动作长期、EOL或热安全验收，也没有确认单批差额的更深数值/物理根因。历史运行产物不回写。

## 后续运行的诊断输出

现有CLI在每个branch summary下输出`lithium_balance_diagnostics`，分别保留逐圈带符号差额、单批最大绝对值与超过原amount tolerance的批数，以及全池残差的signed累计/绝对和。不同fork分开统计；真实账本字段缺失或非有限时标partial，全无诊断标unavailable/null；合并CC/CV的非账本步记录不重复计数。该汇总不改变接受规则，也不回写上述历史作业文件。

## 历史探索清理记录

1. **早期批清理（`47032`、`47035–47037`、`47039/47041` 权重）**：共 51 文件、13,067,665 B，摘要保留于本索引；`endpoint_sbi_smoke_47032/`、`endpoint_sbi_train_{smoke_47035,registered_47036,diagnostic_47037}/` 及 `47039/47041` `estimator.pt` 移除。
2. **2026-11-16 收尾清理**：经依赖审计后移除其余单芯探索与 pre-fix 目录（`47011`、`47031`、`endpoint_sbi_prior_200_47033`、`endpoint_sbi_train_fixed_47039`、`endpoint_sbi_prior_1000_47040`、`endpoint_sbi_train_budget5000_47041`、`endpoint_sbi_train_formal1000_47042`、`endpoint_sbi_evaluation`、`endpoint_sbi_prior_200_47071`、`endpoint_sbi_generalization_200`、`endpoint_rpt200_endpoint_draw0_47048`、`endpoint_condition_schema.json`、`endpoint_inventory.json`、`endpoint_shared_prior_1000`、`endpoint_handoff_diagnostic*`、`model/11D/endpoint_sbi_epochs_*_47042/47045` 以及被深化系列替代的 6 组旧端点权重 `model/11D/endpoint_sbi_shared_cross_cell_12cell` / `endpoint_sbi_shared_ablation_*`），以及 `endpoint_sbi_deepened/` 下 `206+206` 个淘汰中间目录和 `<47400` 过期 `slurm_logs/`；**保留**活跃依赖 `endpoint_rpt200_interval_mean/`、`47012/47013/47423`、`endpoint_shared_native`、`endpoint_shared_prior_1000_spatial_product`、`47593`、`47605`、`47606`、`47609/47610`、`47650/47651`、`stage1b_svd2_w_n015_d01`、`stage3_emb_full_n150_seed*_cell_*` 与 21 组 `p2d_replay/`（原跟踪小文件与已清理旧权重可从 Git 历史追溯）。
3. **2026-11-18 MSCC 与脚本冗余清理**：进一步移除开发期失败/被取代结果目录 9 个（`closed_loop_cell8_rpt200_400/`、`adjacent_rpt_mscc_cell8_default_verify/`、`mscc_7d_precheck_40/`、`endpoint_sbi_shared_cross_cell_12cell/`、`endpoint_sbi_shared_ablation_noise_floor_188d/`、`endpoint_sbi_shared_ablation_svd_rank5/`、`endpoint_sbi_shared_ablation_svd_rank5_ft_cell_{22,43,66}/`）及 `endpoint_sbi_deepened/p2d_replay/` 下 12 组淘汰基准对照子目录（`zeroshot_47605_svd5_cell_*`、`ft_47605_n150_seed0_cell_*`、`fs_es_n150_seed0_cell_*`），并移除 3 个已退役脚本/Slurm 模板（`scripts/joule_mj1_endpoint_sbi_train.py`、`slurm/joule_mj1_endpoint_sbi_train.sbatch`、`slurm/joule_mj1_endpoint_posterior_replay_stage4a.sbatch`）；保留 `closed_loop_cell8_rpt200_400_pm50/`、`closed_loop_cell20_*`、`mscc_7d_precheck_40_{100c,verified}/`、9 组优胜 `p2d_replay/` 与其余全部活跃证据及脚本。

## 早期单芯后验评价摘要（已清理归档）

原 `47047` 使用冻结配对行、CPU 推理及固定诊断 seed 计算：

| 模型 | 完整train NLL | 完整validation NLL | validation打乱Q–V基线 | 原始flow的作者box / 注册box / 物理域比例 |
| --- | ---: | ---: | ---: | --- |
| 5000次更新（47042） | -11.9678 | 19.6997 | 59.9864 | 90.8% / 90.4% / 87.2% |
| 2000次更新（47045） | -6.2539 | 13.5511 | 35.7517 | 90.3% / 89.5% / 84.0% |

prior-only NLL 为 6.25136（SE ≈ 0.06594），两个单芯 200D flow 均劣于先验基线，仅作修复前记录，详见上表。

## 独立泛化测试与共享跨cell开发

历史独立性审计确认旧 47033 是 47040 精确前缀，不可作独立 test。47056 在抽样前因 helper 缺失 FAILED（8秒），恢复必要 helper 并回归后实际 dry-run 通过；没有候选被重试。

| 作业/交付物 | 已核实结果 | 入口 / 状态 |
| --- | --- | --- |
| 47071 新独立test数据 | COMPLETED/0:0，20:59；prior seed1，200固定尝试，104成功/96 forward_failed，mapping/config错误0；全部坐标与旧1000尝试交集0 | `endpoint_sbi_prior_200_47071/`（已清理） |
| 47077 冻结模型独立test | COMPLETED/0:0，12秒；全部104成功行NLL 15.0231，shuffle 47.3293，prior-only 6.25136；source/Q0 flags不升级；未训练/选模 | `endpoint_sbi_generalization_200/`（已清理） |
| checkpoint可用性盘点 | 1标准bundle、32旧cell1 candidate-specific同相位state；旧prior角色/pre-remap格式不直接消费，未load legacy pickle | `endpoint_inventory.json`（已清理） |
| 47075标准native状态轴检查 | CPUcompute只读加载7秒，152 differential/29 algebraic/181 total；19 equation变量均可物理还原且finite；boundary16/handoff11有冗余，不是27自由参数；无构建/DAE/积分 | `endpoint_condition_schema.json`（已清理） |

独立test池内93/11仅保留原单endpoint数据格式，全部104成功行用于test，不得collect进训练或重新选模；失败96仍计200分母。成功NLL受solver选择条件化，prior-only未建模该选择，差值仅描述；结果未证明跨cell或真实参数正确。

用户已确认共享完整原生条件、仅训练cell等权缩放、同RPT200跨cell、6/3/3组别与每endpoint1000次（共12000）及2000更新。具体名单/源7D actual draw0见[共享配置](../../configs/joule_mj1_endpoint_sbi_shared.json)；修复后12×1000数据池与47593共享模型实际训练/评估结论见下节。

## 共享source、初始化修复与24次诊断

| 交付物/运行 | 已核实结果 | 入口 / 状态 |
| --- | --- | --- |
| 47078 + 47105，12个原生source | 每cell本身的RPT100 11D summary mean、100→200实际7D draw0；100 M与完整RPT200均完成，保留同相位满充bundle | [source索引](endpoint_shared_native/native_checkpoint_index.json)、[说明](endpoint_shared_native/README.md) |
| 原12000批次（pre-fix） | 4池各1000尝试，共3840成功/160失败；确认 handoff 顺序错误后仅作诊断，不训练 | `endpoint_shared_prior_1000/`（已清理） |
| 47180，修复后12×2诊断 | 24 started/terminal：10接受、13两事件完成后boundary rejected、1 CC一致态solver failed | `endpoint_handoff_diagnostic/`（已清理） |
| 47442，结构化12×2复跑 | 新目录复现：10完成/13 `reaction_lithium_amount_balance_failed`/1 consistent-state失败；已定位为PyBaMM固相平均之积协方差漂移 | `endpoint_handoff_diagnostic_structured/`（已清理） |
| 47541 / 47565 / 47566 / 47570，空间积12×1000池 | 固相积分修复后全量12×1000固定尝试：11,630完成 / 370前向失败 / 0映射或配置错误；含3起原生SIGSEGV断点恢复 | [12池说明](endpoint_shared_prior_1000_spatial_product/README.md) |
| 47593，共享388D→11D训练与评估 | COMPLETED/0:0（00:03:20，c4）；2000 updates；train NLL 1.4944，val 66.8873，test 49.7800，prior 6.0572；仅描述性跨cell基线 | `endpoint_sbi_shared_cross_cell_12cell/`（已于 2026-11-18 清理）、旧权重已由 SVD-2 替代（见[model/README](../../model/README.md)） |
| 47605，188D噪声屏蔽 / SVD秩5 / 150样本微调消融 | COMPLETED/0:0（00:04:53，c1，CUDA）；`noise_floor_188d` val 23.6016 / test 27.2817；`svd_rank5` val 12.1337 / test 13.4604；在 `cell 22/43/66` 上以 150 条目标电芯前向微调（80步）将 held-out NLL 分别降至 `2.2361 / 2.5221 / 2.4877`（`parameter_truth_available=false`、`scientific_acceptance=false`、`verdict_emitted=false`） | `endpoint_sbi_shared_ablation_*` 与旧消融 `sbatch`（已清理归档；[47605日志](../../slurm_logs/endpoint_sbi_ablation-47605.out)） |
| 47606，40×5 圈 MSCC 7D 可辨识性预检 | COMPLETED/0:0（01:53:41，c4）；`39/40` 完成（`1` 例 `cell 33` `RPT tail` `IDA_ERR_FAIL`）；`early_cv=0/39`、`condition_number=6.72e11`、`max\|offdiag r\|=0.8472`；SEI SNR `0.819 / 0.269`，`positive_lam_rate=0`（`sensitivity_ruler_only=true`、`parameter_truth_available=false`、`verdict_emitted=false`） | `mscc_7d_precheck_40/`（已由 `mscc_7d_precheck_40_verified/` 替代并于 2026-11-18 清理）、[47606日志](../../slurm_logs/mj1_mscc_7d_precheck-47606.out)、原单作业脚本已被[数组sbatch](../../slurm/joule_mj1_mscc_7d_precheck_array.sbatch)替代 |
| 47609_[0-39] + 47610，40×100 圈单核并行 MSCC 7D 预检 | COMPLETED/0:0（单核数组 `00:00:09`–`00:33:26`，汇总 `00:00:07` @ `c4`）；`39/40` 完成（同样仅 `idx=31` `cell 33` `RPT tail` 失败）；`early_cv=0/39`、`condition_number=2.59e12`、`max\|offdiag r\|=0.8957`（`plating`–`negative_lam`）；`sei_lithium_diffusivity` SNR 升 `5.75×` 至 `1.5450`（`post/prior std=0.5575`），`inner_outer_sei_partial_molar_volume` `0.9779`，其余 5 维仍先验主导（`SNR <= 0.036`、`positive_lam_rate=0`） | [100c摘要](mscc_7d_precheck_40_100c/precheck_summary.json)、[100c样本](mscc_7d_precheck_40_100c/precheck_samples.json)、[47610日志](../../slurm_logs/mj1_mscc_7d_precheck_agg-47610.out)、[数组sbatch](../../slurm/joule_mj1_mscc_7d_precheck_array.sbatch) |
| 47650_[0-31] + 47651，Track A `cell_8` 32 粒子 100 圈实景 P2D 锚点同化 | COMPLETED/0:0（单核数组 `18:41`–`33:20`，汇总 `00:10`）；`32/32` 完成、0 失败；仅循环可观测量驱动似然（`ESS=18.464`、`did_resample=false`），SEI 两维 `post/prior std` 降至 `0.7285 / 0.6083`（`90% CI` 覆盖 `47423` 目标 `z=-0.811 / +0.961`），5 弱维严格未收缩（`0.9768–1.0106`），Twin `SOH=89.167%±0.269%` | [track_a_summary](track_a_cell8_200_300_p2d_anchor/track_a_summary.json)、[track_a_checkpoint](track_a_cell8_200_300_p2d_anchor/track_a_checkpoint.json)、[target_observation](track_a_cell8_200_300_p2d_anchor/target_observation.json)、[汇总日志](../../slurm_logs/mj1_mscc_track_a_agg-47651.out) |
| 47683–47699 + 47711，11D 端点白化 SVD 秩-2 / Embedding 自适应深化与真实 `0.1C` P2D 回放 | 全组 COMPLETED/0:0；纯验证集冻结最优 zero-shot 模型 `stage1b_svd2_w_n015_d01` 将 `val/test NLL` 降至 `1.4365 / 1.5232`；独立测试集（`cell 22/43/66`）`N=150` `embedding_only` 将 NLL 降至 `1.3306±0.0479`（3 种子×3 芯）；`0.1C RPT200` 真实 P2D 回放 `21/21` 全完成，电压均值 RMSE 由 `68.38 mV` 降至 `35.54 mV`（zero-shot）/ `33.15 mV`（`emb_full N=150`） | [stage1b评价](endpoint_sbi_deepened/stage1b_svd2_w_n015_d01/evaluation_report.json)、[emb_full_c22](endpoint_sbi_deepened/stage3_emb_full_n150_seed0_cell_22/finetune_report.json)、[zeroshot_c22回放](endpoint_sbi_deepened/p2d_replay/zeroshot_deep_cell_22/replay_summary.json)、[s3日志](../../slurm_logs/endpoint_sbi_s3-47695_0.out) |

修复顺序为accepted handoff→eps_s/theta颗粒投影→一次DAE一致化，随后使用target identity handoff。旧cell1 source也不是完整identity，因此47030/47031、47033/47040、47042/47045、47047/47048及47071/47077只描述修复前endpoint路径，不能迁作修复后的物理适配或泛化证据。47012/47013使用独立的旧快照初始化路径，其长期执行证据保留既有范围。

47180接受点为cell8/33/47/22/43各2，whole-cell Li残差最大绝对值6.95756e-11 mol。随后于 `47442`（`endpoint_handoff_diagnostic_structured/`，已清理）启用结构化失败账本在同一12×2先验采样上复跑：全部13个`cycle_boundary_rejected`均唯一报告`reaction_lithium_amount_balance_failed`（`rxn_res` `1.471e-08`–`1.177e-07 mol` > `2e-09 mol`，EC/混合残差均为`~1e-18 mol`/0）；经12个checkpoint空间极差对照及`cell 77 cand 0`实算核验，残差精确等于PyBaMM `"Total lithium in negative electrode [mol]"`（$V_n\langle\varepsilon_{s,n}\rangle\langle c_{s,n}\rangle$）漏记的$\Delta(V_n(\langle\varepsilon_{s,n}c_{s,n}\rangle-\langle\varepsilon_{s,n}\rangle\langle c_{s,n}\rangle))$协方差漂移（`+5.015175064e-08 mol`，扣减后余量`-1.479e-16 mol`）。`cell 60 cand 0`属极端先验抽样（`theta_n_init=0.869366`、`D_s_p=3.319e-16`）在`cc_00`的CasADi一致态初始化失败（`0.0668939 > 1e-06`）。

47180/47442的5个小池和7个`.progress`诊断均已总结并清理；在`ef8e7c4`采用精确空间积$\langle\varepsilon_{s,n}c_{s,n}\rangle$及作用域化`corrected_spatial_averages`后，于独立新目录[endpoint_shared_prior_1000_spatial_product](endpoint_shared_prior_1000_spatial_product/README.md)完成全量12×1000生产与`47593`共享训练。

## 任意相邻RPT热加载MSCC真实仿真验证（47423）

[47423](47423/continuation_summary.json) 由通用相邻 RPT 入口（[arbitrary_rpt_runner.py](../../src/mscc_simulation/arbitrary_rpt_runner.py)、[CLI](../../scripts/joule_mj1_adjacent_rpt_mscc.py)、[sbatch](../../slurm/joule_mj1_adjacent_rpt_mscc.sbatch)；原 `src/degradation/joule_mj1_adjacent_rpt_mscc.py` 已模块化迁移）在 `CPUcompute` 节点 `c4` 执行（22:33，ExitCode 0:0），验证了“任意 `(cell_id, start_rpt, end_rpt)` + 动作调度”从原生终点热加载续接的完整真实数值链路：

- 输入与初始化：加载 [cell8 RPT200 checkpoint](endpoint_shared_native/cell_8/interval/endpoint_full_charge/endpoint_checkpoint.json)（保留 `L_SEI,ref=4.867060575855003e-09 m`），采用 `cell_8` RPT200 11D 闭环物理参数、`results/7D/interval_posterior/formal_seed7_corrected` 查询行 `29`（`DMMHD`、`M`、`development`）经 [model/7D](../../model/7D/joule_mj1_7d_interval_model_corrected/artifact.json) 实时采样 1000 次（seed 1106）所得 7D 后验均值（标注 `posterior_mean_role="diagnostic_summary_only"`、`parameter_truth_available=false`、`verdict_emitted=false`）。先执行 accepted handoff→颗粒投影→一次 DAE 一致化，再完成 [RPT200 tail](47423/rpt200_tail.json)（`anchor_discharge_capacity_ah=3.147211 Ah`，编码 Q–V RMSE `0.012673`）与 `0.5C` 至 `10%` SOC 准备。注：[47423/inputs.json](47423/inputs.json) 沿用了 `base_cfg["solver"]` 原始字段 `"kind": "CasadiSolver"`，而实际执行代码（现 [arbitrary_rpt_runner.py](../../src/mscc_simulation/arbitrary_rpt_runner.py)）以 `rtol`/`atol`/`var_pts`/`max_step_duration` 构造并运行 `pybamm.IDAKLUSolver`（历史产物保持只读不覆盖，代码记录已在后续版本改为明确写实 `"kind": "IDAKLUSolver"` 并保留 `configured_base_solver`）。
- 100 圈 MSCC 与终点诊断：连续执行 100 圈 `[1.5, 1.0, 0.75, 0.5]`，100/100 `completed`、0 失败、0 非有限值；SOC 零点保持 `3.147211 Ah`，`model_time_s` 单调递增至 `844278.29 s`，`boundary_accessible_fraction` 由 `0.979705` 降至 `0.977794`，100 圈合计 `mechanical_lam_increment_mol = 1.6590e-08 mol`（累计总增至 `1.7116e-08 mol`），600 个分段全池锂残差最大绝对值 `2.7121e-09 mol`、100 圈带符号和 `−1.3720e-09 mol`。随后在 [endpoint_0p1c_diagnostic.json](47423/endpoint_0p1c_diagnostic.json) 完成 0.1C 满充+满放诊断，实测模拟放电容量 `3.120205 Ah`（`nominal_soh=0.891487`，`soh_vs_anchor=0.991419`，`post_0p1c` 可访问比例 `0.977465`），与真实 `cell_8/rpt_300`（`observed_end_capacity_ah=3.092233 Ah`）编码 Q–V RMSE 为 `0.011641`；因仿真采用合成 MSCC 动作而非真实 `M` 协议，`source_matched=false`，仅作跨协议参考诊断。

## 空间积修复后 12×1000 先验池与共享 388D 训练（47541–47593）

在固相空间积 $\langle\varepsilon_{s,n}c_{s,n}\rangle$ 与作用域化 `corrected_spatial_averages` 修复（`ef8e7c4`）及未放松 `amount_tolerance_mol = 2e-09 mol` 条件下，独立生产 [12 池先验数据集](endpoint_shared_prior_1000_spatial_product/README.md) 并完成共享模型 `47593`（该批 `endpoint_sbi_shared_cross_cell_12cell/` 与 `47605` 报告目录及旧权重已由深化系列取代，分别于 `2026-11-16` / `2026-11-18` 清理，当前发布清单与微调/使用说明见[model/README](../../model/README.md)）：

- **12×1000 先验池**：Slurm 数组 `47541` 直接完成 `9/12`；`cell_22`（`47541_9`，`11:0` @ `cid=859`）、`cell_12`（`47541_6`，`11:0` @ `cid=529`）、`cell_21`（`47541_1`，`11:0` @ `cid=667`）均由原生 SUNDIALS `SIGSEGV`（无 `failure_report.json`）触发，经 `--recover-crashed-progress` 将尾部单条 `candidate_started` 闭环记为 `forward_failed`（不重抽、不替换）后由 `47565_9`（`00:13:48`）、`47566_6`（`02:47:09`）与 `47570_1`（`05:06:20`）`COMPLETED/0:0`。总计 `12,000` 次固定尝试，完成 `11,630`（`96.92%`）、`forward_failed 370`、`state_mapping_failed 0`、`configuration_error 0`、无残留 `.progress`，已检样本 `effective_wetted_fraction == 1.0`；旧 pre-fix 目录 `endpoint_shared_prior_1000/` 已清理。
  - 按组统计：训练集 `6` 池（cells `8, 21, 33, 47, 60, 77`）`5,823 / 6,000`；验证集 `3` 池（`12, 38, 73`）`2,892 / 3,000`；测试集 `3` 池（`22, 43, 66`）`2,915 / 3,000`。
- **共享 388D→11D 训练与分组评估（`47593`）**：修复共享流水线 3 处发布前缺陷（`load_query_provenance` `source_qv_path` 关键字、`_SingleBatchLoader`、`prepare_shared_inputs` 的 `cell_groups` 键；前置失败作业 `47581`/`47586`/`47589` 均未发布部分输出）后，`47593` 于 `c4` `COMPLETED/0:0`（`00:03:20`）。`200D Q–V + 训练cell等权标准化 188D`，精确 `2000` 次 Adam 更新（`batch_size=256`，`seed=0`，CPU，`first_update_loss=8.653481` → `last_update_loss=1.541270`）。
  - 冻结模型成对 NLL：`train`（`5,823`）均值 `1.4944`（打乱基线 `50.8452`）；`validation`（`2,892`）均值 `66.8873`（打乱 `68.7391`；`cell_12: 71.8196`, `cell_38: 52.5651`, `cell_73: 75.8180`）；`test`（`2,915`）均值 `49.7800`（打乱 `57.8838`；`cell_22: 39.5604`, `cell_43: 68.0556`, `cell_66: 41.8056`）；`prior_only_baseline` `6.0572`（`SE=0.0741`，`154/1000` 联合物理域）。
  - 验证/测试 query 原始 flow 采样（每电芯 `1000` 次、`finite=1.0`）联合域命中比例：validation（`cell_12: 0.869`, `cell_38: 0.571`, `cell_73: 0.489`），test（`cell_22: 0.750`, `cell_43: 0.884`, `cell_66: 0.868`）。
  - 边界与结论：6 颗训练电芯上显著收敛且在 `validation`/`test` 整体低于条件打乱基线，但未见电芯 NLL 显著劣于训练电芯及无选择条件化的先验基线，`parameter_truth_available=false`、`scientific_acceptance=false`、`verdict_emitted=false`。

## 47605 缩放噪声屏蔽、SVD 秩-5 与目标电芯轻量微调消融

针对 `47593` 的两项数值定位（6 颗训练电芯上 6 个近常量条件列 `std ≈ 5.3e-14..2.3e-13` 未被精确相等过滤，导致留出集出现 `|z|=25.162` 放大；且 `6×186` 缩放条件矩阵精确秩 5），在固定同一 `12×1000` 空间积先验池、不改动 `47593` 工件的前提下，[47605](../../slurm_logs/endpoint_sbi_ablation-47605.out) 在 `GPUcompute` 节点 `c1` 完成三组独立发布消融（`COMPLETED/0:0`，`00:04:53`，`CUDA`）：

| 运行 | 条件维度 / 处理 | `train` NLL | `validation` NLL (打乱基线) | `test` NLL (打乱基线) | 备注 |
| --- | --- | ---: | ---: | ---: | --- |
| `47593` 基线 | 188D（`const=2`, 精确相等） | `1.4944` | `66.8873` (`68.7391`) | `49.7800` (`57.8838`) | `endpoint_sbi_shared_cross_cell_12cell/`（已于 2026-11-18 清理） |
| `47605` 噪声阈值 | 188D（`const=2, near_const=6`, `std<=1e-10`） | `1.5659` | `23.6016` (`39.7964`) | `27.2817` (`40.1739`) | `endpoint_sbi_shared_ablation_noise_floor_188d/`（已于 2026-11-18 清理） |
| `47605` SVD 秩-5 | 5D（`near_const=6` + 训练 SVD 投影 `rank=5`） | `1.3802` | `12.1337` (`35.0082`) | `13.4604` (`34.8589`) | `endpoint_sbi_shared_ablation_svd_rank5/`（已于 2026-11-18 清理） |

注：上述 `prior_only_baseline` 均为 `6.0572`（`5,823/2,892/2,915` 样本，未条件化求解器选择）。在 `svd_rank5` 基础上对 3 颗未见测试电芯各取互斥前 `150` 条合成前向样本微调 `80` 步（`lr=1e-4`、`weight_anchor=1e-3`、`batch_size=32`），并在同电芯剩余互斥样本上评估（原 `endpoint_sbi_shared_ablation_svd_rank5_ft_cell_{22,43,66}/` 目录已于 2026-11-18 清理）：

- `cell_22`（`150` adapt / `814` eval）：pairwise NLL `20.5298 → 2.2361`（打乱基线 `38.2394`），raw 联合物理域 `0.110 → 0.916`；
- `cell_43`（`150` adapt / `818` eval）：pairwise NLL `6.8973 → 2.5221`（打乱基线 `41.6328`），raw 联合物理域 `0.770 → 0.913`；
- `cell_66`（`150` adapt / `833` eval）：pairwise NLL `12.7538 → 2.4877`（打乱基线 `38.3879`），raw 联合物理域 `0.894 → 0.869`。

以上微调与消融评估基于 `Joule-adapted` 合成目标电芯前向分集，`parameter_truth_available=false`、`scientific_acceptance=false`、`verdict_emitted=false`，不代表真实电芯实测曲线误差或物理真值恢复。

## 47606 40 样本 × 5 圈 MSCC 7D 可辨识性预检

在 `CPUcompute` 节点 `c4` 完成 40 样本 × 5 圈零 oracle P2D 预检（[47606输出](../../slurm_logs/mj1_mscc_7d_precheck-47606.out)、[47606错误日志](../../slurm_logs/mj1_mscc_7d_precheck-47606.err)，`COMPLETED/0:0`，`01:53:41`，`seed=2026`，仅使用 `development` 芯 `[1, 8, 21, 33, 47, 60, 77]` 的 RPT200 原生端点，`parameter_truth_available=false`、`verdict_emitted=false`、`sensitivity_ruler_only=true`）：

- **完成率与异常定位**：`39/40` 完成（`completion_rate=0.975`），`early_cv_triggered=0/39`；唯一异常为样本 `31`（`cell 33`, `RPT200`, `low_conservative` `[0.647, 0.633, 0.551, 0.513]`，`theta_log10=[-17.934, -4.236, -6.804, -9.799, -14.540, -9.651, -23.936]`）在 MSCC 开始前于 `RPT tail preparation` 阶段触发 `IDASolve at t0: IDA_ERR_FAIL (flag: -3)`（`t=0, h=1.269e-10`），未产生有效观测量（未补抽或替换）。
- **14D 外部可观测量 Fisher 灵敏度与共线性**（均以中心有限差分构建雅可比，按 `DEFAULT_OBS_NOISE_SCALES` 归一化）：
  - `inner_outer_sei_partial_molar_volume`：`fisher_diag=0.6705`，`SNR=0.8189`，`cr_bound_prior_ratio=2.6158`，`post/prior std=0.7738`；
  - `sei_lithium_diffusivity`：`fisher_diag=0.0721`，`SNR=0.2686`，`cr_bound_prior_ratio=6.4006`，`post/prior std=0.9659`；
  - `plating_rate_constant`：`fisher_diag=4.731e-4`，`SNR=0.0218`，`post/prior std=0.9998`；
  - `dead_lithium_decay_constant`：`fisher_diag=1.150e-6`，`SNR=0.00107`，`post/prior std≈1.0`；
  - `negative_lam_rate` / `negative_cracking_rate_factor`：`fisher_diag=5.380e-8 / 4.331e-8`，`SNR=2.319e-4 / 2.081e-4`，`post/prior std≈1.0`，两者 Fisher 相关性达 `-0.8472`（`max_abs_offdiag_collinearity=0.8472`）；
  - `positive_lam_rate`：`fisher_diag=0.0`、`SNR=0.0`、`post/prior std=1.0`，`anchor`/`fd_plus`（`+0.5` 归一化分位、`log10=-16.3742`）/`fd_minus`（`-0.175`、`log10=-17.9289`）14D 输出精确一致；1 圈探针核实 `cell 1 RPT200` 上正极表面切向应力最大仅 `+5.149e4 Pa`（远低于 `3.75e8 Pa` 临界应力），导致 `Positive electrode active material volume fraction change [s-1]` 极小（anchor 下低至 `-2.497e-26 s-1`），在 `fd_plus` 与 anchor 间 `eps_s_p` 差值为 `0.0`。
  - 7×7 Fisher 矩阵特征值 `[-6.672e-24, 6.940e-10, 1.312e-8, 1.116e-6, 2.662e-4, 7.132e-2, 0.6716]`，条件数 `6.716e11`。5 圈尺度下 `early_cv_fraction` 与等温 298.15 K `max_temperature_k` 雅可比行全为 `0`，各完成样本 `capacity_fade_ah`（`start - end`）在 `[-0.04319, +0.02348] Ah` 间主要由不同电芯起点差异主导。依据契约 §5.2，当前不放行盲目放大 Track B 规模。

## 47609_[0-39] + 47610 40 样本 × 100 圈单核并行对照预检

以完全相同的 40 组 `seed=2026` 样本设计（[precheck_design](mscc_7d_precheck_40_100c/precheck_design.json)）将循环窗扩展至真实 RPT 区间尺度（`cycles_per_run=100`），通过 40 路 `cpus-per-task=1` Slurm 数组 `47609_[0-39]`（单任务实测耗时 `00:00:09`–`00:33:26`）+ 依赖汇总 `47610`（`00:00:07` @ `c4`）全量完成：

- **完成率与制度表现**：与 5 圈一致，`39/40` 完成（同样仅 `idx=31` `cell 33` 在 `RPT tail` 触发准备失败，其余 39 个通过准备期的电芯全部完成 100/100 圈 + 0.1C 终点诊断）；全部 4 种 MSCC 制度（含 `aggressive_upper`、`front_loaded_fast`）在 100 圈内均未触发提前 4.2 V 转 CV（`early_cv_triggered=0/39`）。
- **5 圈 → 100 圈 7D Fisher 敏感度演进**（均 `central_fd`，[100c摘要](mscc_7d_precheck_40_100c/precheck_summary.json)）：
  - `sei_lithium_diffusivity`：`SNR` 由 `0.2686 → 1.5450`（**`5.75×`**），`post/prior std` 由 `0.9659 → 0.5575`，`cr_bound/prior` 由 `6.4006 → 3.0626`；
  - `inner_outer_sei_partial_molar_volume`：`SNR` `0.8189 → 0.9779`（`1.19×`），`post/prior std` `0.7738 → 0.7334`；
  - 5 个非 SEI 弱退化维仍 >99.95% 先验主导：`plating_rate_constant` `SNR=0.03599`（`post/prior=0.99953`）、`dead_lithium_decay_constant` `0.00351`、`negative_lam_rate` `0.00244`（`10.53×`）、`negative_cracking_rate_factor` `0.000546`（`2.62×`）、`positive_lam_rate` 仍精确为 `0.0`；
  - 特征值 `[2.999e-23, 5.458e-8, 2.429e-7, 1.119e-5, 7.920e-4, 0.7548, 2.5891]`，条件数 `2.589e12`，最大非对角共线性转为 `plating_rate_constant`–`negative_lam_rate` 的 `+0.8957`（另 `sei_lithium_diffusivity`–`negative_lam_rate` 为 `+0.7419`）。
- **门控结论**：即使在完整 100 圈 RPT 长度与外部 0.1C 诊断下，25 °C MSCC 外部观测对 5 个非 SEI 退化维仍不具备独立可辨识性，依据契约 §5.2 继续冻结全局 Track B 7D 训练集放大。

## 47650 / 47651 Track A `cell_8` RPT200→300 实景 P2D 锚点 SEI 2D 同化

以 [47423](47423/continuation_summary.json)（`cell_8`, `RPT200→300`, `action=[1.5, 1.0, 0.75, 0.5]`, `cycles=100`, 终点 `0.1C` 容量 `3.120205 Ah` / `nominal_soh=0.891487`）为零 oracle 实景 P2D 锚点，运行单核 32 粒子 Slurm 数组 `47650_[0-31]`（`18:41`–`33:20`, `ExitCode 0:0`）及聚合 `47651`（`00:10`, `c4`, [agg stdout](../../slurm_logs/mj1_mscc_track_a_agg-47651.out)），结果见 [track_a_summary.json](track_a_cell8_200_300_p2d_anchor/track_a_summary.json)、[track_a_checkpoint.json](track_a_cell8_200_300_p2d_anchor/track_a_checkpoint.json) 与 [track_a_particles.json](track_a_cell8_200_300_p2d_anchor/track_a_particles.json)：

- **SEI 2D 收缩与覆盖**：`32/32` 粒子全部完成（`failed_particles=0`、`status="updated"`、`observation_source="real_p2d_anchor"`、`ess=18.4640`、`did_resample=false`、`noise_scales_version="uncalibrated_fisher_ruler_fallback"`、`noise_calibrated_from_hardware=false`）。对比先验均值±标准差：`sei_lithium_diffusivity` 由 `-18.3361 ± 0.6232` 收窄至 `-18.3865 ± 0.4540`（`post/prior=0.7285`, `90% CI=[-19.1345, -17.6123]`，对照 `47423` 目标 `-18.0183` 得 `z=-0.811`）；`inner_outer_sei_partial_molar_volume` 由 `-4.2420 ± 0.1237` 收窄至 `-4.3304 ± 0.0753`（`post/prior=0.6083`, `90% CI=[-4.4564, -4.2032]`，对照 `-4.4027` 得 `z=+0.961`）。
- **弱维保真与反事实核查**：5 个先验主导弱维 `posterior_prior_std_ratio` 保持 `[0.9969, 0.9768, 1.0032, 1.0106, 0.9916]`（`weak_dimensions_contracted=false`）。同批粒子关闭 `end_qv_mask=False` 仅保留循环观测的内存反事实更新给出 `ess=18.4671`、`ratio[0:2]=[0.7286, 0.6083]`，证实高权重粒子（如 `idx=18/9/10`, `w≈0.072–0.078`, `chg_t=3953–3964s`, `cv_frac=0.150–0.152`）主要由循环特征对准目标锚点（`chg_t=3957.07s`, `cv_frac=0.1509`）。`twin_update` 同步更新为 `soh=89.1674 ± 0.2693%`（`rpt_count=1`、`ess=152.2248`、`residual_source_counts={"real_p2d_anchor": 1}`），仍标 `parameter_truth_available=false`、`verdict_emitted=false`。

## 47683–47699 / 47711 11D 端点白化 SVD 秩-2、Embedding 微调与真实 `0.1C` P2D 回放

在严守“仅依据 `validation=[12, 38, 73]` 选模与定配方、最后一次性于独立 `test=[22, 43, 66]` 与真实 P2D 评估”流程下，依托白化条件 SVD（`whiten=true`）、训练条件微扰（`condition_noise_std`/`dropout`）、Cosine LR、早停与仅微调 `_embedding_net`（`34,240` 可训参数）完成五阶段实验（权重存于 [model/11D/endpoint_sbi_deepened/](../../model/11D/endpoint_sbi_deepened/)）：

1. **Stage-1/1b（`47683_[0-2]`、`47686_[0-2]`, `GPUcompute`, `15` 组基模型）**：几何核查显示 `47605_svd5` 在验证集第 5 个奇异模态存在高达 `+6.573σ` 的跨电芯外推。白化 SVD 秩-2 配合条件微扰最优冻结模型 [stage1b_svd2_w_n015_d01](endpoint_sbi_deepened/stage1b_svd2_w_n015_d01/evaluation_report.json)（`rank=2, whiten=true, noise=0.15, dropout=0.1`）在训练/验证集取得 `train=0.9888`、`validation=1.4365`（打乱 `47.3317`）；解冻盲测 `test=[22, 43, 66]` 取得 **`1.5232`**（`c22=1.3965`, `c43=1.5809`, `c66=1.5907`；打乱 `48.0378`、先验基线 `6.0572`），raw 联合物理域 `val=0.832–0.885`、`test=0.848–0.868`（修复 `47605_svd5` 在 `cell 22` 上 `0.116` 的域坍缩）。
2. **Stage-2/2b（`47689_[0-2]`、`47692_[0-2]`, `validation` 微调配方定型）**与 **Stage-3（`47695_[0-2]`, `117/117 COMPLETED` 盲测微调评估）**：在 `test=[22, 43, 66]` 上跨 `N={50, 100, 150}` × `3` 随机种子评估显示，全网微调（`ft_all_const`, `598k` 参数）或从头训练（`fs_es`）在小样本下均严重劣于 `1.53` zero-shot 基线（`N=50`: `ft_all_const=5.3106±0.5241`, `fs_es=8.8806±0.0972`）；冻结主干流仅微调 `_embedding_net`（`emb_full`）全面提升 zero-shot（`N=50`: `1.4129±0.0730`；`N=100`: `1.3618±0.0394`、`emb_es_gentle=1.3593±0.0656`；`N=150`: **`1.3306±0.0479`**，`c22=1.3345 / c43=1.2706 / c66=1.3866`，`phys=0.863`，对比 `ft_47605=2.4861±0.1488`）。
3. **Stage-4a/4b（`47711_[0-11]` & `47699_[0-8]`, `CPUcompute`, `21/21 COMPLETED` 真实 `0.1C RPT200` P2D 回放，[CLI](../../scripts/joule_mj1_endpoint_posterior_replay.py)）**：每个模型在每颗留出电芯上固定边界拒绝采样 `draw_count=5`（`seed=0`），汇总全部完成实测曲线：
   - **6 芯 zero-shot 全留出对照（`47711`, `30/30` 完成/模型）**：`zeroshot_47605_svd5` 均值电压 RMSE `48.73–75.80 mV`（终点绝对容量误差 `0.0998–0.6241 Ah`）；`zeroshot_deep`（`stage1b_svd2_w_n015_d01`）全面降至 **`32.04–41.15 mV`**（中位 `29.52–33.04 mV`，容量误差 `0.0353–0.0740 Ah`）。
   - **3 颗独立测试芯（`cell 22/43/66`, `15` 次 P2D 汇总）**：`zeroshot_47605_svd5` 为 `68.38 mV`（中位 `73.17`, `std 21.92 mV`, 容量误差 `0.2660 Ah`）→ `zeroshot_deep` 为 **`35.54 mV`**（中位 `30.23`, `std 12.54 mV`, `0.0655 Ah`）→ `emb_full N=150 seed=0` 为 **`33.15 mV`**（中位 `30.46`, **`std 4.94 mV`**, 全 15 抽样落在 `26.11–40.83 mV`, `0.0727 Ah`, `prop_phys=1.000`），而 `ft_47605 N=150` 为 `37.04 mV`（`0.0522 Ah`）、`fs_es N=150` 严重退化至 `86.56 mV`（最差 `257.84 mV`, `0.6047 Ah`）。全部结果保留 `parameter_truth_available=false`、`scientific_acceptance=false`、`verdict_emitted=false`。

## 47859–48002 Issue #29 多 RPT 11D、名义 RPT 检查点与滚动双闭环验收

1. **数值容差与多 RPT 检查点补全（`47859`/`47860`、`47861`/`47862`）**：在 [endpoint_initial_state.py](../../src/mscc_simulation/endpoint_initial_state.py) 显式收敛容差 `REGISTERED_ALGEBRAIC_ROOT_TOL=1e-10` 后，`47859`/`47860` 将 40 样本 MSCC 7D 预检由 `39/40` 提升至 **`40/40`**（`completion_rate=1.0`）；`47861`（`RPT300`）与 `47862`（`RPT400`）补充 `12/12 + 12/12` 原生满充检查点，连同 `RPT200` 合计 `36/36`。
2. **多 RPT（`200/300/400`）先验池、GPU 训练与全留出芯 P2D 回放（`47948`–`47995`）**：跨 3 RPT 补齐 `24×1000` 池并经崩溃恢复（`47972_11`, `47974_{14,26}`）与 `47976` 核验后共得 `34,793/36,000` 成功样本（`train 17,401`、`val 8,692`、`test 8,700`）。`GPUcompute`（`47977`）训练发布的 [`model/11D/endpoint_sbi_multi_rpt_deepened`](../../model/11D/endpoint_sbi_multi_rpt_deepened/README.md)（`204D` SVD 秩-4 白化、`598,400` 参数）取得 `train/val/test NLL=1.7192/1.8396/1.8489`（打乱 `28.3426`、先验 `6.0572`，raw 物理域 `0.851–0.905`）；`47978..47995` 在 3 验证芯 `[12, 38, 73]` 与 3 盲测芯 `[22, 43, 66]` × `RPT200/300/400` 上完成 `18×5=90/90` 真实 `0.1C` P2D 回放（电压 RMSE `42.15–47.81 mV`、容量误差 `0.0643–0.0764 Ah`；单 RPT200 仍以 `stage1b_svd2_w_n015_d01` 为优，多 RPT 模型负责跨 RPT 统一泛化）。
3. **默认端到端单区间与 `RPT200→300→400` 多区间滚动闭环（`47996`、`47999`、`48002`）**：
   - `47996` 验证默认相邻入口 `conditional_sbi + track_a + --export-terminal-rpt-checkpoint`（`cell_8`, 5 圈 `[1.0,1.0,1.0,0.75]` -> `3.3804 Ah` / `nominal_soh=0.9658`），导出的 `RPT300` 原生检查点可由 `infer_endpoint_conditional_11d` 直接完成下游条件推理。
   - `47999`（`--eleven-d-mode draw`）如实暴露随机尾端高膜阻样本（`log10_R_f=-1.9006`）在 `4.75×` 偏移 SEI 下于第 81 圈触发 `2.5V` 截断 `protocol_infeasible`；诊断 `48000` 另定位连续 MSCC 累积 `Throughput capacity [A.h]` 相对 M/D/H 池（`641±9.4 Ah`）达 `+132σ` 引发条件输入分布外移。
   - `48002`（`--eleven-d-mode posterior_mean --eleven-d-draw-count 50 --n-particles 32 --observation-qv-source p2d_anchor_nominal_rpt --anchor-7d-preset sei_shifted_benchmark`）全程完成 `RPT200→300→400`：区间 `[200,300]`（Anchor `3.3631 Ah / 96.09%`, Twin `3.3587 Ah / 96.06±0.23%`, Track A `32/32, ESS=1.3020`, `11D valid 0.94→0.82`）→ 区间 `[300,400]`（Anchor `3.3547 Ah / 95.85%`, Twin `3.3410 Ah / 95.84±0.25%`, Track A `32/32, ESS=8.7867`, SEI 均值 `-18.4990 → -18.1256` 朝隐藏目标 `-17.65` 收敛、`11D valid=0.575`）。全链路保留 `parameter_truth_available=false`、`verdict_emitted=false`、`noise_scales_version="uncalibrated_fisher_ruler_fallback"`、`noise_calibrated_from_hardware=false` 与 `track_b_status="frozen"`。
