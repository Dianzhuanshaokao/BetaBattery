# MSCC仿真结果索引

本目录保存真实MJ1 P2D MSCC运行与诊断；每个作业使用独立目录，不覆盖旧数据。科学协议和参数要求见[项目规范](../../AGENTS.md)，当前工作见[Workthrough](../../Workthrough.md)。详细轨迹、输入与错误记录保留在各作业目录。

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

两轮各合并 27 个 M/D/H、96 个 MSCC 训练和验证端点的样本池。R1 有 137,405/147,600 条成功前向，R1+R2 合计 282,202/295,200 条，其中训练 206,546 条、验证 75,656 条。A/B 消融在相同 33 个端点上得到 6/33 对 0/33，后续配方保留吞吐量 `y[1]` 并排除放电容量积分 `y[0]`。R1 训练报告（已清理） · R1+R2 训练报告（已清理）

| 验证候选 | 5 mAh 达标 | M/D/H 实测 | MSCC 合成 | 容量绝对误差中位 / 最大 | 电压 RMSE 中位 |
| --- | ---: | ---: | ---: | ---: | ---: |
| G（已清理） | 23/33 | 5/9 | 18/24 | 2.97 / 28.46 mAh | 21.00 mV |
| I（已清理） | 23/33 | 4/9 | 19/24 | 3.27 / 18.91 mAh | 9.06 mV |
| K（已清理） | 22/33 | 5/9 | 17/24 | 3.74 / 15.87 mAh | 18.12 mV |

I/K 的 `cell_26` MSCC 合成端点在 RPT300–500 的纯 `draw 0` 中均低估 11.2–18.9 mAh。在四个共有诊断端点上按 16 个种子复算，I 的容量误差样本标准差为 3.22–7.21 mAh，G 为 13.04–15.98 mAh。I 在 `cell_26/RPT500` 的平均有符号偏差仍为 −9.21 mAh（4/16 达标）。原始后验落在联合物理域外的比例偏高，原因待核查。验证回放已执行物理域拒绝采样，多种子结果仅用于归因。I 多种子回放（已清理） · G 多种子回放（已清理） · I 训练日志（已清理）

对 `cell_26/RPT300/400/500` 原池只读复算，R1 容量误差严格小于 5 mAh 的行数为 1/2/2，R2 为 34/25/36。R2 同时满足归一化容量网格上电压 RMSE ≤15 mV 的行数为 4/3/0。RPT500 的两项观测同时接近的样本仍偏少，15 mV 仅用于描述池覆盖。[R1 样本池](joule_mj1_phase2_pools/pools/mscc/) · [R2 样本池](joule_mj1_phase2_r2_pools/pools/mscc/)

验证门槛为双来源 33/33。Phase 2 留出清单包含 `cell_22/43/66` 的 21 个端点（M/D/H 实测 9，MSCC 合成 12），尚无留出模型回放结果。`cell_22/RPT200` 曾用于 Phase 1 固定检查点对照，留出范围限定于 Phase 2 模型的训练与选模。A–K 均属开发候选。[验证清单](joule_mj1_phase2_ablation/eval_manifests/validation_manifest.json) · [留出清单](joule_mj1_phase2_ablation/eval_manifests/test_manifest.json)

## Issue 30 高精度热加载与百圈验收

### 全电芯联合验收基线

固定预期范围为 81 颗电芯 × 5 个 RPT 的 405 个端点，以及 81 颗 × 4 个相邻区间的 324 个区间。逐例分别检查 **起点 RPT 的 11D 热加载 0.1C 容量 <5 mAh** 和 **用同协议辨识的 7D 前推 100 圈后，终点 RPT 的 0.1C 容量 <5 mAh**。以下是既有产物的只读盘点。

| 现有证据 | 覆盖与缺口 |
| --- | --- |
| [324 区间 MSCC 转换清单](joule_mj1_mscc_capacity_acceptance/mscc_intervals/roster.json) | 81 颗×4 段（`100→200` 至 `400→500`）全部按 `mdh_to_mscc_action` 转换为显式 4D MSCC 动作（M/D/H 来源各 108 段，`exact_waveform_match=false`；按 `sbi_0p1c_real_split` 划分为 development 228 / validation 48 / test 48）；320 段起终点实测 Q–V 齐备，4 段（`cell 67/74/75/78` 的 `100→200`）因缺 `RPT100` 实测 Q–V 标 `unavailable_observation` 保留在 324 分母；`checkpoint_path` 置 `null`，不自动绑定旧名义 M/D/H 检查点。 |
| [观测与旧 11D 全量回放](../11D/closed_loop/metrics.csv) | 405 条记录中 401 条有可用编码 Q–V。旧快照后验均值的 401 次放电均完成，0/401 小于 5 mAh。这一行评价旧有效 11D 回放。 |
| [原生检查点与 405 端点清单](joule_mj1_mscc_capacity_acceptance/mscc_intervals/endpoint_roster.json) | 按 cell/RPT 去重，有状态文件且具备登记满充相位的检查点共 135 个，RPT100/200/300/400/500 分别为 0/36/36/36/27。全量清单保留 405 个键、缺失观测和缺检查点；RPT100 当前无原生状态。 |
| [7D 名义 M/D/H 同区间回放](../7D/interval_posterior/formal_seed7_corrected/summary.json) | 324 个预期区间中 317 个完成、3 个失败、4 个排除。317 个完成区间中，按 5 mAh 重算有 11 个终点达标，起点与终点同时达标为 0 个。已登记 7D 权重适用于名义 M/D/H，MSCC 暂无完整 7D 条件权重。 |

现有[整芯留出仿真恢复诊断](../7D/parameter_identifiability/README.md)显示，容量和 Q–V 对两项 SEI 参数提供了部分恢复信息。重新辨识需按实际协议和可用观测检验额外参数的证据。评估退化模型时先固定达标的 11D 起点与协议。

- Phase 2 `N1–N13` 条件 11D GPU 消融与真实 `0.1C` 全非留出端点验收（`atomic_proposal` 混合、`condition_dropout_prob=0`、条件 SVD 秩 `8/10/12/14` 与抽样种子 `seed=0/44` 对照，全部单核 `run-endpoint` 与 `val_replay` 固定 `draw0`）：

| 模型 (抽样 seed) | 关键配方差异（训练作业） | `val_replay` (`33` 合成/实测混合) | 真实 `validation` (`33` 实测) | 真实 `development` (`90` 实测) | 求解失败 (`IDA_CONV_FAIL`) | 备注 / 权重与证据 |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| `Model I` (`s=0`) | `proposal_cv(16)`, `cond_noise=0.04, v_off=0.01` (`49854`) | `23/33` (MDH `4/9`, MSCC `19/24`) | `18/33` (`max=18.36 mAh`) | `25/90` | `0` | 旧基线；[汇总](joule_mj1_mscc_capacity_acceptance/endpoint_reload_summary.json) |
| `N1` (`s=0`) | 仅 `R1`, `proposal_cv(24)`, `v_off=0.0025` | `9/33` (MDH `5/9`, MSCC `4/24`) | `19/33` (`med=-1.97 mAh`) | — | `0` | 训练（已清理） · 回放（已清理） |
| `N2` (`s=0`) | `R1+R2`, `proposal_cv(24)`, `v_off=0.0025` | `13/33` (MDH `3/9`, MSCC `10/24`) | `11/33` | — | `3` | `68.8%–100%` 越界；回放（已清理） |
| `N3` (`s=0`) | `R1+R2`, `atomic(64)`, `v_off=0.008` | `24/33` (MDH `6/9`, MSCC `18/24`) | `20/33` (`med=-4.41 mAh`) | — | `0` | 域越界降为 `0%`；回放（已清理） |
| `N4` (`s=0`) | `N3` + `atomic(32)`, `v_off=0.0025` | `27/33` (MDH `6/9`, MSCC `21/24`) | `16/33` (`med=-5.18 mAh`) | — | `0` | 过拟合合成 V 曲线偏负；回放（已清理） |
| `N5` (`s=0`) | `atomic(32)`, `w=512, q=192, v=48, c=128, v_off=0.004` | `26/33` (MDH `9/9`, MSCC `17/24`) | `26/33` (`p50=+1.24, max=9.87`) | `87/90` (`p50=-0.65`) | `0` | 合计 `113/123 (91.9%)`；权重（已清理） · [405汇总](joule_mj1_mscc_capacity_acceptance/endpoint_reload_summary_n5.json) |
| `N6` (`s=0`) | `atomic(64)`, `12×24`, `q=192, v=64, c=192, v_off=0.005` (`51122`) | `25/33` (MDH `7/9`, MSCC `18/24`) | `26/33` (`p50=-3.56, max=9.69`) | — | `0` | `s=44` `val_replay 31/33`，但实测 `7` 例 `IDA_CONV_FAIL` (`25/33`)；回放（已清理） |
| `N7` (`s=0`) | `atomic(48)`, `q=256, v=32, c=192, v_drop=0.25` (`51157`) | `19/33` (MDH `6/9`, MSCC `13/24`) | `18/33` (`p50=-4.43, max=13.67`) | — | `0` | V 分支受压过小；回放（已清理） |
| `N8` (`s=0`) | `atomic(32)`, `w=512, q=192, v=48, svd10 whiten, s=1` (`51378`) | `19/33` (MDH `6/9`, MSCC `13/24`) | `18/33` (`p50=-3.45, max=9.93`) | — | `0` | `52083` / `52084`；[回放](joule_mj1_phase2_ablation/val_replay_n8/aggregate_summary.json) · 实测（已清理） |
| **`N8` (`s=44`)** | 同上 `N8` 权重，固定 `draw_seed=44` (`52085/52086/52221`) | **`29/33`** (MDH `8/9`, MSCC `21/24`, `vrmse=4.84mV`) | **`29/33`** (`p50=+0.54, abs_med=2.94, max=7.44 mAh`) | **`90/90`** (`p50=+0.92, abs_med=1.01, max=4.46 mAh`) | **`0`** | **合计 `119/123 (96.7%)`**；[权重](../../model/11D/joule_mj1_phase2_n8_r1r2_atomic_svd10_s1) · [回放](joule_mj1_phase2_ablation/val_replay_n8_s44/aggregate_summary.json) · [123实测](joule_mj1_mscc_capacity_acceptance/endpoint_reload_model_n8_s44) |
| `N9–N11` (`s=0/44`) | `svd8` (`51379`) / `svd10 nw` (`51380`) / `atomic(64) svd10` (`51381`) | `19/33` / `21/33` / `25/33` (`s44: 28/33`) | `20/33` / `20/33` / `24/33` (`s44: 21/33`) | `7/7` (`N11 s44`) | `0` (`s0`) / `7` (`N11 s44`) | N9回放（已清理） · N10回放（已清理） · N11_s44回放（已清理） |
| `N12` (`s=0`) | `atomic(32)`, `w=512, q=192, v=48, svd12 whiten, s=5` (`51860`) | `8/33` (MDH `2/9`, MSCC `6/24`, `vrmse=10.27mV`) | `7/33` (`p50=-6.42, abs_med=6.42, max=10.72 mAh`) | — | `0` | `52344` / `52346` 系统性负偏；权重（已清理） · 回放（已清理） · 实测（已清理） |
| `N12` (`s=44`) | 同上 `N12` 权重，固定 `draw_seed=44` (`52343/52345`) | `29/33` (MDH `7/9`, MSCC `22/24`, `vrmse=6.68mV`) | `23/33` (`p50=+2.01, abs_med=2.45, max=7.92 mAh`) | — | **`6`** (`c5_R200..500`, `c7_R200..300`) | 实测 `6` 例 `IDA_CONV_FAIL` + `4` 例超差；回放（已清理） · 实测（已清理） |
| `N13` (`s=0`) | `atomic(64)`, `12×24, q=192, v=64, c=192, svd14 whiten, s=6` (`51861`) | `25/33` (MDH `7/9`, MSCC `18/24`, `vrmse=5.78mV`) | `24/33` (`p50=-4.11, abs_med=4.11, max=9.50 mAh`) | — | `0` | `52510` / `52512`；权重（已清理） · 回放（已清理） · 实测（已清理） |
| `N13` (`s=44`) | 同上 `N13` 权重，固定 `draw_seed=44` (`52509/52511`) | `29/33` (MDH `9/9`, MSCC `20/24`, `vrmse=2.55mV`) | `25/33` (`p50=+3.31, abs_med=3.31, max=12.41 mAh`) | — | **`2`** (`c5_R300`, `c7_R400`) | 实测 `2` 例 `IDA_CONV_FAIL` + `6` 例超差；回放（已清理） · 实测（已清理） |
| `N8` (`s=1106`) | 同上 `N8` 权重，固定 `draw_seed=1106` (`52891`) | — | `24/33` (`p50=-0.68, abs_med=3.28, max=7.65 mAh`) | — | `0` | `c45_R500=-4.74 mAh` 过门；实测（已清理） |
| `N14` (`s=44/0`) | `atomic(32)`, `svd10 whiten, cnoise=0.003, v_off=0.0045, 28k updates, s=7` (`52892–52895`) | `24/33` (MDH `5/9`, MSCC `19/24`, `vrmse=5.61mV`) | `18/33` (`s44`) / `20/33` (`s0`) | — | **`7`** (`s44`) / `0` (`s0`) | `s0` 下 `c7_R400=-0.09`, `c30_R300=+3.05`, `c73_R400=+2.92 mAh` 过门；权重（已清理） · 回放（已清理） · s44实测（已清理） · s0实测（已清理） |
| `N15` (`s=44/0`) | `atomic(48)`, `svd10 whiten, lr=2e-4, 28k updates, s=8` (`52896–52899`) | **`29/33`** (MDH `7/9`, MSCC `22/24`, `vrmse=3.83mV`, `max=5.65mAh`) | `23/33` (`s44: abs_med=2.17, max=6.35 mAh`) / `13/33` (`s0`) | — | **`6`** (`s44`) / `0` (`s0`) | `s44` 下 `c45_R500=-4.21 mAh` 过门，但 `28k` 步在 `c5/c7` 触发 `6` 例 `IDA_CONV_FAIL`；权重（已清理） · 回放（已清理） · s44实测（已清理） · s0实测（已清理） |
| **`N8` (`medoid64, s0+hash`)** | 同上 `N8` 权重，D1:B 仅在 `dev` 90 端点选优并冻结的 64 粒子域内中位点（`53933` / `53961`） | — | **`24/33`** (`MAE=3.327, med=2.450, signed=+0.159±4.164 mAh`, 投影 `24/60`) | **`88/90`** (`MAE=1.767, signed=+0.027 mAh`) | `0` (`dev`) / `1` (`val`: `c26_R300`) | 零验证挑种偏差，较 `N8 s=0`（`18/33`）提升 `+6` 例；[dev 90端点基准](joule_mj1_mscc_capacity_acceptance/diagnostic/d1b_dev_11d_benchmark/aggregate_d1b_dev_summary.json) · [冻结val汇总](joule_mj1_mscc_capacity_acceptance/endpoint_reload_summary_n8_medoid64_s0_hash_val.json) |
| `N8` (`B1: 14D capmedoid64`) | 同上 `N8` 权重，24 颗开发芯拟合 14D 合成容量代理 + 64 粒子容量加权中位点（`54685`） | — | `24/33` (`MAE=3.382, med=3.202 mAh`, `RPT300 6/9`, 投影 `24/60`) | `52/90` (外层 4 折 CV, `MAE=5.372`) | **`0`** (`val` 消除 `c26_R300` 崩溃) | `model_attribution_verified=true`；[14D代理](joule_mj1_phase2_ablation/c2_dev_4fold_cv/surrogates/dev24_full.json) · [B1 val汇总](joule_mj1_mscc_capacity_acceptance/endpoint_reload_summary_n8_capmedoid64_s0_hash_val.json) |
| **`N8` (`B2: 41D Q_eq capmedoid64`)** | 同上 `N8` 权重，24 颗开发芯精确 $Q_{\text{eq}}$ + 41D `qeq_local_phys + cell_equal` 残差代理（`54718/54725/54783`） | — | **`28/33 (84.85%)`** (`MAE=3.168, med=2.648 mAh`, `RPT200 9/9`, `RPT300 6/9`, `RPT400 7/9`, `RPT500 6/6`, 投影 `28/60`) | **`60/90 (66.7%)`** (外层 4 折 CV, `MAE=4.755, med=3.532`, `0` 崩溃) | `0` (`dev CV`) / `1` (`val`: `c7_R300`) | 4 超差（减半），`phase2_mscc_chain 21/24 (87.5%)`，`model/selector_attribution_verified=true`（代码 `43e4575` 待人类裁决合入）；[dev 4折CV](joule_mj1_phase2_ablation/c2_dev_4fold_cv/layer2_qeq_diagnostic/layer2_qeq_dev_4fold_cv_summary.json) · [41D代理](joule_mj1_phase2_ablation/c2_dev_4fold_cv/surrogates/dev24_layer2_qeq_local_phys_cell_equal.json) · [B2 val汇总](joule_mj1_mscc_capacity_acceptance/endpoint_reload_summary_n8_qeq_capmedoid64_s0_hash_val.json) |

- **Issue #30 P2 关键实算定论（2026-11-26，经 Lead A 三轮只读复核 `APPROVE_WITH_MINOR_NOTES`）**：
  - **D4:A 真实 P2D 7D 角点可达性探测（`53909_[0-11]`，`12/12 COMPLETED`，101/101 点单调净降）**：在 3 锚点测试 4 组注册 7D 参数（最高至全 7D 盒角点 `[-17.0, -4.522879, -5.60206, -8.60206, -8.0, -8.0, -20.0]`）：`cell_73 R300→400 M` `58.48` vs 实测 `144.94 mAh`（差 `-86.46 mAh`）、`cell_30 R400→500 H` `45.81` vs `47.30 mAh`（差 `-1.50 mAh`）、`cell_18 R300→400 H` `43.18` vs `48.25 mAh`（差 `-5.08 mAh`）；`theta2..6` 全部由先验众数推至角点仅增 `+0.277 / +0.581 / +0.354 mAh`，证实已测试起点与注册先验角点存在结构性可达缺口。[D4:A 汇总](joule_mj1_mscc_capacity_acceptance/diagnostic/d4a_7d_corner_reachability/aggregate_d4a_summary.json)
  - **P2-C Predictor v4 同口径 24 验证区间对照（`54032_[0-47]`，`48/48 COMPLETED`，基于 `4cdf1da`、沿用 `n8_s44` 起点与 v1 Cycle-0 缓存、`exact_waveform_match=false`；48 键溯源 `16 phase2_mscc_chain + 5 mdh_multi_rpt + 3 mdh_rpt200_legacy + 24 unavailable`）**：
    - **`v4_rpt`**（采用 PyBaMM 原生 PDE 标度的拟合代理 + `201×201` 2D SEI 盒反演，纯 RPT 默认基线）：**`12/24`（50.0%）** 通过 `<5 mAh`（超越 v1 `10/24`、v2 `4/24`、v3 `9/24`），全量 MAE **`12.773` / 中位数 `5.375 mAh`**；`<66 mAh`（21 段）**`12/21`（57.1%）、中位数 `4.531 mAh`**；`≥66 mAh`（3 段）`0/3`、MAE `52.665 mAh`；ErrB 与 v3 逐位一致，ErrC 中位数由 `4.553` 降至 `3.751 mAh`。[规格](../../model/7D/joule_mj1_mscc_7d_conditional_dev_frozen_v4_rpt/predictor_spec.json) · [溯源汇总](joule_mj1_mscc_capacity_acceptance/n8_s44_holdout_validation_runs_v4_rpt/validation_acceptance_summary_provenance.json)
    - **`v4_ret`**（D3:B 严格截断 `cycle <= start_rpt_cycle` `--retention-csv` 对照）：`9/24`（37.5%），全量 MAE **`12.500` / 中位数 `6.442 mAh`**，`≥66 mAh` MAE 降至 **`48.688 mAh`**（max `93.563`），`<66 mAh` 为 `9/21`（中位数 `5.589 mAh`）。后续 `68d5dc7` 严格嵌套 `shrinkage_weight` 与 `alpha` 并移除分折前填补（57 芯 171 区间嵌套 LOO `10.581` vs 纯 RPT `11.239 mAh`）。[规格](../../model/7D/joule_mj1_mscc_7d_conditional_dev_frozen_v4_ret/predictor_spec.json) · [溯源汇总](joule_mj1_mscc_capacity_acceptance/n8_s44_holdout_validation_runs_v4_ret/validation_acceptance_summary_provenance.json)

- **Issue #30 Option C 科学攻关实算索引（2026-11-26，`1ea54db..4b4f59e`，注册先验未改，`test` 保持封存）**：
  - **Track C1-A Predictor `v5` 全 7D 机制分账代理与确定性 7D 盒反演**：以 PyBaMM 26.4.3 充/放电分账标定 `planar_sei`、`crack_sei`、`plating_net`、`LAM_n`/`LAM_p` 与干涸项，两阶段 7D 盒反演（中位 `0.123 s`）。9 芯严格留一在原 14 池（`n=285`）将 `ΔQ≥10 mAh` MAE 由 v4 `6.051` 降至 **`2.517 mAh`**（`<5 mAh` `90.2%`），零接触盲测 32 条正交运行 **`32/32 (100%)`（MAE `1.139 mAh`）**，16 池合并（`n=317`，`317/317` 分账）全量 LOO MAE **`1.803 mAh`（`94.3%`）**、`≥10 mAh`（`n=181`）MAE **`2.484 mAh`（`90.1%`）**；已完成 24 个 `validation` 区间纯推理冻结导出（尚未跑 P2D 前向）。[v5_rpt 规格](../../model/7D/joule_mj1_mscc_7d_conditional_dev_frozen_v5_rpt/predictor_spec.json) · [24 份验证后验](joule_mj1_mscc_capacity_acceptance/n8_s44_holdout_validation_posteriors_v5_rpt/)
  - **Track C1-B 56 例 `c11` 7D 跳水可达性与正交 $2^4$ 池（`54176` `24/24`、`54177` `32/32`、`54178`、`54179` 全部 COMPLETED）**：
    - 24 例跳水探测（`cell_9 R200→300 M` 实测 `95.48 mAh` / `cell_17 R400→500 D` 实测 `106.73 mAh`）：盒内 10/10 完成上限仅 **`72.35 / 49.04 mAh`**；盒外诊断（11/14 完成 + 3/14 真实 `protocol_infeasible`）证实 **`D_sei=-16.5`（+0.5 dec）为唯一单轴突破通道**（`154.26 / 121.19 mAh`，经 `planar+crack SEI` 与干涸联动），`r12` 协同 `159.40 / 139.04 mAh`，`gamma0=-4.602` 激活镀锂（`+47.42 / +32.68 mAh`）总降 `75.47 / 53.68 mAh`，`beta_p/beta_n=-4.0` 在 `cell_9` c18/c11 及 `cell_17 beta_n` c6 触发 `2.5V` 截止。[跳水汇总](joule_mj1_mscc_capacity_acceptance/diagnostic/c1b_7d_rollover_probe/c1b_rollover_reachability_summary.json)
    - 32 例盒内正交 $2^4$（`cell_18 R300→400 H` & `cell_8 R400→500 D`，`32/32` 完成，精确 $X^T X = 16 I$）：`ΔQ_sim` 主效应/交互效应由 **`D_sei (+11.32 / +16.57)`**、**`V_sei (-8.48 / -12.38)`** 与 **`D×V (-8.30 / -12.04 mAh)`** 主导；`gamma0`/`k_Li` 调控净镀锂；盒内 `LAM`/`k_cr` `≤0.13 mAh`。[正交效应](joule_mj1_mscc_capacity_acceptance/diagnostic/c1a_orthogonal_7d_pool/orthogonal_2^4_effects.json) · [cell_18 池](joule_mj1_mscc_capacity_acceptance/diagnostic/c1a_orthogonal_7d_pool/cell_18_rpt_300_400_n8_s44_ortho16/fit_replay_summary.json) · [cell_8 池](joule_mj1_mscc_capacity_acceptance/diagnostic/c1a_orthogonal_7d_pool/cell_8_rpt_400_500_n8_s44_ortho16/fit_replay_summary.json)
  - **Track C2 11D `Model N8` 4 折整芯外层开发 CV（GPU `54166_0..3` + `54265_0..3` 8/8 COMPLETED，CPU `54468` `180/180` + `54469` COMPLETED，400 唯一重载 0 崩溃，0 外部验证/测试泄漏）**：90 个完全未见开发端点严格 `<5 mAh` 实测对照——`svd10`: `in_domain_medoid` `52/90 (57.8%, MAE 5.978, RPT300 11/24)`、`density_top_half_medoid` `51/90 (56.7%, MAE 5.630, RPT300 14/24)`、**`capacity_weighted_medoid` `52/90 (57.8%, MAE 5.372, med 4.147, RPT300 14/24 MAE 4.836, RPT500 12/18 MAE 4.431, mscc 44/72)`**；`svd16`: `48/90 (MAE 8.039)` / `42/90 (8.464)` / `44/90 (8.003)`（降 off-subspace 残差 `3.765 → 2.226`、升 `mdh` 至 `13/18`，但在 `mscc_chain/RPT500` 过拟合）。[4 折 CV 汇总](joule_mj1_phase2_ablation/c2_dev_4fold_cv/c2_dev_4fold_cv_summary.json) · [8 模型权重目录](../../model/11D/c2_dev_4fold_cv/)

- **Issue #30 双轨冻结验证与退化方程机理审计（2026-11-27，Track A 零代码改动 + Track B `43e4575` 暂留独立 worktree 待合入，注册先验未改，`test` 保持封存）**：
  - **Track A1 — 冻结 `v5_rpt` 24 区间 `validation` 回放（`54654_[0-23]` / `54769` / `54770` 全部 COMPLETED，`n8_s44` 起点，48 键溯源投影完整，`release_ready=false`）**：与 `v4_rpt` 同口径对照，严格 `<5 mAh` 由 `12/24` 升至 **`13/24 (54.2%)`**，全量 MAE `12.773 → 12.238`、中位数 `5.375 → 4.464 mAh`；`<66 mAh`（21 段）由 `12/21`（MAE `7.074`, med `4.531`）改善至 **`13/21`（MAE `6.136`, med `4.046 mAh`）**；`≥66 mAh` 跳水尾段（3 段：`cell_12 R300→400`、`cell_73 R200→300`、`cell_73 R300→400`）仍为 **`0/3`（MAE `54.946`, med `30.663 mAh`）**。**`24/24` 全部 101/101 有限点严格单调递减**（`max_step_delta ∈ [-0.4151, -0.1643] mAh`, `max_upjump=0.0`），双重复极差 **`0.0 mAh`**，第 100 圈与完整终点名义 RPT 差值 **`0.0 mAh`**。[溯源汇总](joule_mj1_mscc_capacity_acceptance/n8_s44_holdout_validation_runs_v5_rpt/validation_acceptance_summary_provenance.json) · [单调与误差诊断](joule_mj1_mscc_capacity_acceptance/n8_s44_holdout_validation_runs_v5_rpt/validation_replay_diagnostics.json) · [运行清单](joule_mj1_mscc_capacity_acceptance/n8_s44_holdout_validation_runs_v5_rpt/validation_replay_manifest.json)
  - **Track A2 — C1-B 12 行分账审计与同锚点 `B0` M/D/H 六组交叉（`54720_[0-3]` / `54724` 全部 COMPLETED，`6/6` 完成 100 圈且 `101/101` 严格单调）**：在 `cell_9 R200→300` 与 `cell_17 R400→500` 上固定相同检查点、11D 抽样与盒内角点 `B0`，仅切换 M/D/H 对应 MSCC 动作，两锚点均产出 **`ΔQ_sim: M > D > H`**（`cell_9`: `72.35 > 71.11 > 66.05 mAh`，干涸项 `58.88 / 57.75 / 53.82 mAh`；`cell_17`: `50.38 > 49.04 > 44.35 mAh`，干涸项 `38.10 / 37.14 / 33.70 mAh`），与真机 Joule MJ1 `H > D > M` 相反——循环时长（`233 vs 162 h`）压过 `exp(-FΔφ/RT)`，唯一呈 `H > D > M` 的 `LAM` 在盒内仅 `0.5–0.9 mAh`。[B0 M/D/H 交叉](joule_mj1_mscc_capacity_acceptance/diagnostic/c1b_mechanistic_audit/b0_mdh_cross_summary.json) · [C1-B 12 行分账](joule_mj1_mscc_capacity_acceptance/diagnostic/c1b_mechanistic_audit/c1b_ledger_decomposition.json)
  - **Track B — Layer-2 精确 $Q_{\text{eq}}$ + 41D `qeq_local_phys + cell_equal`（`54685/54718/54725/54783` 全部 COMPLETED）**：100% 开发集 24 芯拟合（`val/test overlap = 0`），90 未见开发端点由 `52/90` 升至 **`60/90`（MAE `4.755`, 0 崩溃）**；冻结 33 验证端点由 D1:B / B1 `24/33 (72.7%)` 升至 **B2 `28/33 (84.85%)`**（MAE `3.168`, `RPT200 9/9`, `RPT500 6/6`, 4 超差 + `cell_7 R300` 崩溃；详见上表）。[开发 4 折 CV](joule_mj1_phase2_ablation/c2_dev_4fold_cv/layer2_qeq_diagnostic/layer2_qeq_dev_4fold_cv_summary.json) · [B2 验证汇总](joule_mj1_mscc_capacity_acceptance/endpoint_reload_summary_n8_qeq_capmedoid64_s0_hash_val.json)

- `N8 (seed=44)` 百圈闭环验证、四区间 32 粒子无条件 7D 池与十五区间 16 粒子支撑域上尾分层池对比（`52311_[0-31]`、`52513`、`52514`、`52900–52905`、`53254–53292`、`53373–53420`、`53580–53594`、`53670–53672`）：合计 **`364/368 (98.9%)` 粒子完成 100 圈 + 终点 RPT 且 `364/364 (100%)` 严格单调净下降**。在 `{M, D, H} × {RPT200→300, RPT300→400, RPT400→500}` 矩阵的 **9/9 个协议-阶段格（共 `14/14` 个已完成正式 `run-one`，含 9 个 `development` 与 5 个 `validation`，`101×2` 全圈独立分叉测量）全部通过 `score_capacity_series(diagnostic=False)` 的四项物理容量门槛（`accepted = True`）**。
  - **三级证据严格边界（经 [Worker 1](t3-thread://v2/cea9093d-8592-4b09-b64f-87eec55a2bab/thread:delegated-task:command%3Amcp%3Ab67be629-b281-40f9-98d0-368ecf89093d%3Adelegate-task%3Aissue30-worker1-wave3-audit)、[Worker 2](t3-thread://v2/cea9093d-8592-4b09-b64f-87eec55a2bab/thread:delegated-task:command%3Amcp%3Ab67be629-b281-40f9-98d0-368ecf89093d%3Adelegate-task%3Aissue30-worker2-7d-evidence-gate-audit)、[53815 评分 Worker](t3-thread://v2/cea9093d-8592-4b09-b64f-87eec55a2bab/thread:delegated-task:command%3Amcp%3Aad86d708-c1ea-49f1-8e8f-70788687fc9b%3Adelegate-task%3Aissue30-worker-53815-val-scoring-summary)、[53839 评分 Worker](t3-thread://v2/cea9093d-8592-4b09-b64f-87eec55a2bab/thread:delegated-task:command%3Amcp%3A883ea28e-53de-41b3-9f73-7d37409437f5%3Adelegate-task%3Aissue30-worker-53839-v2-val-scoring-summary)、[53863 评分 Worker](t3-thread://v2/cea9093d-8592-4b09-b64f-87eec55a2bab/thread:delegated-task:command%3Amcp%3A49527e18-b5e0-4f3e-8330-cbbbb9498cbd%3Adelegate-task%3Aissue30-worker-v3-53863-and-full-405-324-inventory) 与 [Lead A (Codex Sol 终审)](t3-thread://v2/cea9093d-8592-4b09-b64f-87eec55a2bab/thread:delegated-task:command%3Amcp%3A49527e18-b5e0-4f3e-8330-cbbbb9498cbd%3Adelegate-task%3Aissue30-leada-review-v3-and-closeout-audit) 独立只读复核）**：① **作业完成**：候选池 `364/368` 粒子、`run-one` `87/87` 作业（14 例同区间 fit-replay + 1 例跨芯盲迁移 `52514` + 24 例 v1 `53815_[0-23]` + 24 例 v2 `53839_[0-23]` + 24 例 v3 `53863_[0-23]`）`COMPLETED/0:0`；② **同区间拟合回放可行性证据（`inference_kind="same_interval_fit_replay"`, `terminal_observation_used=true`）**：**`14/14`**（9 `development` + 5 `validation`，覆盖 9/9 协议-阶段格），仅证明注册支撑域内存在可行解，不计入零泄漏独立验证；③ **零泄漏独立验证（`inference_kind="holdout_prediction"`, `terminal_observation_used=false`, `fit_replay_only=false`）**：同一 `validation` 24 区间子集对照——**v1（`53815_[0-23]`，[规格](../../model/7D/joule_mj1_mscc_7d_conditional_dev_frozen_v1/predictor_spec.json) · [结果](joule_mj1_mscc_capacity_acceptance/n8_s44_holdout_validation_runs)）`10/24`（中位数 `7.48`、MAE `12.84 mAh`）**、**v2（`53839_[0-23]`，[规格](../../model/7D/joule_mj1_mscc_7d_conditional_dev_frozen_v2/predictor_spec.json) · 结果（已清理））`4/24`（`23/24` 完整轨迹，中位数 `12.99`、MAE `19.12 mAh`）**、**v3（`53863_[0-23]`，[规格](../../model/7D/joule_mj1_mscc_7d_conditional_dev_frozen_v3/predictor_spec.json) · 结果（已清理））`9/24`（`24/24` 完整且单调净降，26 份 JSON 逐字节复现，中位数 `7.59`、MAE `13.50 mAh`，起点误差 MAE 降至 `0.56 mAh`）**；全量 324 区间分母下冻结 v3 独立通过 `9/324`，`test` 保持封存。
  - **`(D, 200)` `cell_13/RPT200→300`（`development`）**（`53290–53292`）：`4/16` 核内粒子（最优 `-0.403 mAh`），`run-one` `53292` 热加载 `+0.564 mAh`、终点 **`+0.423 mAh`**、`Q0=3.099738 → Q100=3.055051 Ah`、最大上跳 `-0.4079 mAh`（[池汇总](joule_mj1_mscc_capacity_acceptance/diagnostic/cell_13_rpt_200_300_n8_s44_tail_seed3027_16/fit_replay_summary.json) · [run-one](joule_mj1_mscc_capacity_acceptance/n8_s44_fit_replay_runs/joule_mj1_cell_13_rpt_200_300/adjacent_rpt_mscc_summary.json)）。
  - **`(D, 300)` `cell_4/RPT300→400`（`development`）& `cell_49/RPT300→400`（`validation`）**（`53373–53375` & `53589–53591`）：`cell_4` `4/16` 核内粒子（最优 `-1.014 mAh`），`run-one` `53375` 热加载 `+0.664 mAh`、终点 **`+1.921 mAh`**、`Q0=3.094102 → Q100=3.046721 Ah`、最大上跳 `-0.4014 mAh`（[池汇总](joule_mj1_mscc_capacity_acceptance/diagnostic/cell_4_rpt_300_400_n8_s44_tail_seed3104_16/fit_replay_summary.json) · [run-one](joule_mj1_mscc_capacity_acceptance/n8_s44_fit_replay_runs/joule_mj1_cell_4_rpt_300_400/adjacent_rpt_mscc_summary.json)）；`cell_49` `4/16` 核内粒子（最优 `+0.839 mAh`），`run-one` `53591` 热加载 `-2.430 mAh`、终点 **`+0.839 mAh`**、`Q0=3.060572 → Q100=3.024713 Ah`、最大上跳 `-0.1744 mAh`（[池汇总](joule_mj1_mscc_capacity_acceptance/diagnostic/cell_49_rpt_300_400_n8_s44_tail_seed3149_16/fit_replay_summary.json) · [run-one](joule_mj1_mscc_capacity_acceptance/n8_s44_fit_replay_runs/joule_mj1_cell_49_rpt_300_400/adjacent_rpt_mscc_summary.json)）。
  - **`(D, 400)` `cell_77/RPT400→500`（`development`）、`cell_8/RPT400→500`（`development`）& `cell_5/RPT400→500`（`validation`）**（`52311/52513` & `53254–53256` & `53586–53588`）：分别获 `1/32`（`-2.948 mAh`）、`5/16`（最优 `-0.245 mAh`）与 `5/16`（最优 `+0.069 mAh`）核内粒子，`run-one` `52513` / `53256` / `53588` 终点分别为 **`−2.948 mAh`**、**`+2.867 mAh`** 与 **`+2.801 mAh`**（[cell_77 run-one](joule_mj1_mscc_capacity_acceptance/n8_s44_fit_replay_runs/joule_mj1_cell_77_rpt_400_500/adjacent_rpt_mscc_summary.json) · [cell_8 run-one](joule_mj1_mscc_capacity_acceptance/n8_s44_fit_replay_runs/joule_mj1_cell_8_rpt_400_500/adjacent_rpt_mscc_summary.json) · [cell_5池汇总](joule_mj1_mscc_capacity_acceptance/diagnostic/cell_5_rpt_400_500_n8_s44_tail_seed3305_16/fit_replay_summary.json) · [cell_5 run-one](joule_mj1_mscc_capacity_acceptance/n8_s44_fit_replay_runs/joule_mj1_cell_5_rpt_400_500/adjacent_rpt_mscc_summary.json)）。
  - **`(M, 200)` `cell_2/RPT200→300`（`development`）& `cell_5/RPT200→300`（`validation`）**（`53272–53274` & `53583–53585`）：`cell_2` `5/16` 核内粒子（最优 `-0.210 mAh`），`run-one` `53274` 热加载 `+2.151 mAh`、终点 **`+2.349 mAh`**、`Q0=3.138355 → Q100=3.098127 Ah`、最大上跳 `-0.3367 mAh`（[池汇总](joule_mj1_mscc_capacity_acceptance/diagnostic/cell_2_rpt_200_300_n8_s44_tail_seed3029_16/fit_replay_summary.json) · [run-one](joule_mj1_mscc_capacity_acceptance/n8_s44_fit_replay_runs/joule_mj1_cell_2_rpt_200_300/adjacent_rpt_mscc_summary.json)）；`cell_5` `4/16` 核内粒子（最优 `+0.740 mAh`），`run-one` `53585` 热加载 `-2.945 mAh`、终点 **`+0.740 mAh`**、`Q0=3.125887 → Q100=3.084011 Ah`、最大上跳 `-0.3075 mAh`（[池汇总](joule_mj1_mscc_capacity_acceptance/diagnostic/cell_5_rpt_200_300_n8_s44_tail_seed3105_16/fit_replay_summary.json) · [run-one](joule_mj1_mscc_capacity_acceptance/n8_s44_fit_replay_runs/joule_mj1_cell_5_rpt_200_300/adjacent_rpt_mscc_summary.json)）。
  - **`(M, 300)` `cell_1/RPT300→400`（`development`）**（`53376–53378`）：`4/16` 核内粒子（最优 `-0.821 mAh`），`run-one` `53378` 热加载 `+0.702 mAh`、终点 **`+1.384 mAh`**、`Q0=3.106035 → Q100=3.063445 Ah`、最大上跳 `-0.3743 mAh`（[池汇总](joule_mj1_mscc_capacity_acceptance/diagnostic/cell_1_rpt_300_400_n8_s44_tail_seed3101_16/fit_replay_summary.json) · [run-one](joule_mj1_mscc_capacity_acceptance/n8_s44_fit_replay_runs/joule_mj1_cell_1_rpt_300_400/adjacent_rpt_mscc_summary.json)）。
  - **`(M, 400)` `cell_1/RPT400→500`（`development`）**（`53409–53411`）：`3/16` 核内粒子（最优 `+1.469 mAh`），`run-one` `53411` 热加载 `+1.056 mAh`、终点 **`+3.262 mAh`**、`Q0=3.072745 → Q100=3.031475 Ah`、最大上跳 `-0.3680 mAh`（[池汇总](joule_mj1_mscc_capacity_acceptance/diagnostic/cell_1_rpt_400_500_n8_s44_tail_seed3201_16/fit_replay_summary.json) · [run-one](joule_mj1_mscc_capacity_acceptance/n8_s44_fit_replay_runs/joule_mj1_cell_1_rpt_400_500/adjacent_rpt_mscc_summary.json)）。
  - **`(H, 200)` `cell_19/RPT200→300`（`development`）**（`53412–53414`）：`3/16` 核内粒子（最优 `+0.101 mAh`），`run-one` `53414` 热加载 `+0.956 mAh`、终点 **`+3.587 mAh`**、`Q0=3.120306 → Q100=3.069294 Ah`、最大上跳 `-0.3743 mAh`（[池汇总](joule_mj1_mscc_capacity_acceptance/diagnostic/cell_19_rpt_200_300_n8_s44_tail_seed3119_16/fit_replay_summary.json) · [run-one](joule_mj1_mscc_capacity_acceptance/n8_s44_fit_replay_runs/joule_mj1_cell_19_rpt_200_300/adjacent_rpt_mscc_summary.json)）。
  - **`(H, 300)` `cell_26/RPT300→400`（`validation`）& `cell_18/RPT300→400`（`development`）**（`53592–53594` & `53415`/`53580`）：`cell_26` `3/16` 核内粒子（最优 `-0.230 mAh`），`run-one` `53594` 热加载 `-1.586 mAh`、终点 **`+3.839 mAh`**、`Q0=3.073064 → Q100=3.038566 Ah`、最大上跳 `-0.2775 mAh`（[池汇总](joule_mj1_mscc_capacity_acceptance/diagnostic/cell_26_rpt_300_400_n8_s44_tail_seed3126_16/fit_replay_summary.json) · [run-one](joule_mj1_mscc_capacity_acceptance/n8_s44_fit_replay_runs/joule_mj1_cell_26_rpt_300_400/adjacent_rpt_mscc_summary.json)）；`cell_18` 两轮 `seed=3118/3218` 均 `16/16` 完成且 `16/16` 单调净降，最优 `cand 20015` 终点误差由 `+7.469 mAh` 收敛至 **`+5.692 mAh`**（[seed3118池汇总](joule_mj1_mscc_capacity_acceptance/diagnostic/cell_18_rpt_300_400_n8_s44_tail_seed3118_16/fit_replay_summary.json) · [seed3218池汇总](joule_mj1_mscc_capacity_acceptance/diagnostic/cell_18_rpt_300_400_n8_s44_tail_seed3218_16/fit_replay_summary.json)）。
  - **`(H, 400)` `cell_15/RPT400→500`（`development`）& `cell_45/RPT400→500`（`validation`）**（`53418–53420` & `53670–53672`）：`cell_15` `1/16` 核内粒子（`+3.526 mAh`），`run-one` `53420` 热加载 `+0.547 mAh`、终点 **`+3.526 mAh`**、`Q0=3.026244 → Q100=2.972485 Ah`、最大上跳 `-0.4456 mAh`（[池汇总](joule_mj1_mscc_capacity_acceptance/diagnostic/cell_15_rpt_400_500_n8_s44_tail_seed3115_16/fit_replay_summary.json) · [run-one](joule_mj1_mscc_capacity_acceptance/n8_s44_fit_replay_runs/joule_mj1_cell_15_rpt_400_500/adjacent_rpt_mscc_summary.json)）；`cell_45` `15/16` 完成且 `15/15` 单调净降（`3/16` 核内粒子，最优 `-0.812 mAh`），`run-one` `53672` 热加载 `+1.977 mAh`、终点 **`+4.265 mAh`**、`Q0=3.018589 → Q100=2.971836 Ah`、最大上跳 `-0.3977 mAh`（[池汇总](joule_mj1_mscc_capacity_acceptance/diagnostic/cell_45_rpt_400_500_n8_s44_tail_seed3145_16/fit_replay_summary.json) · [run-one](joule_mj1_mscc_capacity_acceptance/n8_s44_fit_replay_runs/joule_mj1_cell_45_rpt_400_500/adjacent_rpt_mscc_summary.json)）。

- `N5` 多圈前推诊断（`cell_13/RPT200→300` Track A 与 `cell_2/RPT200→300` `seed7` 固定池 `40–47`）：`N5` 将热加载误差分别收敛至 `−0.263 mAh` 与 `−1.667 mAh`，并将后续满充准备引入的 Cycle-0 `Q0` 跳变由 `Model I` 的 `+64.81 / +211.55 mAh` 分别降至 `+8.25 / +18.24 mAh`（降幅 `8×–11×`）；但 `draw0` 落在低固相扩散分支（`log10 D_s_n ≈ −14.5`, `log10 D_s_p ≈ −15.2`），导致所有算例均在第 1 圈 `1C` 返回 `10% SOC` 前触及 `2.5 V`（`protocol_infeasible`）。见 c13 诊断（已清理） · c2 诊断（已清理）。
- [验收入口](../../scripts/joule_mj1_mscc_capacity_acceptance.py) 的 `prepare --split all` 保留 324 区间清单并写出 405 端点清单；全量构建与聚合均核验 canonical 实际键集，而非以 27/33/21 等小组数代替。已有 135 个同相位检查点。`run-one` 要求显式区间 7D 后验，校验 interval key 和四段动作；整芯 test 仅接受冻结预测结果并拒绝终点观测泄漏。缺键、未运行和失败项均保留在汇总中。定向验收测试已通过，`pp` 下编译通过。
- 405 个端点当前汇总覆盖全部唯一键及所有 `123` 个非留出可测端点（Model I）：**`43/405` 通过**（`development 25/90`、`validation 18/33`）、`80` 项容量失败（`65/90` dev + `15/33` val）、`12` 项留出未尝试（`cell 22, 43, 66`）、`266` 项缺检查点、`4` 项缺观测。[完整汇总](joule_mj1_mscc_capacity_acceptance/endpoint_reload_summary.json)；验证集 `33` 端点对照下 Model G 为 `19/33`（无后期系统性负偏，Model G 对照（已清理））。
- 双来源 101 点趋势分辨率标定已完成：修复 `calibrate_resolution` 兼容 `discharge_capacity_values_ah`（`20 passed`），并以 MDH `cell_13/RPT200→300`（`50421`）与 `c11` 实跑的 MSCC `cell_5/RPT200→300`（`50555`，`Q0=3.23404 Ah`、`Q100=3.22364 Ah`、`−10.394 mAh`、最大上跳 `−0.030 mAh`）合并写入 [resolution.json](joule_mj1_mscc_capacity_acceptance/resolution.json)（`resolution_ah = 0.0`）。
- 单核实跑 `50127`（cell8/RPT200）和 `50129`（cell8/RPT300）使用冻结多 RPT 11D draw0，误差为 `−258.208` / `−235.428 mAh`；`50130` 是同一 RPT300 targeted importance-weighted 诊断，`−13.313 mAh`，仍单独记录。另有 Model I `cell20/RPT200` `+28.243 mAh`、development `cell1/RPT200` `−6.214 mAh` 两项失败，以及 development `cell2/RPT200` `−4.520 mAh` 一项通过。RPT200（已清理） · 默认模型RPT300（已清理） · targeted候选RPT300（已清理） · cell1（已清理） · cell2（已清理）
- Model I 的 validation `cell38/RPT300` 与 `RPT400` 固定 draw0 分别通过重载门槛 `−1.742`、`−4.402 mAh`。两个相邻区间的 8 个注册 7D 粒子全部完成固定尝试后，`RPT300→400` 和 `RPT400→500` 的同区间 fit-replay 均无支持粒子；前一段仅 3 项走到首圈，后一段 8 项全部走到首圈，首圈均在 1C 返回 10% SOC 前触发 2.5 V。没有百圈或终点 RPT 预测，因此没有写出 7D 后验。300→400候选与摘要（已清理） · 400→500候选与摘要（已清理）
- Model G `cell12/RPT200` 既有热加载通过误差 `−0.675 mAh`；该区间的 8 个固定 7D 候选均完成重载和准备，但首圈全部 IDAKLU 求解失败，未完成百圈。开发结果（已清理）
- Model G `cell73/RPT200`（热加载 `+3.177 mAh`）的 8 个固定 7D 粒子均完成准备，但首圈均 IDAKLU 求解失败，无支持后验。开发结果（已清理）
- Model G `cell12/RPT300` 固定候选池 `368–375` 已终结。唯一完成 100 圈和终点 RPT 的候选 369，11D 重载误差 `−0.675 mAh`、终点误差 `+92.111 mAh`；最大上跳 `0.043 mAh` 超过重复分辨率 `0`，趋势也不通过。其余候选在第 4–94 圈间求解、边界或协议失败；汇总无支持粒子。开发汇总（已清理） · 开发记录（已清理）
- Model F `cell73/RPT300→400` 八个固定候选已终结且无支持粒子；候选 2312 因负镀锂库存拒绝，其余候选无完整区间。结果（已清理）
- Model F `cell73/RPT400→500`（起点热加载 `+2.364 mAh`）的 8 个固定候选已终结。候选 2320/2325/2326 完成 100 圈与完整终点 RPT，但容量序列只有 92/101、88/101、97/101 点；终点容量误差为 `+45.692`、`+36.100`、`+56.704 mAh`，均超限。其余 5 个在第 23/42/69/53/45 圈失败。固定池无支持粒子、未生成 7D 后验；缺点导致不能判完整逐圈趋势。fit-replay汇总（已清理） · 开发记录（已清理）
- Development 同区间固定7D fit replay：cell2/RPT200→300 的 7 个完整终点绝对误差为 `208.823–264.436 mAh`；cell13/RPT200→300 的8个完整终点误差为 `106.163–115.010 mAh`，其中5个容量序列趋势通过。两池均无 `<5 mAh` 支持粒子，未生成后验；结果属于拟合回放，不是留出预测。cell2汇总（已清理） · cell13汇总（已清理）
- 其余已终结的开发固定池均无支持后验：多数组在首圈于返回10% SOC前到达2.5V，少数为求解失败。没有终端预测的池由汇总器保持终点参照未读；每个池的候选ID、动作和失败轨迹见对应 `development_*_fit_replay/README.md`，例如 cell14（已清理）、cell24（已清理）、cell25（已清理）。
- cell13/RPT200→300 的动作匹配 Track A 拟合回放：32/32个粒子完成，RPT300容量误差 `+77.084–+115.087 mAh`，无样本小于5 mAh；聚合 ESS=`1.001`并重采样，只用终点容量似然且噪声未由硬件标定。固定 draw0 的单核 `run-one`（`50421`）起点误差 `−2.982 mAh`，完成100圈和完整终点RPT；终点容量误差 `+75.609 mAh`，未通过5 mAh。101点趋势 `Q0=3.169158 Ah`、`Q100=3.130238 Ah`、最大上跳 `−0.324 mAh`；本次局部分辨率为 `0 mAh`，单调和下降门通过。该结果使用了被评分终点作7D拟合，单独标为 `diagnostic`，不是独立预测；全局双来源分辨率和全芯留出仍待完成。见[Track A拟合回放](joule_mj1_mscc_capacity_acceptance/development_cell13_rpt200_300_track_a_fit_replay/README.md)。
- 注册7D物理域诊断 `seed2027` 32个新固定候选（`50422–50474`）及汇总 `50475` 已全部终结：`30/32` 完成100圈与完整终点RPT，`2` 个分别在第36圈（`10000`）和第99圈（`10026`）`boundary_rejected`；**`0/32` 达标 `<5 mAh`**（误差 `+72.887` 至 `+115.224 mAh`；`20/30` 单调、`29/30` 净下降），`posterior_status="no_supported_prior_particle"`。原因已确认：`Model I draw 0` 在 `cell_13/RPT200` 选中平衡 OCV `4.1447 V`，令满充准备后 `Q0` 较热加载跳增 `+64.81 mAh`（`3.10435 → 3.16916 Ah`）。诊断汇总（已清理） · 诊断设计（已清理）
- Slurm 50386 曾重复执行已有 cell21/RPT300 draw0 热加载；误差仍为 `−7.377 mAh`，唯一键汇总只计一行。现 `run-one` 对已存在输出目录立即拒绝，并有定向回归测试。
- RPT100 补充调查：本地 405 端点清单中没有同相位检查点，relaxation CSV 仅含脉冲后的局部静置电压。公开数据页说明包含分 SOC relaxation 电压响应与 retention 数据，没有提供可重建老化隐藏状态的完整历程。应向数据作者索取归档 RPT100 原生检查点；若无，则需索取从电芯准备/老化到 RPT100 的完整控制器时序、边界和静置记录。仅用 Q–V、M/D/H 标签或局部 relaxation 不能还原原生状态。[本地数据规范](../../data/LG_MJ1/AGENTS.md) · [Mendeley 数据页](https://data.mendeley.com/datasets/p5vbbytz3x/1)
- 诊断 `50045/50046` 的两个模型 I 算例均在第 1 圈触发 2.5 V，先于回到 10% SOC。首次第 0 圈测量还暴露了底层 RPT 状态识别缺陷，故 `50047` 没有产出 101 点分辨率标定。[Joule 诊断](joule_mj1_mscc_capacity_acceptance/diagnostic/mdh_cell_73_rpt_200_300/continuation_summary.json) · [P2D 诊断](joule_mj1_mscc_capacity_acceptance/diagnostic/mscc_cell_5_rpt_200_300/continuation_summary.json)
- 修复后复用 `47423` 的 `cell_8/RPT200` 输入做单圈实算 `50048`，测得第 0、1 圈容量为 3.1252242188、3.1252111310 Ah，各自两次同态测量完全一致。第 0 圈执行名义 0.1C 段，末圈完整 RPT 的同态复测与正式导出容量一致。该作业验证测量路径和跨阶段交接，百圈分辨率标定仍待双来源实算。容量测量（已清理） · 终点 RPT（已清理）
- 模型 I 仅改用重要性加权，`49990` 完成 16,000 次训练更新，`50037` 的 33 个单核 P2D 回放全部完成，严格小于 5 mAh 为 **4/33**（Joule 2/9，同协议 P2D 2/24）。容量绝对误差中位 8.97 mAh、最大 17.30 mAh。大报告已无损压缩并校验解压内容，单因素训练包装器归档到本次实验目录。常规训练沿用既有 CLI 和相应配置。训练报告（已清理） · 验证汇总（已清理） · 归档复现入口（已清理）
- 仅 R2（`50082_1`）和电压分支 dropout 0.15（`50083_2`）均完成数据装载，训练中的验证损失计算在 proposal 校正的后验样条逆采样触发判别式断言，退出码均为 1。两组均未产出权重或验证回放。单核数值对照用有限正斜率构造出 float32 原始判别式 −0.0625、等价稳定表达式 +0.04121，说明舍入抵消能触发该断言。实际失败批次的张量未保存，NaN 和训练发散仍需排查。[R2 traceback](../../slurm_logs/jmj1_p2_target_r2_only-50082_1.err) · [dropout traceback](../../slurm_logs/jmj1_p2_target_v_dropout_015-50083_2.err)
- proposal-CV 的实际 nflows 回归先复现 float32 逆样条异常，再用同一输入和同一参数局部 float64 重算。非有限结果保留失败，回归核对重复抽样结果和模型参数。定向测试 10 项通过。`50114` 重验旧模型 I 的真实 `draw 0`，11 个坐标与档案逐值一致。随后已在 GPU 完成原两项崩溃配置的重训与 33 点验证回放：`r2_only`（`50553` + `50556`）通过 **`7/33`**（MDH `1/9`、MSCC `6/24`，中位绝对误差 `12.71 mAh`），`v_dropout_015`（`50552` + `50557`）通过 **`6/33`**（MDH `2/9`、MSCC `4/24`，中位 `8.37 mAh`），均未超越 G/I 的 `23/33`，且原始后验落出联合物理域比例仍高（`37.5%–100%`）。[回归测试](../../tests/test_joule_mj1_endpoint_sbi_phase2.py) · [既有抽样复核](../../slurm_logs/jmj1_legacy_draw_check-50114.out) · r2_only 汇总（已清理） · v_dropout_015 汇总（已清理）
- 两锚点 7D 研究（`49992`、`50032`）以 40 为分母，21 个完成百圈，17 个在起点 RPT 放电失败，2 个任务被 SIGKILL 且无样本文件。可用恢复证据为 `cell_8` 三个成对维度，归一化 SNR 最大约 0.00714，五个盲合成真值的诊断恢复均未优于先验众数。`cell_33` 中心点失败，无法构造同态差分。支持维度仍按现有 Track A 与注册先验处理。[试验设计](joule_mj1_mscc_7d_recovery/precheck_design.json) · [固定分母汇总](joule_mj1_mscc_7d_recovery/precheck_summary.json)

对 `cell_73/RPT200` Joule 与 `cell_5/RPT200` 合成 MSCC 的早停，固定检查点、各自 7D、参考和动作，沿用 `50045/50046` 原始纯 `draw 0` 作对照。下表列出实际 0.1C 重载的有符号误差和第一圈 1C 返回状态。新增八次 P2D 作业均为单核。

| 11D 对照 | Joule `cell_73` | 合成 MSCC `cell_5` |
| --- | --- | --- |
| 原始纯 `draw 0` | −1.25 mAh，22.48% SOC 触发 2.5 V | +0.55 mAh，22.03% SOC 触发 2.5 V |
| 仅正极固相扩散设为先验对数中点 −13 | −0.93 mAh，22.48% SOC 截止 | +0.86 mAh，22.02% SOC 截止 |
| 仅负极固相扩散设为先验对数中点 −13 | +27.87 mAh，完成首圈 | +28.77 mAh，完成首圈 |
| 固定负极扩散，按锂量估算调低负极初始化学计量 `theta_n` | +17.11 mAh，完成首圈 | +17.56 mAh，完成首圈 |
| 同一维度按前两次重载结果作一步割线校正 | **+0.072 mAh**，10% SOC 返回时 3.3516 V | **−0.458 mAh**，10% SOC 返回时 3.3492 V |

最后一行的坐标均通过注册联合物理域检查。该对照使用已知起点容量，证实两例存在热加载小于 5 mAh 且完成首圈的解。纯 `draw 0` 验收和百圈演化另行验证。正极对照（已清理） · 负极对照（已清理） · 初始锂量对照（已清理） · 联合可行性（已清理）

### 两例百圈起终点对照

作业 `50117`（Joule `cell_73`, `c10`）与 `50118`（合成 MSCC `cell_5`, `c11`）分别固定上表最后一行的 11D、各自 7D、原生检查点与动作，每个任务一核，两例均完成 100/100 圈及末圈完整名义 RPT。通过 `run_start_only_capacity_measurement=True` 只记录第 0 和第 100 圈的名义 0.1C 容量。终点容量预测落盘后才读取各自参照。

| 对照 | 热加载有符号误差 | Q0 [Ah] | Q100 [Ah] | 参照终点 [Ah] | 仿真净变化 [mAh] | 参照净变化 [mAh] | 终点有符号误差 [mAh] |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Joule cell_73（已清理） | +0.072 mAh | 3.13150 | 3.12743 | 3.01984 | −4.07 | −79.46 | +107.60 |
| 合成 MSCC cell_5（已清理） | −0.458 mAh | 3.23300 | 3.22298 | 3.18758 | −10.03 | −6.98 | +35.40 |

热加载门槛比较直接放电回放与 RPT200 的参照 0.1C 放电容量，两例均通过。终点门槛比较百圈后 RPT300 的预测 0.1C 放电容量与 RPT300 参照，两例均超限。准备到 10% SOC 后在分叉上测得的 `Q0` 只用于 `Q100 − Q0` 和逐圈容量演化诊断。

两项差值可用于拆解终点误差，即 `Q0 − Q_ref,start_rpt` 和 `(Q100 − Q0) − (Q_ref,end_rpt − Q_ref,start_rpt)`。合成组分别为 +38.45 和 −3.05 mAh，Joule 组为 +32.21 和 +75.39 mAh。第一项是测量基线差，第二项是两段净变化的差，两项仅作诊断。Joule 老化采用 M/D/H 到 MSCC 的改写。两点证明这两个仿真区间的净下降，逐圈单调性和冻结模型的留出验收仍待验证。Joule 容量测量（已清理） · 合成 MSCC 容量测量（已清理）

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
4. **2026-11-27 Issue #30 阶段收口清理（共释放 `16.91 GiB`、`179,490` 冗余文件 + 23 座历史临时 worktree）**：经逐项归属与代码/测试依赖核查后移除 195 个已取代探索/中间目录与 11,264 个 `<54166` 过期 Slurm 日志，包括 74 个 Nov 20–21 旧 `Model I/G/F` `development_cell*` 目录、30 个已淘汰 `endpoint_reload_model_{g,n1..n7,n8,n8_s1106,n9..n15}*` 目录、`n8_s44_holdout_validation_runs_{v2,v3}` 与对应旧后验、`n8_s44_holdout_transfer_runs`、11 个已取代 `diagnostic*` 早期目录、45 个已淘汰 `joule_mj1_phase2_ablation/` 子目录、`joule_mj1_phase2_targeted/` 以及 28 个已淘汰 `model/11D/joule_mj1_phase2_*` 消融权重；**完整保留**全部活跃科学证据与依赖（16 个 `v5_rpt` 训练池、`v1/v4_rpt/v4_ret/v5_rpt` 验证回放、`N8` 四组活跃 `endpoint_reload` 与 6 份汇总 JSON、`c1a/c1b/d1b/d4a/c2_dev_4fold_cv`、`phase2_mscc_chains`/`phase2_pools`/`phase2_r2_pools`、`mscc_cell_5_rpt_200_300`、`development_cell13_rpt200_300_track_a_fit_replay`、`model/11D/{SBI_0.1C,endpoint_sbi_deepened,endpoint_sbi_multi_rpt_deepened,joule_mj1_phase2_n8_r1r2_atomic_svd10_s1,c2_dev_4fold_cv}` 及全部文档引用日志）。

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
