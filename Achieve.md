# 成果与验证

## 可用基线

**基础MSCC引擎V1已完成开发，可用于既定输入条件下的仿真实验。** 已包含真实11D+7D P2D、准备/SOC计量、四段CC/CV与返回放电、原生续接/分叉、最小Gymnasium及轨迹/失败记录。47012/47013分别完成100/1000圈，证据限于指定输入和单一动作，不扩展为任意场景稳定、EOL或热安全。

端点校准、跨cell泛化及后续学习控制独立推进。研究指标不作为基础引擎门槛；运行保留必要求解/物理/协议及原逐圈锂账检查，单批锂账幅度和累计漂移只记录。稳定要求见[AGENTS](AGENTS.md)，当前待办见[Workthrough](Workthrough.md)。

## 交付入口

| 交付物 | 入口 | 验证范围/限制 |
| --- | --- | --- |
| MSCC引擎、最小环境与CLI | [引擎](src/degradation/joule_mj1_mscc.py)、[环境](src/rl/joule_mj1_mscc_env.py)、[CLI](scripts/joule_mj1_mscc.py) | 五维有单位观测；25°C等温，reward=0禁用；支持任意 `cell_id`、`from_rpt_endpoint` 原生环境接入、`CC+CV` 成对锂账合并及 `0.1C` 终点诊断 |
| 任意相邻RPT热加载MSCC | [模块](src/degradation/joule_mj1_adjacent_rpt_mscc.py)、[CLI](scripts/joule_mj1_adjacent_rpt_mscc.py)、[sbatch](slurm/joule_mj1_adjacent_rpt_mscc.sbatch)、[47423](results/MSCC/47423/continuation_summary.json) | 任意 `(cell_id, start_rpt, end_rpt)`（200→300/300→400/400→500）+ 动作表；`cell_8` RPT200→300 实算 100/100 圈及终点 `0.1C` 完成（`soh_vs_anchor=0.9914`，`source_matched=false`） |
| 长跑与锂账 | [47012](results/MSCC/47012/summary.json)、[47013](results/MSCC/47013/README.md)、[MSCC索引](results/MSCC/README.md) | 100/1000圈完成；100圈全池累计残差−1.478e-9 mol，单批超差可发生，逐圈规则保留 |
| 11D与7D基础 | [11D](results/11D/README.md)、[7D](results/7D/interval_posterior/formal_seed7_corrected/README.md)、[模型](model/README.md) | 401条11D描述性闭环；7D corrected 2540行/best epoch8，仅M/D/H，无参数真值或全范围通过结论 |
| 原生端点映射 | [初始化](src/degradation/joule_mj1_endpoint_initial_state.py)、[runner](src/calibration/joule_mj1_endpoint_sbi_runner.py) | accepted H→eps/theta投影→一次DAE；target identity防重复转移，保留源状态与分账 |
| 完整条件与数据记录 | [condition](src/calibration/joule_mj1_endpoint_sbi_condition.py)、[dataset](src/calibration/joule_mj1_endpoint_sbi_dataset.py)、[sbatch](slurm/joule_mj1_endpoint_sbi_shared_dataset.sbatch) | 188D物理条件；支持 `std<=1e-10` 近常量屏蔽与训练集 SVD rank-5 投影；空间积修复 `12×1000` 池 [11,630/12,000](results/MSCC/endpoint_shared_prior_1000_spatial_product/README.md) |
| 共享跨cell终点模型与消融深化 | [配置](configs/joule_mj1_endpoint_sbi_shared.json)、[模块](src/calibration/joule_mj1_endpoint_sbi_shared.py)、[微调模块](src/calibration/joule_mj1_endpoint_sbi_training.py)、[评价模块](src/calibration/joule_mj1_endpoint_sbi_evaluation.py)、[回放CLI](scripts/joule_mj1_endpoint_posterior_replay.py)、[sbatch](slurm/joule_mj1_endpoint_sbi_shared_ablation.sbatch) | `47593` 基线（val `66.8873`/test `49.7800`）→ `47605` `svd_rank5`（`12.1337`/`13.4604`）→ 白化 SVD 秩-2+条件微扰 `stage1b_svd2_w_n015_d01`（`47683/47686`，zero-shot `val 1.4365 / test 1.5232`）与 `_embedding_net` `N=150` 测试芯微调（`47695`，`1.3306±0.0479`）；真实 `0.1C RPT200` P2D 回放（`47711/47699`，`21/21`）将测试芯均值电压 RMSE 从 `68.38 mV` 降至 `35.54 mV`（zero-shot）/ `33.15 mV`（`emb_full`）；权重置于 [model/11D/](model/README.md) |
| 固定模型评价与旧11D修复 | [评价](scripts/joule_mj1_endpoint_sbi_evaluate.py)、[泛化CLI](scripts/joule_mj1_endpoint_sbi_generalization.py)、[闭环模块](src/calibration/sbi_0p1c_closed_loop.py) | 实际forward语义不匹配则不评分；修复 `sbi_0p1c` 配置键漂移与CUDA查询评价张量设备对齐 |
| 在线Twin与21D强类型合同 | [Twin](src/twin/posterior.py)、[契约](src/lifecycle/contracts.py)、[转移](src/transition_model/model.py)、[集成](src/transition_model/deep_ensemble.py)、[环境](src/rl/env.py)、[RUL特征](src/rul_prediction/features.py) | 粒子似然加权、真实RPT门控、单调锚点钳位、`negative_electrode_potential_v` 与 `21D` 全链路迁移（含 `legacy_v1`/`legacy_22d_v1` 显式迁移）；合成回归与 `47650/47651` 实景 P2D 锚点闭环联调通过 |
| MSCC 7D 可辨识性预检（含单核并行数组） | [模块](src/calibration/joule_mj1_mscc_7d_precheck.py)、[CLI](scripts/joule_mj1_mscc_7d_precheck.py)、[单核数组sbatch](slurm/joule_mj1_mscc_7d_precheck_array.sbatch)、[汇总sbatch](slurm/joule_mj1_mscc_7d_precheck_aggregate.sbatch)、[契约](src/calibration/joule_mj1_7d_mscc_interval_contract.md)、[5c结果](results/MSCC/mscc_7d_precheck_40/precheck_summary.json)、[100c结果](results/MSCC/mscc_7d_precheck_40_100c/precheck_summary.json) | 40 样本零 oracle 预检（5 圈 `47606` 与单核并行 100 圈 `47609/47610`，均 `39/40` 完成）：证明 100 圈将 `sei_lithium_diffusivity` SNR 提升 `5.75×` 至 `1.545`，但 5 个弱退化维仍先验主导、`positive_lam_rate=0`（`parameter_truth_available=false`、`verdict_emitted=false`） |
| MSCC Track A SEI 2D 粒子滤波与实景闭环 | [Track A模块](src/calibration/joule_mj1_mscc_track_a.py)、[CLI](scripts/joule_mj1_mscc_track_a.py)、[worker sbatch](slurm/joule_mj1_mscc_track_a_array.sbatch)、[汇总sbatch](slurm/joule_mj1_mscc_track_a_aggregate.sbatch)、[单测](tests/test_joule_mj1_mscc_track_a.py) | 因子化 Rao-Blackwellized 粒子滤波仅收缩 SEI 两维（有界 2D Liu-West）并冻结 5 维弱先验库；集群 `47650_[0-31] + 47651` 完成 `cell_8` RPT200→300（`47423`）32 粒子 100 圈零 oracle 同化（`32/32`, `ESS=18.464`, SEI `post/prior=0.7285 / 0.6083`, `90% CI` 覆盖目标, 5 弱维 `0.9768–1.0106`, Twin `SOH=89.167%±0.269%`）；仍用未标定尺度（`noise_calibrated_from_hardware=false`） |

## 端点校准与消融证据边界

- [12个source](results/MSCC/endpoint_shared_native/native_checkpoint_index.json)各自100 M及完整RPT200完成；空间积修复后完成 `12×1000` 先验池 [11,630/12,000](results/MSCC/endpoint_shared_prior_1000_spatial_product/README.md)（`train 5,823/6,000`、`val 2,892/3,000`、`test 2,915/3,000`，`370 forward_failed`，`0` 映射或配置错误）。
- 基线 [47593](results/MSCC/endpoint_sbi_shared_cross_cell_12cell/evaluation_report.json) 因仅用精确相等筛常量列、漏过 6 个近常量列及 `6×186` 矩阵精确秩 5 致跨芯 NLL 高达 `66.8873`/`49.7800`。`47605` 与深化实验（`47683–47699`, `47711`）表明：去掉 `+6.573σ` 跨芯外推奇异模态后，纯验证集冻结的 `stage1b_svd2_w_n015_d01` 将 zero-shot `val/test NLL` 降至 `1.4365 / 1.5232`（`raw_phys 0.832–0.885`），冻结主干流仅微调 `_embedding_net` 在独立测试芯 `N=150` 降至 `1.3306±0.0479`；真实 `0.1C RPT200` P2D 回放（`21/21`）将测试芯均值电压 RMSE 从 `68.38 mV` 降至 `35.54 mV`（zero-shot）/ `33.15 mV`（`emb_full`），容量误差降至 `0.05–0.07 Ah`，而从头训练退化至 `86.56 mV`。所有产物均严格标注 `parameter_truth_available=false`、`scientific_acceptance=false`、`verdict_emitted=false`。
- 历史 `47011/47031/47033/47039–47048/47071/47077`、pre-fix `endpoint_shared_prior_1000` / `endpoint_handoff_diagnostic*`、`degradation_priors/` 未跟踪早期缓存、`template/`、`endpoint_sbi_deepened/` 中 `206` 组淘汰网格及被深化系列取代的 `model/11D/endpoint_sbi_shared_*`（`47593`/`47605` 6 组旧权重）均已于 2026-11-16 清理（跟踪元数据、旧权重与旧模板追溯见 Git 历史，[endpoint_rpt200_interval_mean](results/MSCC/endpoint_rpt200_interval_mean/README.md) 因活跃 checkpoint 依赖保留）；发布/微调/使用见 [model/README](model/README.md)，正式运行索引见 [MSCC索引](results/MSCC/README.md) 与 [results索引](results/README.md)。

## 验证与维护

- 定向回归测试覆盖文档布局、Twin 粒子后验、`21D`/特权契约、MSCC 7D 预检（含 `47423` 真机轨迹格式与 `_default_real_engine_builder` 装配校验）、共享 388D 缩放/SVD/训练/评估、相邻 RPT 与 `sbi_0p1c` 配置对齐；具体最新通过记录以每次提交前实测命令输出为准。
- 探索与早期产物清理（`47032/35–37/39/41` 等、2026-11-16 大清理共约 `51.88 GiB`）及阶段四冗余移除均已完成依赖审计，所有正式测试、源 checkpoint、空间积先验池、`47593`/`47605`/`stage1b_svd2_w_n015_d01`/`stage3_emb_full_n150`/21 组 P2D 回放、`47606`/`47609`/`47610`/`47650`/`47651` 产物与保留日志均完整保留。

## 尚未交付

real-cell 端到端 Q–V/参数真值验收；5 圈（`47606`）与 100 圈（`47609/47610`）预检均证实 25 °C MSCC 外部观测下仅 SEI 两维可辨识、5 弱维先验主导，依据 §5.2 冻结全局 Track B（尚无 `model/7D/joule_mj1_7d_mscc_interval_model/`）；belief 实测尺度标定、Transition/SafetyShield/SAC/RUL 全寿命训练与六策略对照。
