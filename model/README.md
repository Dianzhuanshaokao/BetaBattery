# model/ 模型文件

训练后的模型权重集中放在这里，便于推理和后续开发；训练日志、逐轮损失、配置快照仍在 `results/` 对应训练目录。

## 11D（SBI_0.1C）

| 文件 | 说明 | 加载 |
| --- | --- | --- |
| `11D/SBI_0.1C/estimator.pt` | 200D→11D SNPE/NSF 权重 | `Sbi0p1cPosterior.load(results/11D/training, config)` 默认读取 |
| `results/11D/training/estimator_spec.json` | 网络结构 | 与权重配套 |

`estimator.pt` 的权重取自训练第 200 轮的 `network_state_dict`，与最终发布权重一致；原 `results/11D/training/estimator.pt` 在 2026-11-07 目录迁移时移入本目录。

## 11D（固定endpoint与共享388D条件后验）

| 工件 | 配套材料与加载 |
| --- | --- |
| [47593，共享12-cell 388D模型](11D/endpoint_sbi_shared_cross_cell_12cell/README.md) | 200D Q–V + 训练cell等权标准化188D完整原生条件（2000次Adam更新、seed 0、CPU）；spec同目录，训练/分组评估报告与输入索引在[对应结果目录](../results/MSCC/endpoint_sbi_shared_cross_cell_12cell/README.md) |
| [47605，188D噪声阈值消融](11D/endpoint_sbi_shared_ablation_noise_floor_188d/README.md) | 同12×1000池（2000次更新，CUDA），新增 `std <= 1e-10` 近常量屏蔽（`near_const=6`）；val/test NLL 由 `66.89/49.78` 降至 `23.60/27.28`，结果见[消融结果](../results/MSCC/endpoint_sbi_shared_ablation_noise_floor_188d/README.md) |
| [47605，SVD秩-5条件投影消融](11D/endpoint_sbi_shared_ablation_svd_rank5/README.md) | 同12×1000池（2000次更新，CUDA），近常量屏蔽后经训练集 SVD rank-5 投影（`condition_dim=5`）；val/test NLL 降至 `12.1337/13.4604`，结果见[消融结果](../results/MSCC/endpoint_sbi_shared_ablation_svd_rank5/README.md) |
| 47605，测试电芯150样本微调（`cell_22/43/66`） | 基于 `svd_rank5` 在各测试电芯互斥 150 条合成样本微调 80 步（[cell_22](11D/endpoint_sbi_shared_ablation_svd_rank5_ft_cell_22/README.md)、[cell_43](11D/endpoint_sbi_shared_ablation_svd_rank5_ft_cell_43/README.md)、[cell_66](11D/endpoint_sbi_shared_ablation_svd_rank5_ft_cell_66/README.md)）；held-out NLL 分别降至 `2.2361 / 2.5221 / 2.4877`，非参数真值结论 |
| `47683–47695`，端点深化系列（`11D/endpoint_sbi_deepened/`） | 含 zero-shot 优胜冻结模型 [stage1b_svd2_w_n015_d01](../results/MSCC/endpoint_sbi_deepened/stage1b_svd2_w_n015_d01/evaluation_report.json)（白化 SVD 秩-2 + 条件噪声 `0.15` + dropout `0.1`，`val=1.4365 / test=1.5232`、测试芯 `0.1C` 回放均值 `35.54 mV`）及 3 种子 × 3 测试芯微调优胜 `stage3_emb_full_n150_seed{0,1,2}_cell_{22,43,66}`（`N=150` `embedding_only` 测试集 `1.3306±0.0479`、P2D 回放均值 `33.15 mV`、`std 4.94 mV`）；完整实验与 P2D 回放证据见 [MSCC结果索引](../results/MSCC/README.md) |

`47593`（`endpoint_sbi_shared_cross_cell_12cell`）基于固相空间积修复后的12×1000池（`11,630 / 12,000`成功：`train 5,823 / validation 2,892 / test 2,915`）训练，按`EndpointSbiPosterior.load(model_dir, prior_config)`加载并在推理前经`spec["condition_scaler"]`标准化188D条件；其在训练cell上pairwise NLL为`1.4944`，而跨cell未见电芯`validation 66.8873`、`test 49.7800`仍差于先验基线`6.0572`，仅作为修复后跨cell共享基线，不构成科学验收或参数真值结论。

2026-11-16 清理删除了修复前旧 200D 单芯诊断权重 `endpoint_sbi_epochs_five_thousand_47042` / `endpoint_sbi_epochs_two_thousand_47045`（曾纳入 Git，恢复见提交历史）以及 `endpoint_sbi_deepened/` 中 `206` 个淘汰中间网格/微调目录（仅保留优胜 `stage1b_svd2_w_n015_d01` 与 `stage3_emb_full_n150_seed*_cell_*`）。标准 `SBI_0.1C` 恒定 SEI 快照模型是独立入口，未使用 endpoint handoff 映射。

## 7D（相邻 RPT 区间共享模型，experimental）

| 文件 | 说明 | 状态 |
| --- | --- | --- |
| `7D/joule_mj1_7d_interval_model_corrected/estimator_state.pt` | 修复 source 对齐后的共享 SNPE-C/NSF 区间模型 | 2540 行、best epoch 8；无 7D 参数真值，**不用于宣称参数正确** |

2026-11-09 清理删除了旧 GP/MCMC 线的 `7D/40543_40614_splitA_t54/{low,base,high}.pt`、`7D/invalid_epoch1_40511/{low,base,high}.pt` 与未修正的 `7D/joule_mj1_7d_interval_model/`。前两组权重曾纳入 Git，恢复：`git checkout <parent> -- <path>`；未修正的 `joule_mj1_7d_interval_model/` 未纳入 Git，不可恢复。

### 加载

`calibration.joule_mj1_7d_interval_model.load_interval_posterior(...)` 读取 `estimator_state.pt` 与 `x_scaler.npz`；`construction_theta.npy`/`construction_x.npy` 只用于重建网络结构。当前条件特征轴由权威 `interval_index.json` 的 `feature_names` 决定，`artifact.json` 记录训练参数与数据行数。

## 约定

- 模型文件只在这里保留一份；`results/` 的训练目录不复制权重。
- 新训练运行写 `model/<domain>/<run>/`，运行名与 `results/<domain>/training/<run>/` 一致。
- 不覆盖已有模型；需要重训时使用新的运行名。
