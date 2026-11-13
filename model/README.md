# model/ 模型文件

训练后的模型权重集中放在这里，便于推理和后续开发；训练日志、逐轮损失、配置快照仍在 `results/` 对应训练目录。

## 11D（SBI_0.1C）

| 文件 | 说明 | 加载 |
| --- | --- | --- |
| `11D/SBI_0.1C/estimator.pt` | 200D→11D SNPE/NSF 权重 | `Sbi0p1cPosterior.load(results/11D/training, config)` 默认读取 |
| `results/11D/training/estimator_spec.json` | 网络结构 | 与权重配套 |

`estimator.pt` 的权重取自训练第 200 轮的 `network_state_dict`，与最终发布权重一致；原 `results/11D/training/estimator.pt` 在 2026-11-07 目录迁移时移入本目录。

## 11D（固定endpoint Q–V条件后验）

| 工件 | 配套材料与加载 |
| --- | --- |
| [47042，5000次更新](11D/endpoint_sbi_epochs_five_thousand_47042/README.md) | 唯一`estimator.pt`已从results移动到此；spec/report仍在[原结果目录](../results/MSCC/endpoint_sbi_train_formal1000_47042/README.md)，用`EndpointSbiPosterior.load(result_dir, prior_config, model_path=weight_path)`显式加载 |
| [47045，2000次更新](11D/endpoint_sbi_epochs_two_thousand_47045/README.md) | 权重、spec及完整训练报告同目录，使用`EndpointSbiPosterior.load(model_dir, prior_config)` |

两者使用47040的同一477/54切分、200D Q–V及完整11D目标；本配方每epoch为一次Adam更新，不代表完整遍历训练行。评价与后验候选闭环由[MSCC结果索引](../results/MSCC/README.md)维护，不以训练完成声明参数真值、可辨识性或科学验收。被清理的47039/47041旧诊断权重不恢复为默认模型。

两份endpoint权重训练于handoff初始化顺序修复之前，仅保留为旧forward的描述性工件；不能用于声称修复后原生初值适配或跨cell校准通过。当前尚无共享388D endpoint模型权重。上节标准`SBI_0.1C`恒定SEI快照模型是独立入口，未使用这条endpoint handoff映射。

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
