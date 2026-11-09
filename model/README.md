# model/ 模型文件

训练后的模型权重集中放在这里，便于推理和后续开发；训练日志、逐轮损失、配置快照仍在 `results/` 对应训练目录。

## 11D（SBI_0.1C）

| 文件 | 说明 | 加载 |
| --- | --- | --- |
| `11D/SBI_0.1C/estimator.pt` | 200D→11D SNPE/NSF 权重 | `Sbi0p1cPosterior.load(results/11D/training, config)` 默认读取 |
| `results/11D/training/estimator_spec.json` | 网络结构 | 与权重配套 |

`estimator.pt` 的权重取自训练第 200 轮的 `network_state_dict`，与最终发布权重一致；原 `results/11D/training/estimator.pt` 在 2026-11-07 目录迁移时移入本目录。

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
