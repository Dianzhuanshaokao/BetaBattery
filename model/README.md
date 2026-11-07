# model/ 模型文件

训练后的模型权重集中放在这里，便于推理和后续开发；训练日志、逐轮损失、配置快照仍在 `results/` 对应训练目录。

## 11D（SBI_0.1C）

| 文件 | 说明 | 加载 |
| --- | --- | --- |
| `11D/SBI_0.1C/estimator.pt` | 200D→11D SNPE/NSF 权重 | `Sbi0p1cPosterior.load(results/11D/training, config)` 默认读取 |
| `results/11D/training/estimator_spec.json` | 网络结构 | 与权重配套 |

`estimator.pt` 的权重取自 `results/11D/training.progress/checkpoint.pt` 的 `network_state_dict`（第 200 轮，与最终发布权重一致）；原 `results/11D/training/estimator.pt` 在 2026-11-07 目录迁移时移入本目录。

## 7D（cell 1）

| 文件 | 说明 | 状态 |
| --- | --- | --- |
| `7D/40543_40614_splitA_t54/base.pt` | base 工作误差情景 | 40645 epoch-1 权重；**不可用于科学结论**（#25） |
| `7D/40543_40614_splitA_t54/low.pt` | low 情景 | 同上 |
| `7D/40543_40614_splitA_t54/high.pt` | high 情景 | 同上 |
| `7D/invalid_epoch1_40511/base.pt`、`low.pt`、`high.pt` | 40511 早期训练 | **不可用于科学结论**（#25） |

7D 加载：`calibration.joule_mj1_7d_posterior.load_seven_d_posterior(results/7D/training/40543_40614_splitA_t54/base, config, model_path=model/7D/40543_40614_splitA_t54/base.pt)`；每个情景目录中的 `construction_theta.npy`/`construction_x.npy` 只用于重建网络结构，`metadata.json` 记录训练参数。

## 约定

- 模型文件只在这里保留一份；`results/` 的训练目录不复制权重。
- 新训练运行写 `model/<domain>/<run>/`，运行名与 `results/<domain>/training/<run>/` 一致。
- 不覆盖已有模型；需要重训时使用新的运行名。
