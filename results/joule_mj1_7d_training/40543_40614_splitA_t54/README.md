# 7D 训练工件 40645（epoch 1）

**不可用于科学结论。** 作业 40645 在 42 train / 8 validation 候选上训练；early stopping 在 21 轮后恢复 **epoch 1** 权重（`selected_epoch=1`、`last_epoch_weights_kept=false`）。验证 NLL 从 8.13 升到 12.95，训练 NLL 从 5.41 降到 −2.96。

- 工件：`base/`、`low/`、`high/` 三个场景，`training_manifest.json`、`epochs.jsonl`。
- 释放门：新代码会以 `validation_improvement` 拒绝 `selected_epoch=1`；本工件写入时仍是旧门，manifest 里 `training_release_allowed=true` 是历史字段。
- 禁止：用该工件做 SBC、P2D、后验评估或任何参数结论；见 [#25](https://github.com/Dianzhuanshaokao/BetaBattery/issues/25)。
- 后续路线：固定 19 维摘要 + GP/MCMC（40697），不重训该 NSF。
