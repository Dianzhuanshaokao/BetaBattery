# 40671 后验样本（基于 40645 epoch-1 工件）

**不可用于科学结论。** 1,000 × 7 的 log10 样本来自 40645 的 epoch-1 权重；训练本身未在验证集上取得改进。

- `samples_log10.npy`：1,000 × 7，float64。
- `posterior_sample.json`：只有计数与状态标志，不含工件 SHA/selected_epoch。
- 禁止用于 SBC、P2D、coverage 或参数结论；见 [#25](https://github.com/Dianzhuanshaokao/BetaBattery/issues/25)。
- 正确的路线 A 反演见 `results/joule_mj1_7d_identification/40697/`。
