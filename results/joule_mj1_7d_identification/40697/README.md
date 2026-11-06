# 7D 辨识（GP/MCMC）运行 40697

**状态：experimental；已执行一次真实 cell-1 反演，无参数真值，不构成科学验收。**

## 输入与授权

| 项 | 值 |
| --- | --- |
| 合同 | `configs/joule_mj1_7d_identification.json`（仓库默认 `execution_approved=false`） |
| 运行授权 | `/home/zxsun/betabattery_run_configs/joule_mj1_7d_identification.authorized.json`（仓库外） |
| 授权文本 | goal 2026-11-06：完成 7D 辨识与后验仿真对比闭环 |
| 训练候选 | `results/joule_mj1_7d_frozen_dataset/40543_40614_splitA`，42 train / 8 validation |
| 观测 | `data/LG_MJ1/observations/cell_1_ageing_observations.json` 的 source-side 488D 差分 |
| 摘要 | 19 维固定线性算子，SHA-256 `45b1aea6…` |

## 结果

- 作业：40697，CPUcompute/c7，COMPLETED，1:05。
- GP 验证 RMSE/基线均值：**0.441**（8 个验证候选）。
- MCMC：20,000 步，burn-in 5,000，thin 5，接受率 **0.103**，保留 **2,560** 个样本。
- Likelihood 近似：对角 GP 方差 + 投影 working-error 方差；**不是精确 likelihood**。

| 参数 | 后验均值 | 标准差 | q10 | q90 |
| --- | ---: | ---: | ---: | ---: |
| SEI Li interstitial diffusivity | −18.190 | 0.064 | −18.271 | −18.108 |
| SEI partial molar volume | −4.416 | 0.040 | −4.468 | −4.363 |
| dead-Li decay | −6.813 | 0.369 | −7.272 | −6.333 |
| plating rate | −9.609 | 0.385 | −10.095 | −9.082 |
| positive LAM | −13.591 | 2.217 | −16.643 | −10.553 |
| negative LAM | −11.505 | 2.074 | −14.464 | −9.091 |
| negative cracking | −23.725 | 0.579 | −24.345 | −22.932 |

## 相对先验的信息量

| 参数 | 先验均值 | 先验 sd | 后验均值 | 后验 sd | 位移/先验sd | 后验/先验 sd |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SEI diffusivity | −18.336 | 0.623 | −18.190 | 0.064 | 0.23 | **0.10** |
| SEI molar volume | −4.242 | 0.124 | −4.416 | 0.040 | −1.41 | **0.32** |
| dead-Li decay | −6.735 | 0.419 | −6.813 | 0.369 | −0.19 | 0.88 |
| plating rate | −9.735 | 0.419 | −9.609 | 0.385 | 0.30 | 0.92 |
| positive LAM | −14.509 | 2.303 | −13.591 | 2.217 | 0.40 | 0.96 |
| negative LAM | −11.516 | 2.295 | −11.505 | 2.074 | 0.00 | 0.90 |
| negative cracking | −23.092 | 1.103 | −23.725 | 0.579 | −0.57 | 0.52 |

只有 SEI 两维被数据明显收窄；dead-Li、plating、LAM 两维基本由先验主导，cracking 中等。这个表是该次反演的**可辨识性结论**，比对后验均值本身更重要。

## 边界

- `source_matched=false`、`parameter_truth_available=false`、`verdict_emitted=false`、`scientific_acceptance=false`。
- SEI 两维后验很窄，但这是 GP 在 42 个训练点上的**条件精度**，不能解释为参数真值或独立验证；LAM 两维最宽，符合先验主导的预期。
- 真实验证只能靠后验前向仿真对比，见 `results/joule_mj1_7d_posterior_forward/40697/`。
- 本运行不授权 SBC、P2D 或训练。

## 文件

- `posterior_samples_log10.npy`：2,560 × 7，float64。
- `summary.json`：后验统计、GP 验证、观测摘要、噪声尺度。
- `provenance.json`：配置/数据集/观测 SHA。
