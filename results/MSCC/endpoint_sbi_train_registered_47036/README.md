# 端点条件 11D SBI 注册预算诊断（47036）

修复前运行：同一 47033 数据集和未归一化 223D 条件块，按注册 `configs/sbi_0p1c_posterior.json` 的 200 epochs、CPU、seed 0 训练。该运行是预算诊断，不是正式端点后验或科学验收。

| 量 | 值 |
| --- | ---: |
| status | training_complete |
| optimizer steps | 200 |
| final train loss | 91.5017 |
| train / validation | 104 / 12 |
| input_dim / condition_dim | 223 / 23 |

事后逐对 NLL：train 93.21 / validation 91.29；两者都高，表现为欠拟合而非过拟合。

200 步后拒绝抽样仍不能产生物理域内样本：64 轮内 in-region fraction 0；关闭拒绝后原始 flow 样本在真实条件上 100% 落在 prior box 外。说明注册 200 epochs 对 104 行、223D 输入仍明显欠拟合，不能把该权重当作可用 posterior。后续 2000/20000 epochs 诊断见同目录族运行和 `results/MSCC/README.md`。

`parameter_truth_available=false`、`scientific_acceptance=false`、`verdict_emitted=false`。
