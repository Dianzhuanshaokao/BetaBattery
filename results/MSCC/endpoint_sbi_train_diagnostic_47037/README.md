# 端点条件 11D SBI 2000-epoch 诊断（47037）

修复前运行：同一 47033 数据集、未归一化 223D 条件块、CPU、seed 0；2000 epochs 用于判断注册 200 步是否只是欠拟合。不是正式后验或科学验收。

| 量 | 值 |
| --- | ---: |
| status | training_complete |
| optimizer steps | 2000 |
| final train loss | 43.2347 |
| train / validation | 104 / 12 |
| input_dim / condition_dim | 223 / 23 |

事后逐对 NLL：train 45.80 / validation 49.70；训练集平均 log q(theta|x) 约 -45.80，原始 flow 样本在真实条件上仍 100% 落在 prior box 外；关闭拒绝后 64 轮无物理域内样本。损失下降但 flow 未学到训练条件分布，不能作为可用 posterior。正式预算/数据集规模仍需单独决定。
