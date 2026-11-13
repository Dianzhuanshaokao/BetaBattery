# 端点条件 11D SBI 200D 输入修复后的训练诊断（47039）

本目录验证“常量条件块污染未归一化嵌入”修复后的训练与采样路径。它不是参数真值、模型适用性或可辨识性结论。

## 修复

47033 的 24 个原生条件特征中，`soc_zero_anchor_discharge_capacity_ah` 整列为 NaN，其余 23 列在该单 cell/RPT 数据集上零方差（construction 常量）。旧适配器只丢弃 NaN 列，保留 23D 原始常量块；该块跨越 6.7e4 到 4.9e-9，在 `z_score_x='none'` 下压过 Q–V 信号，导致 flow 塌缩并采样到 prior box 外。

现策略：整列 NaN 或零方差（浮点容差内）的条件列均按“未定义/无信息”丢弃；部分缺失仍拒绝；不填零、不插值、不标准化。47033 的有效条件宽度为 0，输入回到注册的 200D Q–V 编码。

## 结果

| 量 | 值 |
| --- | ---: |
| status | training_complete |
| epochs | 2000 |
| optimizer steps | 2000 |
| input_dim / condition_dim | 200 / 0 |
| final train loss | -16.789 |
| 训练集逐对 NLL | -17.765 |
| 验证集逐对 NLL | 30.928 |
| 原始 flow 样本全维落在 prior box 内 | 82% |
| 拒绝采样 4 个样本 | 成功 |

保存/加载、逐对 log-prob 与拒绝采样均在真实 200D 输入上通过。训练/验证 NLL 差距表明 104 行数据上存在过拟合；独立检查还显示单条 0.1C Q–V 对 11 维中的 7 个传输/动力学维没有可用签名，故不能把该 flow 当作可辨识的 11D 后验。扩大候选数据、正式训练预算和误差模型仍需单独决定。

## 证据

- [training_report.json](training_report.json)
- [estimator_spec.json](estimator_spec.json)（`observation_dim=200`、`condition_dim=0`）
- [manifest.json](manifest.json)
- `estimator.pt`（训练时生成，已按授权清理；不进入 Git）

## 边界

- `parameter_truth_available=false`、`scientific_acceptance=false`、`verdict_emitted=false`。
- 47035–47037 是修复前的 223D 条件块运行，只保留为失败诊断；不应再用其权重。
- 200D 输入意味着该数据集的 endpoint 条件不携带可学习的条件信号；跨 endpoint 的条件化尚未训练。

## 工件清理状态

2026-11-11 按本轮授权清理删除原训练权重 `estimator.pt`（2,437,335 bytes）。本目录保留训练报告、规格和 manifest；manifest 的 `artifacts` 字段是运行时清单，不代表权重当前仍在目录中。权重不受 Git 跟踪，无法从 Git 精确恢复；如需重建，可用保留的 47033 数据集和本报告记录的 2000 epochs / seed 0 重新训练，生成结果不保证逐字节一致。
