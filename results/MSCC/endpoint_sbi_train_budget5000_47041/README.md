# 端点条件 11D SBI 5000-epoch 预算诊断（47041）

同一 47033 数据集（104/12）、200D Q–V 输入、CPU/seed 0；5000 epochs 用于判断 47039 的验证差距是否由 epoch 预算不足造成。结论：不是；延长训练只会加重过拟合。

| 量 | 47039（2000 ep） | 47041（5000 ep） |
| --- | ---: | ---: |
| final train loss | -16.789 | -27.892 |
| train pairwise NLL | -17.765 | -28.771 |
| validation pairwise NLL | 30.928 | 63.562 |
| train−validation gap | 48.69 | 92.33 |
| raw flow 样本全维在 prior box 内（200 draws） | 0.775 | 0.880 |
| 全物理域内比例 | 0.755 | 0.865 |
| `sample((4,), x=...)` | 成功 | 成功 |

前 2000 epoch 的损失与 47039 完全一致（最大差 0.0）；之后训练 NLL 继续下降、验证 NLL 上升。瓶颈是 104 行训练数据，不是 epoch 预算。200 个候选中有 84 个前向失败，扩大到 1000 个候选预计得到约 500–600 个成功样本；47040 已按此提交。

`parameter_truth_available=false`、`scientific_acceptance=false`；本目录只记录预算诊断，不构成参数真值或可辨识性结论。

## 工件清理状态

2026-11-11 按本轮授权清理删除原训练权重 `estimator.pt`（2,437,335 bytes）。本目录保留训练报告、规格和 manifest；manifest 的 `artifacts` 字段是运行时清单，不代表权重当前仍在目录中。权重不受 Git 跟踪，无法从 Git 精确恢复；如需重建，可用保留的 47033 数据集和本报告记录的 5000 epochs / seed 0 重新训练，生成结果不保证逐字节一致。
