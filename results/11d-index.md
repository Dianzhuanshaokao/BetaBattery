# 11D 起点辨识（SBI_0.1C）结果索引

本目录保存 Joule MJ1 电芯 0.1C 起点 Q–V 的 11D 有效参数辨识结果（200D → 11D SNPE/NSF）。科学边界：拟合不证明参数真值；`parameter_truth_available=false`，`verdict_emitted=false`。

## 目录（前缀 `11d-`）

| 目录 | 内容 | 对应 Issue |
| --- | --- | --- |
| `11d-inputs/` | 405 条源记录的身份/哈希与异常清单（4 条不完整曲线保留失败报告） | #5、#12 |
| `11d-simulations/` | 登记配方 50,000 候选的 DFN 正向与冻结数据集（`dataset/`、`shards/`） | #5、#10 |
| `11d-training/` | 200 epoch 登记配方训练产物（`estimator_spec.json`、`training_report.json` 等） | #5、#10 |
| `11d-posterior-evaluation/` | 4,975 点全量 posterior 评估（逐维描述量，`verdict_emitted=false`） | #5、#12 |
| `11d-real-identification/` | 单条实测曲线（cell 1，RPT100）11D 反演与 DFN 正向叠加（`overlay.png`） | #10 |
| `11d-closed-loop/` | 401 条已编码曲线闭环（1,604 次求解，1,598 成功 / 6 失败，失败保留）——图 1 数据来源 | #5、#12 |
| `11d-closed-loop-reproduction/` | 当前源码复现 38229（与 38121 数值一致） | #12 |
| `11d-splits/` | 57/12/12 开发/验证/测试电芯切分 | #5、#12 |
| `11d-source-semantics/` | RPT 准备语义审计 | #5 |
| `11d-registration.json` | 登记信息 | #5 |

## 关键结论

- 编码观测：`(100,2) float32`，通道 `[Q_Ah/3.5,(V-2.5)/1.7]`，源容量均匀取点、线性插值。405 条源记录 → 401 条有效观测。
- 训练与评估：作业 38056（200 epoch，约 23.6 分钟）；4,975/4,975 保留点全评，区域外泄漏 0.0148（阈值 0.05）。
- 闭环：`11d-closed-loop/metrics.csv`（1,604 行，含失败行）。全 Q 电压 RMS 中位数：`posterior_mean` 57.4 mV、`posterior_draw_low` 27.0 mV、`posterior_draw_high` 31.3 mV、`shared_coordinate_baseline` 60.4 mV。均值不是最佳点估计；随老化圈数单调变差。
- 单曲线反演（38078）：cell 1 RPT100 三个坐标的全 Q RMS 33–46 mV，膝部系统性偏高；真实 RPT 没有 11D 真值，拟合好不能证明参数正确。

## 入口

```bash
PYTHONPATH=src:. python scripts/startpoint.py register --extracted-root /path/to/audited/extracted --output-dir results/11d-inputs
PYTHONPATH=src:. python scripts/startpoint.py prepare --extracted-root /path/to/audited/extracted --output-dir results/11d-inputs
```
