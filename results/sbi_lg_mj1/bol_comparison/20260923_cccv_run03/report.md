# MJ1 SBI 中心参数的 DFN 与实测 CC 对照

所有运行均使用已保存的电芯中心参数、Casadi safe 和 constant SEI；未拟合退化参数。
`inference` 是用于条件化的测量；`held_out` 是单独的重复 CC 放电，不构成外部验证。
实验参考的状态标记为 `first_observed_not_proven_bol`。每次重放均独立从已保存的 SBI 电极状态起步；不重设 `initial_soc`，也不裁剪 theta。
RMSE 仅在实验采样时刻对应的共同物理时间范围内计算；不外推，也不拉伸时间轴。
实验容量采用规范 CC 计数器增量（不含 CC+CV）。此处没有与 0.5C BOL 锚点匹配的实测参考。

| 电芯 | 用途 | RMSE [mV] | 覆盖率 | 容量误差 [%] |
|---|---|---:|---:|---:|
| 78 | inference | 42.14 | 100.0% | 0.11 |
| 78 | held_out | 49.10 | 100.0% | 0.43 |
| 79 | inference | 41.25 | 99.8% | -0.17 |
| 79 | held_out | 51.19 | 100.0% | 0.15 |
| 82 | inference | 43.65 | 100.0% | 0.22 |
| 82 | held_out | 55.13 | 100.0% | 0.51 |
| 83 | inference | 33.11 | 93.4% | -6.56 |
| 83 | held_out | 37.06 | 93.8% | -6.17 |
| 85 | inference | 52.48 | 92.3% | -7.68 |
| 85 | held_out | 56.33 | 92.5% | -7.47 |
| 86 | inference | 58.03 | 94.8% | -5.16 |
| 86 | held_out | 31.10 | 94.9% | -5.06 |
| 87 | inference | 51.01 | 93.8% | -6.22 |
| 87 | held_out | 47.66 | 94.0% | -5.99 |
| 88 | inference | 68.55 | 91.8% | -8.19 |
| 88 | held_out | 48.01 | 91.9% | -8.08 |
| 89 | inference | 33.63 | 94.6% | -5.38 |
| 89 | held_out | 52.52 | 94.7% | -5.31 |
| 91 | inference | 37.77 | 99.7% | -0.26 |
| 91 | held_out | 42.01 | 99.9% | -0.09 |

## BOL 条件化

| 电芯 | 锚点 [Ah] | CC [Ah] | CV [Ah] | 充电结束 SOC | 到达 90% | 结果状态 |
|---|---:|---:|---:|---:|---|---|
| 78 | 3.5469 | 2.8700 | 0.3222 | 90.0% | True | completed_to_10pct_from_90pct |
| 79 | 3.3814 | 2.7818 | 0.2615 | 90.0% | True | completed_to_10pct_from_90pct |
| 82 | 3.5842 | 2.9055 | 0.3203 | 90.0% | True | completed_to_10pct_from_90pct |
| 83 | 3.0755 | 2.7680 | 0.0000 | 90.0% | True | completed_to_10pct_from_90pct |
| 85 | 3.0996 | 2.7896 | 0.0000 | 90.0% | True | completed_to_10pct_from_90pct |
| 86 | 3.1542 | 2.8388 | 0.0000 | 90.0% | True | completed_to_10pct_from_90pct |
| 87 | 3.0743 | 2.7669 | 0.0000 | 90.0% | True | completed_to_10pct_from_90pct |
| 88 | 3.1331 | 2.8198 | 0.0000 | 90.0% | True | completed_to_10pct_from_90pct |
| 89 | 3.0792 | 2.7713 | 0.0000 | 90.0% | True | completed_to_10pct_from_90pct |
| 91 | 3.3731 | 2.8133 | 0.2224 | 90.0% | True | completed_to_10pct_from_90pct |
| shared prior centre (Cell78 protocol) | 3.1668 | 2.8501 | 0.0000 | 90.0% | True | completed_to_10pct_from_90pct |

## 共享 prior 中心基线

该基线仅在 Cell78 协议下评价，不是电芯级 SBI 估计。

- `inference`：RMSE 为 85.08 mV，覆盖率为 96.2%，容量误差为 -3.80%。
- `held_out`：RMSE 为 92.77 mV，覆盖率为 96.5%，容量误差为 -3.49%。

实测 CC 曲线在约 2.51 V 结束；模拟使用规定的 2.5 V 终止事件。
Casadi safe 定位电压事件时存在 1e-5 的残差偏移。截止状态依据命名事件识别，不通过浮点数严格相等判断。
报告中的电压和容量均来自已保存的 SBI 中心参数；未针对任一对照曲线重新拟合。
