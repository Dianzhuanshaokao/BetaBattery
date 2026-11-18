# LG MJ1 Cell 20 (DMHMD) 多起点滚动闭环容量对照

- **注意**：M/D/H 协议已改写至 4D MSCC 充电包络（`exact_waveform_match=false`），观测噪声沿用未标定 `uncalibrated_fisher_ruler_fallback`（`noise_calibrated_from_hardware=false`），全局 Track B 继续冻结（`track_b_status="frozen"`），不输出参数真值或科学通过判定（`parameter_truth_available=false`, `verdict_emitted=false`）。

## 图表产物

- 主容量对比与差值图：[`cell_20_rolling_capacity_comparison.png`](cell_20_rolling_capacity_comparison.png)
- 终点 0.1C Q–V 与 Track A 诊断图：[`cell_20_qv_and_track_a_diagnostics.png`](cell_20_qv_and_track_a_diagnostics.png)
- 结构化数值摘要：[`capacity_gap_comparison_summary.json`](capacity_gap_comparison_summary.json)

## 各起点滚动仿真终点容量 vs 实测对比

| 滚动起点 | 区间 | MSCC 动作 `[C1,C2,C3,C4]` | 实测容量 [Ah] | Twin 仿真 [Ah] | 偏差 `Q_sim - Q_real` [Ah] | 相对误差 [%] | 0.1C Q-V RMSE [mV] |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Start RPT100 | RPT100->200 | `[0.5, 0.5, 0.5, 0.5]` | 3.1202 | 3.2011 | +0.0809 | +2.59% | 30.30 |
| Start RPT100 | RPT200->300 | `[2.0, 2.0, 1.5, 0.5]` | 3.0627 | 3.2680 | +0.2053 | +6.70% | 27.38 |
| Start RPT100 | RPT300->400 | `[0.5, 0.5, 0.5, 0.5]` | 3.0348 | 3.0533 | +0.0185 | +0.61% | 77.21 |
| Start RPT100 | RPT400->500 | `[2.0, 2.0, 0.5, 0.5]` | 2.9964 | 3.0651 | +0.0687 | +2.29% | 42.03 |
| Start RPT200 | RPT200->300 | `[2.0, 2.0, 1.5, 0.5]` | 3.0627 | 3.1577 | +0.0950 | +3.10% | 25.56 |
| Start RPT200 | RPT300->400 | `[0.5, 0.5, 0.5, 0.5]` | 3.0348 | 3.2181 | +0.1833 | +6.04% | 22.91 |
| Start RPT200 | RPT400->500 | `[2.0, 2.0, 0.5, 0.5]` | 2.9964 | 3.0301 | +0.0336 | +1.12% | 66.88 |
| Start RPT300 | RPT300->400 | `[0.5, 0.5, 0.5, 0.5]` | 3.0348 | 3.1144 | +0.0796 | +2.62% | 21.73 |
| Start RPT300 | RPT400->500 | `[2.0, 2.0, 0.5, 0.5]` | 2.9964 | 3.1955 | +0.1991 | +6.64% | 22.81 |
| Start RPT400 | RPT400->500 | `[2.0, 2.0, 0.5, 0.5]` | 2.9964 | 3.0907 | +0.0943 | +3.15% | 19.89 |
