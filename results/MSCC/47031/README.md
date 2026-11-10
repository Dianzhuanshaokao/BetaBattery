# 47031 端点校正分支 3 圈长跑

本目录保存从 `results/MSCC/endpoint_rpt200_interval_mean/interval/endpoint_full_charge` 的 RPT200 满充 checkpoint 出发，显式 eps_s/theta 校正、RPT200 tail、0.5C 到 10% SOC，再执行 3 圈 MSCC 的实际 P2D 结果。它是长跑模块的端到端验证，不是策略训练或 EOL 结论。

## 输入

- checkpoint：cell 1 / RPT200 `rpt200_full_charge_after_soc_pulses`，模型时间 66985.89685096098 s。
- 固定 11D：RPT100 后验均值；固定 7D：100→200 区间后验均值 `interval_posterior_mean`。
- 隐态/储液/边界：既有显式迁移假设；solver：IDAKLU，`rtol=1e-7`、`atol=1e-12`、`x_n/x_p=5`、`x_s=3`、`r_n/r_p=10`。
- 动作表（示例，不是训练/安全策略）：
  1. `[1.5, 1.0, 0.75, 0.5]`
  2. `[1.5, 1.0, 0.75, 0.5]`
  3. `[1.0, 1.0, 1.0, 1.0]`

## 结果

| 圈 | 动作 | 状态 | 圈末 SOC | 圈末电压 [V] | MSCC 充电 [s] | 1C 返回 [s] | 违规 |
| ---: | --- | --- | ---: | ---: | ---: | ---: | --- |
| 1 | 1.5/1/0.75/0.5 | completed | 0.1000 | 3.291749 | 4032.8641 | 2924.5327 | 无 |
| 2 | 1.5/1/0.75/0.5 | completed | 0.1000 | 3.291608 | 4032.5225 | 2924.5531 | 无 |
| 3 | 1.0/1.0/1.0/1.0 | completed | 0.1000 | 3.291633 | 3227.4037 | 2923.1561 | 无 |

- `attempted/completed/failed/not_attempted = 3/3/0/0`；RPT tail 与准备均 completed。
- 最终边界可访问分数 0.989698，机械 LAM 增量 2.8762593578722754e-8 mol，模型时间 185495.31265351386 s。
- 证据：[continuation_summary.json](continuation_summary.json)、逐圈 `mscc_cycle_00N.json`、[输入](inputs.json)、[配置](config.json)。

## 可视化

- [逐圈时长](plots/cycle_durations.png)
- [圈末 10% SOC 电压](plots/end_voltage.png)

## 边界

- 3 圈示例动作表不是训练策略、SAC 或 SafetyShield 结果；没有 EOL 定义或长期稳定性结论。
- 固定 11D/7D 仍是 RPT100 后验均值和区间后验均值，不是终点条件 SBI 后验。
- 未调参数、未重试、未替换失败候选；本运行没有失败圈。
