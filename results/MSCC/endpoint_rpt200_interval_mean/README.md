# 终点 RPT200 实际求解验证（interval posterior mean）

本目录保存一次真实的 cell 1 / RPT100→RPT200 区间仿真、RPT200 0.1C 满充 checkpoint、终点显式状态校正、RPT200 tail 和一圈 MSCC 执行。它是代码链路和接口的实际求解验证，不是新的终点 11D posterior、参数真值或 EOL 结果。

## 输入与身份

| 项 | 值 |
| --- | --- |
| cell / 区间 | cell 1，RPT100→RPT200，`DMMMM`，`M` 协议 |
| 11D 初态 | RPT100 11D posterior mean（`posterior_summary_mean_at_start_rpt`），不是真值 |
| 固定 7D | 100→200 区间后验均值，`candidate_role=interval_posterior_mean`；来源 `configs/joule_mj1_mscc_cell1_rpt200.json` 的 `source.degradation.theta_log10` |
| 隐态/储液/边界 | 既有显式迁移假设（Li2025 Table 8/9、M50T 参考、RPT100 可行性 seed） |
| solver | IDAKLU，`rtol=1e-7`，`atol=1e-12`，`x_n/x_p=5`、`x_s=3`、`r_n/r_p=10`，单段上限 48 h |
| 动作 | MSCC `[1.5, 1, 0.75, 0.5]` |
| 温度 | 298.15 K 等温；不表示热安全验证 |

## 运行链

1. **47026 interval**：M101–M200 共 100 圈完成，RPT200 完整协议完成（38 批/144 步）；在 RPT200 0.1C `full_charge` 批次保存原生 checkpoint。整个47026作业随后在continuation导入阶段因模块路径错误FAILED/1:0；interval产物完成不代表整个作业成功。
2. **47030 continuation**：加载该 checkpoint，显式校正 eps_s/theta 后重建 RPT200 0.1C 满充状态；执行 RPT200 tail（0.1C 满放 + 0.5C 模式，20 批/74 步）；0.5C 充到 10% SOC；执行一圈 MSCC 充电 + 1C 返回放电。

失败的前置尝试保留在 Slurm 日志：47025（`protocol_history` 未覆盖为 cell 1）、47027（SBI 模块导入路径）、47028（校正 boundary 与 handoff 的电解液/孔隙目标不一致）、47029（校正 provenance 缺 `source` 字段）。47030 是修正后的实际执行。

## 结果

### Interval / RPT200

| 量 | 值 |
| --- | ---: |
| 完成 M 圈 | 100/100 |
| RPT200 0.1C Q–V RMSE | 31.160851960638426 mV |
| RPT200 容量相对误差 | 1.675354413760038 % |
| 模型 / 实测容量 | 3.191404412523824 / 3.138818085193634 Ah |

### 终点校正

| 量 | 值 |
| --- | ---: |
| checkpoint 事件 | `rpt200_full_charge_after_soc_pulses` |
| checkpoint 模型时间 | 66985.89685096098 s |
| 颗粒锂差额（负/正） | +5.60745963437137e-4 / +6.016236283675896e-4 mol |
| 颗粒锂合计差额 | +1.1623695918047162e-3 mol |
| 电解液 handoff 差额 | +6.173184775339069e-8 mol |
| 孔隙体积 handoff 差额 | -8.470329472543003e-22 m³ |
| SEI / 裂纹 / 镀锂 / 死锂差额 | 0 / 0 / 0 / 0 mol |

### 校正后 RPT200 Q–V 与 MSCC

| 量 | 值 |
| --- | ---: |
| 校正模型 0.1C Q–V 编码 RMSE | 0.014413463923650963 |
| 校正模型 0.1C Q–V 电压 RMSE | 31.96680042679047 mV |
| 校正模型容量相对误差 | 1.5157664789364917 % |
| 校正模型 / 实测容量 | 3.1863952375637954 / 3.138818085193634 Ah |
| 0.5C 到 10% SOC | completed（`prepared_at_10pct_soc`） |
| MSCC 单圈 | completed（`mscc_charge_and_return_discharge_complete`） |
| 圈末观测 SOC / 电压 / 电流 | 0.10000000000000002 / 3.291748693176824 V / -3.5 A |
| MSCC 充电时间 / 1C 返回时间 | 4032.86414850939 s / 2924.532733896821 s |
| 违规 | 无 |

Q–V 判据是开发诊断：interval RPT200 RMSE 31.16 mV、校正后 31.97 mV，均略高于 30 mV 开发阈值；容量相对误差均低于 10%。因此本次是“链路实际完成”，不是 Q–V 逐项通过或参数真值。

## Q–V 误差诊断

只读分解见 [qv_diagnostic.md](qv_diagnostic.md)：31.97 mV 不是容量/起点偏置主导（常数偏置仅占 MSE 3.1%），主导项是末端膝部/中压平台的局部形状错配（`x≥0.85` 占 MSE 78.97%）；端点校正把容量误差 52.6→47.6 mAh，但 RMSE 31.16→31.97 mV。结论保持 `passes_curve_criteria: false`，不据此调 11D/7D/prior/端点映射，也不事后放宽 30 mV。

## 可视化

- [RPT200 校正 Q–V 诊断](interval/plots/rpt200_qv_diagnostic.png)
- [RPT200 interval 0.1C Q–V](interval/plots/rpt200_interval_qv.png)
- [100→200 逐圈容量与充电时间](interval/plots/interval_cycle_capacity_time.png)
- [MSCC 单圈电压/电流](interval/plots/mscc_cycle_voltage_current.png)

## 证据文件

- [validation_summary_small.json](validation_summary_small.json)：两阶段状态、校正库存、Q–V 诊断、准备和 MSCC 结果。
- [summary.json](interval/summary.json)（本地完整 summary）：interval 100 圈与 RPT200 比较。
- [endpoint_checkpoint.json](interval/endpoint_full_charge/endpoint_checkpoint.json) 与 `native_state.pkl`：RPT200 0.1C 满充原生 checkpoint。
- 逐圈 JSON/NPZ 与完整 solver 日志保留在本目录和 `slurm_logs/`。

## 边界

- 11D 候选是 RPT100 后验均值，不是 RPT200 终点条件 SBI 后验；本结果不能称为终点 SBI 辨识。
- 7D 固定为 100→200 区间后验均值；用于未来区间属于外推假设。
- RPT100初始化时的隐态、储液池、润湿和机械LAM来自显式迁移/可行性假设；本RPT200 checkpoint是以该假设为起点的模型演化态，不是由实测恢复的真实机理历史。不能与47012/47013直接加载旧锚点假设的路径混同。
- 单 cell、单动作、单区间；没有 EOL、多动作稳定性、热安全或长期外推结论。
- 失败前置作业保留在 Slurm 日志中用于诊断；未自动重试或替换候选。
