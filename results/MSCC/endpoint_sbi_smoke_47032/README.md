# 端点条件 11D SBI 数据工厂 smoke 数据集（47032）

本目录是端点条件 SBI 数据工厂、真实 0.1C runner 和 224D 训练适配器的端到端 smoke 验证。它不是正式端点 SBI 后验，不训练网络，也不构成参数真值或模型适用性结论。

## 输入

- cell 1 / RPT200 满充 checkpoint：`results/MSCC/endpoint_rpt200_interval_mean/interval/endpoint_full_charge/endpoint_checkpoint.json`。
- 固定 7D：100→200 区间后验均值；固定 11D 候选围绕 RPT100 后验均值生成。
- 候选：RPT100 后验均值 + 11 个单轴 ±0.3% prior 范围扰动，共 12 个 in-domain 候选；这是代码路径 smoke 设计，不是全局 prior 采样或局部后验。
- 每个候选只跑 RPT200 0.1C CC-CV 完整放电（batch 0）；不跑 0.5C 模式、74-step tail 或 MSCC 圈。

## 结果

| 量 | 值 |
| --- | ---: |
| 生成候选 | 12 |
| completed | 12 |
| forward_failed / state_mapping_failed / configuration_error | 0 / 0 / 0 |
| 90/10 切分 | 10 train / 2 validation |
| 每候选 0.1C batch 耗时 | 约 4.6 s |
| 总作业耗时 | 1 分 03 秒 |
| 代表 whole-cell Li 残差 | -1.9805e-9 mol（在 2e-9 内） |
| 观测编码 | 12 × (100,2) float32，`[Q_Ah/3.5,(V-2.5)/1.7]` |
| 条件特征 | 12 × 24D |
| 224D 适配器读入 | `theta_train (10,11)`、`x_train (10,224)`、`theta_validation (2,11)`、`x_validation (2,224)` |

## 证据

- [manifest.json](manifest.json)：数据集状态、特征名、切分、失败选择效应。
- `completed_samples.npz`：candidate_ids/theta/observations/condition_features。
- `attempts.json`：全部 12 次尝试及诊断；`sample_diagnostics.json`：逐候选校正/库存/Q–V 元数据。
- `train_ids.npy` / `validation_ids.npy`。

## 边界

- smoke 候选是 RPT100 后验均值附近的小扰动，不是全 prior 采样；不能把由此训练的模型解释为全局端点后验。
- 没有选择 likelihood/noise 模型；没有训练、SBI 抽样或收敛评估。
- 观测是确定性模型前向，不是实测；实测 RPT200 Q–V 只作为 condition 保留，不作为训练 x。
- 固定 11D/7D/隐态仍是显式输入和迁移假设；不声称真值、可辨识性或适用性。
