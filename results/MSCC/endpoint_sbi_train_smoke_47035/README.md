# 端点条件 11D SBI 训练 smoke（47035）

本目录验证修复前 223D 端点条件输入的保存/加载路径，不是正式端点 SBI 后验，不产生参数真值、模型适用性或可辨识性结论。后续定位到常量条件块污染 flow；本权重不应再使用，修复后运行见 `endpoint_sbi_train_fixed_47039`。

## 输入与配方

- 数据集：`results/MSCC/endpoint_sbi_prior_200_47033`，116 completed（104 train / 12 validation）。
- 输入：200D Q–V + 23D 有效条件特征。`soc_zero_anchor_discharge_capacity_ah` 在该 checkpoint 上整列为 NaN（SOC 零点锚尚未执行），按全列未定义丢弃，不填零、不插值；部分缺失仍拒绝。
- 网络/优化器：注册 `configs/sbi_0p1c_posterior.json` 的 SNPE/NSF 配方，FC embedding 输入宽 223。
- 预算：5 epochs、CPU、seed 0；batch size 104（配置 256，单步/epoch）。
- 11D theta 轴、11D 物理域检查和固定 7D 条件保持注册值。

## 结果

| 量 | 值 |
| --- | ---: |
| status | training_complete |
| optimizer steps | 5 |
| final train loss | 200.1022 |
| train / validation | 104 / 12 |
| input_dim / condition_dim | 223 / 23 |
| artifact files | `estimator.pt`、`estimator_spec.json`、`training_report.json`、`manifest.json` |

保存/加载/逐对 log-prob 在真实 223D 输入上通过：`EndpointSbiPosterior.load` 报告 `observation_dim=223`，`estimator_log_prob` 返回有限值。

## 边界

- 5 epochs 只用于验证代码路径；拒绝抽样在该权重上不能产生物理域内样本（在 64 轮内 in-region fraction 0，或 nflows spline inverse 断言失败）。这不是可用后验。
- 随后另有 200 epochs 注册预算和更长预算诊断；见 `results/MSCC/README.md` 与各运行目录。正式训练预算、数据集规模和采样可行性仍待单独确认。
- `parameter_truth_available=false`、`scientific_acceptance=false`、`verdict_emitted=false`；训练观测是确定性 P2D 前向，不是实测曲线。
