# results/ 索引

`results/` 保存科学运行产物；默认由 Git 忽略，只有显式选择的小型索引、报告、审计和图表纳入版本管理。raw、逐样本数组、轨迹、检查点与日志仅本机保留。

## 7D 链路（cell 1，Joule-adapted）

```
40543/40614 先验候选前向
        └─> 40543_40614_splitA 冻结数据集（42 train / 8 validation）
                ├─> 40645 训练工件（epoch 1；不可用于科学结论，见 #25）
                └─> 40697 GP/MCMC 辨识
                        └─> 40698 后验前向（2/3 draw）
                                └─> 40705 19 维对比
                                        └─> simulation_comparison 图表
```

## 目录

| 目录 | 用途 | 状态 | 入口 |
| --- | --- | --- | --- |
| `SBI_0.1C/` | 11D SBI 主线：401 条 Q–V 编码、DFN pilot、训练/posterior、闭环 | historical / experimental | [README](SBI_0.1C/README.md) |
| `degradation_priors/` | Li2025 7D 来源审计、cell 1 技术链、RPT/IDAKLU 诊断 | experimental | [README](degradation_priors/README.md) |
| `joule_mj1_7d_candidate_campaign/` | 40519/40542/40543/40614 先验候选前向与失败清单 | 已登记，预算关闭 | [README](joule_mj1_7d_candidate_campaign/README.md) |
| `joule_mj1_7d_training_source/` | 40645 之前从 40543/40614 抽取的候选源 | 中间产物 | 见目录内 manifest |
| `joule_mj1_7d_frozen_dataset/` | split A 冻结的 50 个完成候选 | 中间产物 | [split README](joule_mj1_7d_frozen_dataset/40543_40614_splitA/README.md) |
| `joule_mj1_7d_training/` | 40645 训练工件（epoch 1 权重） | **不可用于科学结论**（#25） | [README](joule_mj1_7d_training/40543_40614_splitA_t54/README.md) |
| `joule_mj1_7d_posterior_sample/` | 40671 从 epoch-1 工件抽样的 1000 样本 | **不可用于科学结论**（#25） | [README](joule_mj1_7d_posterior_sample/40645_base_t65/README.md) |
| `joule_mj1_7d_identification/` | 40697 真实 cell-1 GP/MCMC 反演 | experimental | [README](joule_mj1_7d_identification/40697/README.md) |
| `joule_mj1_7d_identification_single_rpt/` | 40811 单 RPT400 + 逐圈容量历史反演 | experimental | [README](joule_mj1_7d_identification_single_rpt/40811/README.md) |
| `joule_mj1_7d_posterior_forward/` | 40698 后验 P2D 前向 + 40705 对比 | experimental | [README](joule_mj1_7d_posterior_forward/40697/README.md) |
| `joule_mj1_7d_simulation_comparison/` | 11D+7D vs 真实 cell 1 图表与读图说明 | 描述性 | [README](joule_mj1_7d_simulation_comparison/README.md) |
| `joule_mj1_7d_forward_residual/` | Cursor t72 的 40671 后验前向残差（16 GB） | 描述性；基于 epoch-1 后验，不进入本索引结论 | 本机 |
| `joule_mj1_7d_log_governor_smoke/` | 日志限流 smoke | 已完成 | — |
| `degradation_calibration/` | VITO 时代 aging exposure 结果 | legacy | — |
| `joule_mj1/` | 早期 Joule 来源审计 | legacy | — |
| `sbi_lg_mj1/`、`vito_mj1/` | 旧 SBI/VITO 结果 | legacy | — |

## 已知边界

1. **40645/40671 是 epoch-1 工件**：best validation 在第 1 轮，不能用于 SBC/P2D 或科学结论；见 [#25](https://github.com/Dianzhuanshaokao/BetaBattery/issues/25)。
2. **40697 后验只有 SEI 两维被数据明显收窄**；dead-Li/plating/LAM 两维基本先验主导。`parameter_truth_available=false`。
3. **串联电阻**：绝对脉冲电阻的 12.85 mΩ 偏移由 `configs/joule_mj1_7d_series_resistance.json` 作为观察级串联项校正；它精确抵消于 target−reference 差分，不是 DFN 参数或 7D 后验维度。
4. **40698 只有 2 个完成 draw**；后验均值 draw 数值失败。19 维“观测在三点范围外”不是 coverage 失败。

## 清理记录

- 2026-11-06：删除空目录 `results/joule_mj1_7d_campaign/`（无文件、无消费者）。
- 2026-11-06：把未引用的 `all_pybamm_ocps.txt`、`marquis_ocp_inspection.txt`、`okane_inspection.txt` 和一次性诊断目录 `diagnostics/cand14_cc2_repro/` 移出 results，归档到 `scratch/results_cleanup_20261106/`（原路径与恢复方式见其 `origin.json`）；删除 Python 缓存、空目录 `diagnostics/`、`sbi_lg_mj1/milestones/`、`degradation_priors/li2025_zenodo_inputs/`。
- 未动：`joule_mj1_7d_forward_residual/`（并行 Cursor 会话）、`joule_mj1_7d_candidate_campaign/40519/`（修复前 pilot 证据）、40645/40671 工件（#25 证据）、`degradation_priors/.../native_build/`（保留构建证据）。
