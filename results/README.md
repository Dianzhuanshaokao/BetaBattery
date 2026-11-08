# results/ 索引

`results/` 保存仿真工步与科学运行结果；默认由 Git 忽略，只有显式选择的小型索引、报告和图表纳入版本管理。模型文件单独放在项目根 `model/`，不在此目录复制。

## 目录布局

| 目录 | 用途 |
| --- | --- |
| `11D/` | 11D SBI_0.1C 主线：输入、DFN 仿真、训练、posterior 评估、闭环 |
| `7D/` | 7D cell 1 链路：候选前向、冻结数据、训练、辨识、后验前向、对比图表 |
| `legacy/` | 退役的 VITO / 早期 SBI 证据，仅供历史追溯 |

### 11D

| 子目录 | 配对信息 |
| --- | --- |
| `inputs/` | 来源登记、405 条记录与源成员路径 |
| `simulations/` | 50,000 次尝试的候选观测与失败记录 |
| `training/` | 200D→11D SNPE/NSF 训练报告、配置和 spec；权重在 `model/11D/SBI_0.1C/estimator.pt` |
| `posterior_evaluation/` | 验证集逐维描述量；使用 `model/11D/SBI_0.1C/estimator.pt` |
| `real_identification/`、`closed_loop/` | 真实曲线反演与 401 条闭环；输入来自 `data/LG_MJ1/observations/` |
| `splits/`、`source_semantics/`、`physical_prior/`、`diagnostics/` | 切分、来源语义、先验与诊断记录 |
| `legacy_sbi_lg_mj1/` | 旧 SBI 探索结果 |

### 7D

| 子目录 | 配对信息 |
| --- | --- |
| `candidate_campaign/` | 40519/40542/40543/40614 候选前向与失败清单；输入为 7D 先验 + RPT100 锚点 |
| `training_source/`、`frozen_dataset/` | 从候选前向抽取的训练源与 split A 冻结数据（42 train / 8 validation） |
| `training/40543_40614_splitA_t54/` | 训练日志、逐情景 provenance；权重在 `model/7D/40543_40614_splitA_t54/{low,base,high}.pt` |
| `identification/40697/` | 486D→19D 摘要 + GP/MCMC 反演（全 RPT） |
| `interval_identification/pilot_cell1/` | 相邻 RPT Q–V + 逐圈容量的 7D 区间反演 pilot |
| `interval_identification/pilot_cell1_11d/` | 增加相邻 RPT 11D 后验均值特征后的同一 pilot；3 个 P2D draw 均未完成（40839） |
| `interval_identification/pilot_cell1_support/` | 硬支撑域诊断；后验堆在边界，无效 |
| `interval_identification/pilot_cell1_physnoise/` | 物理噪声尺度；67.8% 样本在支撑内，draw 400 通过 P2D |
| `interval_identification/pilot_cell1_pulse/` | 加入 RPT 脉冲特征；支撑 61.4%，LAM/plating 范围仍宽 |
| `interval_identification/pilot_cell1_hires_abs/` | 95D 特征的首版全局后验（11D 特征仍用 0.5 噪声）；LAM/k_cr 范围仍宽 |
| `interval_identification/pilot_cell1_11dnoise/` | 95D + 11D 后验 std 噪声的全局后验；LAM_PE/LAM_NE 仍 5.01/4.64 decade，k_dead/k_cr 已 ≤1 |
| `interval_identification/pilot_cell1_lamprior/` | 文献数量级 prior 情景（LAM/k_cr/k_dead 众数 ±0.5 decade）；7D 90% 范围 ≤0.736，P2D draw 420/421/422 全过 30 mV/1% |
| `interval_identification/pilot_cell1_local55/` | 候选 55 锚点的局部 trust-region 后验；7D 90% 范围 ≤0.494 log10；锚点 + draw 410/411 通过 P2D，draw 412 在 M490 数值失败 |
| `closed_loop/` | 7D 闭环状态：局部锚点后验与全 draw P2D 判据；全局 LAM 可辨识性仍未完成 |
| `mscc_baseline/` | 完成的 7D 候选 55，作为 MSCC 的稳定 P2D 基线 |
| `posterior_forward/40697/` | 后验 draw 的 P2D 前向 |
| `simulation_comparison/` | 11D+7D 仿真与真实 cell 1 的对比图表 |
| `posterior_sample/40645_base_t65/` | 40645 epoch-1 后验抽样；不可用于科学结论 |
| `forward_residual/` | Cursor 40671 后验前向残差；描述性 |
| `degradation_priors/` | Li2025 7D 来源审计、RPT/IDAKLU 诊断与可达域证据 |
| `source_audit/` | 早期 Joule 来源审计 |
| `log_governor_smoke/` | 日志限流 smoke |

## 可视化

| 域 | 图集 | 内容 |
| --- | --- | --- |
| 11D | [`11D/visualization/`](11D/visualization/README.md) | 七维 transport endpoint 敏感度、11 维 prior/posterior 范围、401 曲线闭环 P2D 残差 |
| 7D | [`7D/visualization/`](7D/visualization/README.md) | 7D one-at-a-time P2D 敏感度、prior/posterior 范围、order-prior P2D 闭环 |

图由 `scripts/joule_mj1_results_visualization.py` 从现有结果只读生成，不启动新的 DFN/P2D 作业。

## 模型

| 模型 | 路径 | 状态 |
| --- | --- | --- |
| 11D SNPE/NSF | `model/11D/SBI_0.1C/estimator.pt` | 可用；`Sbi0p1cPosterior.load` 默认加载 |
| 7D NSF low/base/high | `model/7D/40543_40614_splitA_t54/{low,base,high}.pt` | 40645 epoch-1；**不可用于科学结论**（#25） |
| 7D epoch-1 40511 | `model/7D/invalid_epoch1_40511/{low,base,high}.pt` | **不可用于科学结论**（#25） |

## 已知边界

1. **40645/40671 是 epoch-1 工件**：best validation 在第 1 轮，不能用于 SBC/P2D 或科学结论；见 [#25](https://github.com/Dianzhuanshaokao/BetaBattery/issues/25)。
2. **40697 后验只有 SEI 两维被数据明显收窄**；dead-Li/plating/LAM 两维基本先验主导。`parameter_truth_available=false`。
3. **串联电阻**：绝对脉冲电阻的 12.85 mΩ 偏移登记在 `configs/internal/joule_mj1_7d_series_resistance.json`，只用于绝对 R 比较；精确抵消于 target−reference 差分。
4. **40698 只有 2 个完成 draw**；后验均值 draw 数值失败。19 维“观测在三点范围外”不是 coverage 失败。
5. **95D 相邻 RPT 全局后验在注册 prior 下仍不能识别 LAM/k_cr**：`pilot_cell1_11dnoise` 的 90% 范围 LAM_PE/LAM_NE 为 5.01/4.64 decade。`pilot_cell1_lamprior` 是 LAM/k_cr/k_dead 采用文献众数 ±0.5 decade 的**新 prior 情景**，范围 ≤0.736 且 draw 420/421/422 全过 30 mV/1%；它是 prior-limited，不是注册 prior 下的数据辨识。`pilot_cell1_local55` 是候选 55 锚点的局部 trust-region 结果，`global_identification=false`。P2D 判据在已完成 draw 上通过；draw 412 在 M490 报 `IDA_ERR_FAIL`。

## 迁移记录

- 2026-11-08：清理 `results/` 下 142,211 个 JSON 的历史 SHA 与审批字段，共移除 576,349 个键（`*_sha256`、`approved`、`authorization`、`budget_consumed`、`execution_approved`、`training_release` 等）；删除 4 个零字节 JSON。保留输入/输出路径、科学指标和失败记录。验证：0 个文件残留目标键，0 个 JSON 解析错误。清理日志在本机 `scratch/results_sha_cleanup_20261108/`。
- 2026-11-08：删除 `native_build/` 下的 `source`、`build`、`CMakeFiles` 中间树，共 14 个目录、约 1.56 GB；保留 build manifest、logs、capture、prefix 和 terminal audit。目录由 1.7 GB 降至 26 MB。
- 2026-11-07：`results/SBI_0.1C/` → `results/11D/`；`results/joule_mj1_7d_*/` → `results/7D/<去前缀>/`；`results/degradation_priors/`、`degradation_calibration/` → `results/7D/`；`VITO`/旧 SBI → `results/legacy/`。训练权重移到 `model/`。
- 2026-11-06：清理空目录与未引用诊断文件，归档到 `scratch/results_cleanup_20261106/`。
