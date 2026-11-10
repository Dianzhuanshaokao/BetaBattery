# 端点条件 11D SBI 先验采样数据集（47033）

本目录是从 RPT200 满充 checkpoint 出发、对 200 个注册 11D 先验候选执行真实 0.1C CC-CV 放电得到的数据集。它是端点 SBI 的训练输入候选集，不是已训练后验，也不构成参数真值或模型适用性结论。

## 采样与输入

- 候选：`sample_prior(configs/sbi_0p1c_prior.json, 200, seed=0)` 的联合拒绝采样；`proposal_acceptance_fraction≈0.511`，无 clip/refill。
- 固定 7D：100→200 区间后验均值；固定隐态/储液/边界：既有显式迁移假设。
- 每个成功候选只执行 RPT200 0.1C CC-CV 完整放电（batch 0）；不跑 0.5C 模式或 MSCC。
- 观测：`(100,2)` float32 `[Q_Ah/3.5,(V-2.5)/1.7]`；条件特征 24D。

## 结果

| 量 | 值 |
| --- | ---: |
| 候选数 | 200 |
| completed | 116 |
| forward_failed | 84 |
| state_mapping_failed | 0 |
| configuration_error | 0 |
| 90/10 切分 | 104 train / 12 validation |
| 作业耗时 | 51 分 32 秒 |

84 个候选的真实 0.1C 前向未完成；这些失败按候选 ID 保留在 `attempts.json`，不重试、不补抽、不替换。成功行仍受该求解成功选择效应影响。

## 证据

- [manifest.json](manifest.json)：状态、候选/完成/失败计数、特征名、切分、选择效应说明。
- `completed_samples.npz`：candidate_ids/theta/observations/condition_features。
- `attempts.json`：全部 200 次尝试与失败诊断。
- `train_ids.npy` / `validation_ids.npy`。

## 边界

- 候选是注册先验的全局样本，但只覆盖一个 cell/RPT 端点、一个固定 7D 向量和一组显式隐态假设。
- 没有选择 endpoint likelihood/noise；观测是确定性模型前向；实测 Q–V 只作 condition。
- 尚未训练 posterior、未做 SBC/TARP/P2D 验证；成功选择效应必须保留。
