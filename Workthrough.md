# 当前任务

基础MSCC引擎V1已交付；当前在分支 `codex/mscc-engine` 完成对应 [Issue #29](https://github.com/Dianzhuanshaokao/BetaBattery/issues/29) 的四阶段整改代码、消融实验与合同收敛，稳定约束见 [AGENTS](AGENTS.md)，已交付基线见 [Achieve](Achieve.md)。

## 已完成阶段状态

| 阶段 | 范围 | 当前状态与证据 |
| --- | --- | --- |
| 阶段一（P0 文档/元数据收敛） | 协议/因果序/Solver 写实/`47442` 历史账本 | **已完成**：统一 80% SOC / 4.2V CV→0.175A 截止与“11D→热续接→7D→MSCC”序；`joule_mj1_adjacent_rpt_mscc.py` 写实记录 `IDAKLUSolver`；修正 9 芯 `protocol_history` 笔误 |
| 阶段二 A1（跨电芯 11D 消融） | 188D `std <= 1e-10` 屏蔽、SVD rank-5 投影、`150` 样本微调与评估 CUDA 修復 | **已完成（`47605`，`c1`/`CUDA`）**：相对 `47593`（val `66.8873`/test `49.7800`），`noise_floor_188d` 降至 `23.6016`/`27.2817`，`svd_rank5` 降至 `12.1337`/`13.4604`；`150` 样本微调将 `cell 22/43/66` held-out 降至 `2.2361/2.5221/2.4877`（[消融索引](results/MSCC/README.md#47605-缩放噪声屏蔽svd-秩-5-与目标电芯轻量微调消融)） |
| 阶段二 A2（旧 11D CLI 对齐） | `sbi_0p1c_{closed_loop,real_identification}.py` `load_config` 修复 | **已完成**：[test_sbi_0p1c_closed_loop.py](tests/test_sbi_0p1c_closed_loop.py)、[test_sbi_0p1c_real_identification.py](tests/test_sbi_0p1c_real_identification.py) 转绿 |
| 阶段三 A/B（Twin 与 `21D` 合同） | `TwinEstimator` 粒子似然 + `PrivilegedObservations`/`21D` 全链路迁移 | **已完成**：重写 [posterior.py](src/twin/posterior.py)（RPT 门控、系统重采样、单调锚点钳位、`q95-q05` RMS、RNG 序列化）；[contracts.py](src/lifecycle/contracts.py)/[deep_ensemble.py](src/transition_model/deep_ensemble.py)/[env.py](src/rl/env.py)/[features.py](src/rul_prediction/features.py)/`degradation/*` 全部切换至 `negative_electrode_potential_v` 与 `21D` 并保留显式版本化迁移器 |
| 阶段三 C（MSCC 7D 预检与 Track A 实景同化） | 40 样本 5c/100c 预检 + Track A SEI 2D `real_p2d_anchor` 32 粒子 100 圈集群同化 | **已完成**：`47606`（5c）与 `47609/47610`（100c）均 `39/40` 完成（仅 SEI SNR 达 `1.545 / 0.978`，5 弱维 `SNR <= 0.036` 保持先验主导、冻结 Track B）；集群 `47650_[0-31] + 47651` 完成 `cell_8` RPT200→300（`47423`）32 粒子同化（`32/32`, `ESS=18.464`, SEI `post/prior=0.7285 / 0.6083`, `90% CI` 覆盖目标, 5 弱维 `0.9768–1.0106`, Twin `SOH=89.167%±0.269%`）（[MSCC索引](results/MSCC/README.md)） |
| 阶段三 D（11D 端点深化与 `0.1C` P2D 回放） | 白化条件 SVD、条件噪声/dropout、`_embedding_net` 微调及真实 `0.1C` P2D 回放 | **已完成（`47683/47686/47689/47692/47695` GPU + `47711/47699` CPU）**：仅依据 `validation=[12,38,73]` 冻结的 `stage1b_svd2_w_n015_d01` 将 `val/test NLL` 降至 `1.4365 / 1.5232`；独立测试芯（`cell 22/43/66`）`N=150` `embedding_only` 降至 `1.3306±0.0479`（3 种子）；`0.1C RPT200` P2D 回放（`21/21`）将测试芯均值电压 RMSE 由 `68.38 mV` 降至 `35.54 mV`（zero-shot）/ `33.15 mV`（`emb_full`, `std 4.94 mV`）（[MSCC索引](results/MSCC/README.md)） |
| 阶段四（冗余文件与早期产物清理） | 死代码壳、全部 `template/`、`.claude/`、早期 `results`/旧 `model` | **已完成**：先移除 6 个死 forwarded shim、孤儿 `sbi_0p1c_dfn_pilot.sbatch` 与 8 个 worktree；继于 2026-11-16 清理全部 `template/`（含剩余 8 模板 JSON）、`.claude/`、`sbi-logs/`、`scratch/mj1_author_source.gsMH8l`、`<47400` 过期 `slurm_logs/`、`results/7D/degradation_priors/` 未跟踪缓存、`47011/47031` 等早期 MSCC 产物、`endpoint_sbi_deepened/` 淘汰中间目录（共释放约 `51.88 GiB`）及 6 组旧 `47593`/`47605` 跨芯端点权重（`model/11D/endpoint_sbi_shared_*`），并更新 [model/README](model/README.md) 发布/微调/使用说明；保留 `endpoint_rpt200_interval_mean/`、`kaiti_sensitivity/` 与全部正式基线/优胜工件（[configs/AGENTS.md](configs/AGENTS.md#4-configstemplate-清理与恢复)） |

## 待办与决策阻塞

1. **当前物理与校准未竟边界**：
   - `stage1b_svd2_w_n015_d01` 与 `emb_full` 在 `cell 22/43/66` 真实 `0.1C` P2D 回放中均值电压 RMSE 仍为 `35.54 / 33.15 mV`（略高于 30 mV 开发参考线），且全系列仍为 `parameter_truth_available=false`、`scientific_acceptance=false`、`verdict_emitted=false`。
   - Track A 当前在 `real_p2d_anchor` 验证闭环上仍使用未标定尺度（`noise_scales_version="uncalibrated_fisher_ruler_fallback"`、`noise_calibrated_from_hardware=false`），5 个非 SEI 弱退化维依据契约 §5.2 继续冻结全局 Track B 放大。
2. **后续待授权阶段**：
   - 接入真实 MJ1 多圈硬件观测与实验级噪声 / `q95-q05` 尺度标定；
   - 启动 Transition / SafetyShield / SAC / RUL 全寿命训练及六策略对照；
   - 提交当前分支收敛与 GitHub Issue `#29` 最终同步。
