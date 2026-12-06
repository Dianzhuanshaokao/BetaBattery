# 模型与运行入口

`feat/cccv-engine` 的 [CCCV 区间入口](../scripts/joule_mj1_cccv_interval.py) 在 `--seven-d-mode cccv_model` 下默认使用条件 11D 与 **CCCV 7D-C** 模型组合（经 Dispatcher 批准方案 1B 提升）。传入同芯原生满充检查点即可使用这一组合，检查点需要位于 RPT200、300 或 400（RPT100 对 7D-C 主动 fail-closed）。

| 工件 | 路径 |
| --- | --- |
| 条件 11D 规范和本机权重 | [R1+R2 条件 11D](11D/joule_mj1_stage_a_m1_conditional_11d_r1r2/README.md) 下的 `estimator_spec.json` 和 `estimator.pt` |
| 容量代理 | 同一 11D 目录下的 `train9_q25_local_phys_mmse_cell_equal.joblib` |
| CCCV 7D-C（现行默认） | [joule_mj1_cccv_interval_model.json](7D/joule_mj1_cccv_interval_model.json) |

权重和容量代理是本机文件，Git 跟踪模型规范和现行默认 7D JSON。`7D-C` 的 18 折严格双留一模型位于 [7D-C 留一目录](../results/CCCV/stage_a_7dc_closed_loop/seven_d_loo_models_7dc/)，拟合报告见 [7D-C 拟合报告](../results/CCCV/stage_a_7dc_closed_loop/seven_d_fit_report_7dc.json)。旧 Phase 3 冻结 `7D-B`（SHA-256 `c5a3e6948c3f5fa8...`）可从提交 `4993db9` 恢复，其留一折模型保留于 [7D-B 留一目录](../results/MSCC/joule_mj1_stage_a_closed_loop/seven_d_loo_models_7db/)；运行分组和成绩见 [CCCV 结果索引](../results/CCCV/README.md)。

快照模型 `SBI_0.1C` 用于快照 11D 复现。权重可从 `c7ace8d` 提取到独立复现目录，再用 `--model-dir` 指定。
