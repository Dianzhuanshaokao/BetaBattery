# 模型与运行入口

`feat/cccv-engine` 的 [CCCV 区间入口](../scripts/joule_mj1_cccv_interval.py) 在 `--seven-d-mode cccv_model` 下默认使用 Phase 3 的模型组合。传入同芯原生满充检查点即可使用这一组合，检查点需要位于 RPT200、300 或 400。

| 工件 | 路径 |
| --- | --- |
| 条件 11D 规范和本机权重 | [R1+R2 条件 11D](11D/joule_mj1_stage_a_m1_conditional_11d_r1r2/README.md) 下的 `estimator_spec.json` 和 `estimator.pt` |
| 容量代理 | 同一 11D 目录下的 `train9_q25_local_phys_mmse_cell_equal.joblib` |
| CCCV 7D-B | [joule_mj1_cccv_interval_model.json](7D/joule_mj1_cccv_interval_model.json) |

权重和容量代理是本机文件，Git 跟踪模型规范和 7D-B JSON。Phase 3 的留一折模型仍在 [留一模型目录](../results/MSCC/joule_mj1_stage_a_closed_loop/seven_d_loo_models_7db/) 下，需用 `--seven-d-model-dir` 指定对应折。冻结批次的运行分组和成绩见 [CCCV 结果索引](../results/CCCV/README.md)。

MSCC 的多 RPT 条件 11D 和 N8/v5 工件分别位于 `worktrees/mscc_simulation` 与 `worktrees/mscc_n8_v5`。快照 `SBI_0.1C` 在 `codex/mscc-engine@c7ace8d` 保留，通过 `git archive c7ace8d model/11D/SBI_0.1C` 提取到复现目录，再用 `--model-dir` 或 `--eleven-d-model-dir` 显式指定。

## 历史模型恢复

- `endpoint_sbi_deepened`（单 RPT 端点与九份微调）及 `joule_mj1_7d_interval_model_corrected`（旧物理版本区间辨识）可在专用复现工作树从 `c22c366` 取回所需的一份模型。例如从任意项目工作树运行 `git archive c22c366 -- model/7D/joule_mj1_7d_interval_model_corrected | tar --keep-old-files -xf - -C "$historical_worktree"`，其中 `$historical_worktree` 是复现工作树的绝对路径。
- C2 四折权重与 v1–v4 冻结规格的恢复见 [结果归档索引](../results/README.md#issue-30-与-issue-31-阶段归档)。
- 原发布规格、条件变换与微调命令可通过 `git show c22c366:model/README.md` 查阅。旧模型仍按原协议和原物理假设解读。
