# BetaBattery 模型与工作树

每个活跃工作树最多放一套 11D 和一套 7D 模型。模型工件存放在该工作树的 `model/11D/` 或 `model/7D/`，共享数据和运行证据位于主检出的 `data/` 和 `results/`。

| 工作树 | 11D | 7D | 用途 |
| --- | --- | --- | --- |
| 项目主检出 `feat/cccv-engine` | [SBI_0.1C](11D/SBI_0.1C/estimator.pt) 快照；正式 M1 按运行合同使用同芯起点 RPT 辨识输出 | CCCV 专用 7D 模型待训练；当前 `b0_corner`/`prior_mode`/显式向量仅作具名诊断输入 | Stage A 两段 CCCV。不得回退到 MSCC 专用 7D 权重或把诊断种子称为模型输出。 |
| 原分支 `codex/mscc-engine` | [SBI_0.1C](11D/SBI_0.1C/estimator.pt) 快照 | MSCC 按具名协议显式指定 | 保留 MSCC 路线与原有代码/结果。 |
| Stage A Phase 3 冻结开发对照（历史工作树） | `worktrees/stage_a_closed_loop/model/11D/joule_mj1_stage_a_m1_conditional_11d_r1r2/` | `worktrees/stage_a_closed_loop/model/7D/joule_mj1_cccv_interval_model.json` | 联合达标 `9/12`，仅作历史开发证据，不作当前 CCCV 7D 模型。[结果索引](../results/MSCC/README.md#issue-31-stage-a-cccv-与-p1) |
| `worktrees/mscc_simulation` | `model/11D/endpoint_sbi_multi_rpt_deepened/` | 按运行合同传入显式参数或 Track A 后验 | MSCC Mode A 条件热加载；与 CCCV 模型隔离。 |
| `worktrees/mscc_n8_v5` | `model/11D/joule_mj1_phase2_n8_r1r2_atomic_svd10_s1/` | `model/7D/joule_mj1_mscc_7d_conditional_dev_frozen_v5_rpt/` | Issue #30 的冻结 MSCC 验证，保留原 `n8_s44` 起点口径。Stage A 历史 N8 筛选和扫描只作原权重开发证据。[结果索引](../results/MSCC/README.md#issue-30-分阶段证据) |

## 运行入口

在 `feat/cccv-engine` 使用 [0.1C 快照 CLI](../scripts/sbi_0p1c.py) 和 [CCCV 区间 CLI](../scripts/joule_mj1_cccv_interval.py)。P1 可行性回放通过 `--eleven-d-mode explicit --eleven-d-values` 传入检查点来源记录中的有效 11D 坐标。正式起点采用同芯起点 RPT 的 11D 辨识模型输出并独立回放验证。[Stage A 闭环合同](../AGENTS.md#stage-a-cccv-闭环)

在 `worktrees/mscc_simulation` 运行 [相邻 RPT CLI](../scripts/joule_mj1_adjacent_rpt_mscc.py)。Mode A 从该工作树默认加载多 RPT 条件权重。Mode B 用 `--eleven-d-source snapshot_0p1c --eleven-d-model-dir "$project/model/11D/SBI_0.1C"` 读取快照模型，其中 `$project` 是当前 `feat/cccv-engine` 项目主检出的根路径。

需要同时使用快照与条件 11D 的 [MSCC 滚动闭环](../scripts/joule_mj1_mscc_closed_loop.py) 从主检出启动，并显式传入 `--eleven-d-model-dir "$project/worktrees/mscc_simulation/model/11D/endpoint_sbi_multi_rpt_deepened"`。

从主检出进入 MSCC 工作树时可设置共享路径。

```bash
project="$(git rev-parse --show-toplevel)"
export BETABATTERY_DATA_DIR="$project/data"
export BETABATTERY_RESULTS_DIR="$project/results"
cd "$project/worktrees/mscc_simulation"
export PYTHONPATH=src:.
```

## 历史模型恢复

- `endpoint_sbi_deepened`（单 RPT 端点与九份微调）及 `joule_mj1_7d_interval_model_corrected`（旧物理版本区间辨识）可在专用复现工作树从 `c22c366` 取回所需的一份模型。例如从任意项目工作树运行 `git archive c22c366 -- model/7D/joule_mj1_7d_interval_model_corrected | tar --keep-old-files -xf - -C "$historical_worktree"`，其中 `$historical_worktree` 是复现工作树的绝对路径。
- C2 四折权重与 v1–v4 冻结规格的恢复见 [结果归档索引](../results/README.md#issue-30-与-issue-31-阶段归档)。
- 原发布规格、条件变换与微调命令可通过 `git show c22c366:model/README.md` 查阅。旧模型仍按原协议和原物理假设解读。
