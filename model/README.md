# BetaBattery 模型与工作树

每个活跃工作树最多放一套 11D 和一套 7D 模型。模型工件存放在该工作树的 `model/11D/` 或 `model/7D/`，共享数据和运行证据位于主检出的 `data/` 和 `results/`。

| 工作树 | 11D | 7D | 用途 |
| --- | --- | --- | --- |
| 主检出 `codex/mscc-engine` | [SBI_0.1C](11D/SBI_0.1C/estimator.pt) | CCCV 专用模型待训练 | Stage A。快照冷启动和原生 RPT 续接分开，续接使用同芯、同协议的原生检查点。 |
| `worktrees/stage_a_closed_loop` | [Stage A R1+R2 条件 11D](11D/joule_mj1_stage_a_m1_conditional_11d_r1r2/README.md) | [7D-B 连续反演模型](7D/joule_mj1_cccv_interval_model.json) | Issue #31 Stage A CCCV 闭环冻结模型（11D `57134` + Option H `K=1024, R<2.5 mAh`；7D-B 57 芯 Stage-1 GBR + 120 锚点 Stage-2 连续 `D_sei`）。`estimator.pt`（56 MB，SHA256 `fa4c53f70fdbf3516a776faad301dd5ff580917af99c1f29176ab1aa8d93c2dd`）与 `mscc_n8_v5` 同口径保留在工作树本地不入 Git；`estimator_spec.json`（SHA256 `94dc8cc6af5ffe173fda56123534f3bc928193a6053cec51f967fcf62598ec0c`）与 `joule_mj1_cccv_interval_model.json`（SHA256 `c5a3e6948c3f5fa83d044322b33d79154229776e1f9ec9afd1a02f35b654e5a6`）入仓。 |
| `worktrees/mscc_simulation` | [多 RPT 条件模型](../worktrees/mscc_simulation/model/11D/endpoint_sbi_multi_rpt_deepened/README.md) | 按运行合同传入显式参数或 Track A 后验 | MSCC Mode A 条件热加载。 |
| `worktrees/mscc_n8_v5` | [N8](../worktrees/mscc_n8_v5/model/11D/joule_mj1_phase2_n8_r1r2_atomic_svd10_s1/README.md) | [v5_rpt](../worktrees/mscc_n8_v5/model/7D/joule_mj1_mscc_7d_conditional_dev_frozen_v5_rpt/predictor_spec.json) | Issue #30 的冻结 MSCC 验证，保留原 `n8_s44` 起点口径。Stage A 的历史 N8 筛选和 48 路扫描也在此取用其原权重。 |

## 运行入口

在 `worktrees/stage_a_closed_loop` 运行 Stage A CCCV 闭环 [区间 CLI](../scripts/joule_mj1_cccv_interval.py)，加载本工作树 `model/11D/joule_mj1_stage_a_m1_conditional_11d_r1r2` 与 `model/7D/joule_mj1_cccv_interval_model.json`（及 `train9` 冻结代理 `train9_q25_local_phys_mmse_cell_equal.joblib`）；验证汇总见 [Stage A 闭环证据](../results/MSCC/joule_mj1_stage_a_closed_loop/README.md)。

在 Stage A 主检出中使用 [0.1C 快照 CLI](../scripts/sbi_0p1c.py) 和 [CCCV 区间 CLI](../scripts/joule_mj1_cccv_interval.py)。P1 起点回放通过 `--eleven-d-mode explicit --eleven-d-values` 传入同一检查点来源记录中的有效 11D 坐标。历史 B2 回放使用 N8 工作树或显式 `--model-dir`。

在 MSCC 工作树运行 [相邻 RPT CLI](../scripts/joule_mj1_adjacent_rpt_mscc.py)。Mode A 从该工作树默认加载多 RPT 条件权重。Mode B 用 `--eleven-d-source snapshot_0p1c --eleven-d-model-dir "$project/model/11D/SBI_0.1C"` 读取主检出的快照，其中 `$project` 是主检出绝对路径。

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
