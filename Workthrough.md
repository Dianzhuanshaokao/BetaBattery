# 当前任务

分支 `codex/mscc-engine` 已完成 [Issue #29](https://github.com/Dianzhuanshaokao/BetaBattery/issues/29) 端到端闭环代码、任意起点 Mode A/B 接入以及 `cell_20` 四起点（`RPT100/200/300/400→500`）真实 `0.1C RPT` 集群滚动实算与容量对照可视化（[Achieve](Achieve.md)）；当前待用户确认是否关闭 Issue #29、是否提交推送，以及后续真实 MSCC 遥测噪声标定与 Stage B–F。

## 已完成阶段状态

| 阶段 | 范围 | 当前状态与证据 |
| --- | --- | --- |
| 阶段一–四与多 RPT 11D / Stage IV 基线 | RPT200 11D（`stage1b_svd2_w_n015_d01` / `emb_full`）、Track A 单/多区间、`47859–47996` 根容差与 [endpoint_sbi_multi_rpt_deepened](model/11D/endpoint_sbi_multi_rpt_deepened/README.md)（`90/90` P2D 回放 `42.15–47.81 mV`）、`48002` `cell_8` `p2d_anchor` `RPT200→300→400` | **已完成**：详见 [Achieve](Achieve.md) 与 [MSCC索引](results/MSCC/README.md) |
| 仓库模块化重构与任意 RPT 通用端口 | 四大核心域 `data_processing` / `identification_11d` / `identification_7d` / `mscc_simulation`，统一 `scripts/sbi_0p1c.py`、`joule_mj1_adjacent_rpt_mscc.py`（Mode A/B + M/D/H 改写）与 `joule_mj1_mscc_closed_loop.py` | **已完成**：支持任意 `start_rpt >= 0` Mode A 热加载与 Mode B 外源 `0.1C Q-V` 冷启动、RPT 增量 delta 容量基准修复与 `plot_mscc_closed_loop_capacity.py` |
| `cell_20` 多起点真实硬件 `0.1C RPT` 滚动闭环与可视化 | `c10`/`c11` 上提交 `48174–48177`（`start100/200/300/400 → RPT500`，Mode B→Mode A `pm50`，32 粒子 Track A，终点 `snapshot_0p1c` 回退）并绘制 [容量对照图](results/MSCC/closed_loop_cell20_capacity_comparison/cell_20_rolling_capacity_comparison.png) | **已完成**：4 组全部 `COMPLETED/0:0`（`10/10` 区间、`32/32` 粒子），MAE `0.093–0.139 Ah`，已产出 [容量对照摘要](results/MSCC/closed_loop_cell20_capacity_comparison/README.md) |

## 待办与决策阻塞

1. **决策待确认**：等待用户依据 `48174–48177` 实测结果与可视化图确认是否关闭 [Issue #29](https://github.com/Dianzhuanshaokao/BetaBattery/issues/29) 及 Git 提交/推送范围。
2. **已知科学边界与后续条件就绪后待办**：
   - `48174–48177` 使用 `cell_20` 真实 `0.1C RPT` 观测并将 `DMHMD` 协议改写为 4D MSCC（`exact_waveform_match=false`），观测噪声仍为未标定 `uncalibrated_fisher_ruler_fallback`（`noise_calibrated_from_hardware=false`），全局 Track B 冻结（`track_b_status="frozen"`），产物均标 `parameter_truth_available=false`、`verdict_emitted=false`。
   - 后续接入真实多圈 MSCC 实测遥测标定 `q95-q05`/噪声尺度、覆盖 `RPT500` 及连续 MSCC 累计吞吐量偏移的条件 11D 扩展微调，以及 Transition / SafetyShield / SAC / RUL（Stage B–F）训练。
