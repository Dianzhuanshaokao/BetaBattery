# 当前任务

基础 MSCC 引擎 V1 已交付；分支 `codex/mscc-engine` 已完成 [Issue #29](https://github.com/Dianzhuanshaokao/BetaBattery/issues/29) 端到端代码串联与无假设 P2D 锚点多区间闭环实算验收（[Achieve](Achieve.md)），当前仅剩真实硬件数据接入与 Stage B–F 后续学习，稳定约束见 [AGENTS](AGENTS.md)。

## 已完成阶段状态

| 阶段 | 范围 | 当前状态与证据 |
| --- | --- | --- |
| 阶段一–三 D（基础收敛与 RPT200 11D/Track A 基线） | 协议/Solver 写实、`stage1b_svd2_w_n015_d01` / `emb_full` 与 `0.1C RPT200` 回放、Track A 单区间及 `21D` 合同 | **已完成**：`47605`/`47683`–`47699`/`47711`（RPT200 `val/test NLL 1.4365/1.5232`，`0.1C` 测试集 `35.54 / 33.15 mV`）、[posterior.py](src/twin/posterior.py)/`21D` 全链路迁移与 `47650/47651` `cell_8` RPT200→300 同化完成（[MSCC索引](results/MSCC/README.md)） |
| 阶段四（冗余文件与历史产物清理） | `template/`、`.claude/`、死代码壳、早期 `results`/旧权重 | **已完成（2026-11-16）**：清理约 `51.88 GiB` 并更新 [model/README](model/README.md)；保留所有正式测试与优胜工件（[configs/AGENTS.md](configs/AGENTS.md#4-configstemplate-清理与恢复)） |
| Issue #29 Stage I–II（数值边界与两 mode 名义 RPT 检查点导出） | `REGISTERED_ALGEBRAIC_ROOT_TOL = 1e-10` 修复 `cell_33` RPT tail、可选完整名义 RPT 原生检查点写出及 `RPT300/400` 多 RPT 原生状态生产 | **已完成**：`47859`/`47860` 重验 40 样本预检 `40/40` 完成（[verified 预检](results/MSCC/mscc_7d_precheck_40_verified/precheck_summary.json)）；`47861`（`RPT300` `12/12`）与 `47862`（`RPT400` `12/12`）生成 `36/36` 原生检查点 |
| Issue #29 Stage III（多 RPT 11D 条件模型） | `RPT200/300/400` `36×1000` 先验池、`GPUcompute` 重训与全留出芯 `0.1C` P2D 回放 | **已完成**：`47948`/`47972`/`47974`/`47976` 完成 `34,793/36,000` 样本；`47977` 训练发布 [endpoint_sbi_multi_rpt_deepened](model/11D/endpoint_sbi_multi_rpt_deepened/README.md)（`204D` SVD 秩-4 白化，`train/val/test NLL 1.7192/1.8396/1.8489`）；`47978..47995` 覆盖 `val [12,38,73]` + 盲测 `[22,43,66]` × `RPT200/300/400` 真实 `0.1C` P2D 回放 `90/90` 完成（`42.15–47.81 mV`） |
| Issue #29 Stage IV（默认端到端闭环与 `RPT200→300→400` 滚动验收） | 相邻 RPT 默认接入多 RPT 11D + Track A + 终点检查点导出，[闭环编排](src/identification_7d/mscc_closed_loop.py)完成 RPT 门控多区间滚动 | **已完成**：`47996` 默认入口完成 `cell_8` 5 圈及 `RPT300` 导出可复辨识检查点；`48002`（`pm50 + 32 粒子`）完成零泄漏 `p2d_anchor` `RPT200→300→400` 双闭环滚动实算（[48002 摘要](results/MSCC/closed_loop_cell8_rpt200_400_pm50/closed_loop_summary.json)），同时如实保留 `47999` 随机高膜阻 draw 第 81 圈 `protocol_infeasible` 记录 |
| 仓库模块化重构与任意 RPT MSCC 通用端口 | 按四大核心域拆分 `data_processing` / `identification_11d` / `identification_7d` / `mscc_simulation`，统一 `scripts/sbi_0p1c.py`、`configs/mscc_simulation.json` 与 `joule_mj1_adjacent_rpt_mscc.py`（Mode A/B + M/D/H 改写），清理冗余旧包/脚本/配置/Slurm/失效测试 | **已完成**：四大包与统一 CLI 就绪（Mode A 任意 `start_rpt>=0` 热加载 + Mode B 外源 `0.1C Q-V` 冷启动 + 两 mode 名义 RPT 导出 + 历史 `native_state.pkl` 反序列化兼容）；待外部真机数据与 Stage B–F 后继开展 |

## 待办与决策阻塞

1. **当前物理与校准未竟边界**：
   - 真实 `0.1C` P2D 回放均值电压 RMSE 在 `stage1b_svd2_w_n015_d01`（RPT200 测试芯 `35.54 mV` / `emb_full 33.15 mV`）与多 RPT 模型 `endpoint_sbi_multi_rpt_deepened`（三 RPT 验证+测试芯 `42.15–47.81 mV`）下仍高于 `30 mV` 开发参考线，且全部产物保留 `parameter_truth_available=false`、`scientific_acceptance=false`、`verdict_emitted=false`。
   - `48002` 与 `48000` 对比表明：多 RPT 条件编码依赖 M/D/H 固定终点先验池训练，连续 MSCC 累积 `Throughput capacity [A.h]` 等时钟量会引发条件分布偏移，当前依赖足够后验抽样与粒子预算缓解；且观测噪声尺度仍为 `uncalibrated_fisher_ruler_fallback`（`noise_calibrated_from_hardware=false`），Track B 全局 7D 训练依契约 §5.2 继续冻结。
2. **后续外部条件就绪后待启动阶段**：
   - 接入真实 MJ1 多圈 MSCC 硬件实测数据并完成实验级观测噪声与 `q95-q05` 尺度标定；
   - 按需基于连续 MSCC 原生轨迹重新训练/微调多 RPT 条件编码以消除 M/D/H 累计吞吐量偏移；
   - 启动 Transition / SafetyShield / SAC / RUL 全寿命训练（Stage B–F）及六策略对照；按用户要求决定分支提交与合并。
