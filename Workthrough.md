# 当前任务

## Issue #37 非线性退化机理（阶段二已收口，当前无运行作业）

- Worktree：`/home/zxsun/.t3/worktrees/BetaBattery/feat-issue-37-nonlinear-7503a4cc2ea1f5ca`（分支 `feat/issue-37-nonlinear-degradation`，基线 `c340829`）；结果统一写主树 `results/CCCV/issue37_nonlinear_degradation/`，新阶段产物均在独立子目录，未覆盖阶段一结果。
- 当前结论（阶段一+二）：官方 CCCV 逐圈 wetting/dryout 边界与 EC 外账接入双支路后，Cell55 RPT200→M 的官方绝对衰减尺度恢复（P0 100 圈 29.956086 mAh ≈ 官方归档 29.96 mAh/100 圈），P0/P1 一致性与守恒全通过；官方尺度下 P3 r=4 local LAM 异质性仍未出现正反馈或容量拐点（P3−匹配均匀基线 100 圈末值 −2.03e-5 mAh，分流仍向弱衰退支路转移、湿边界份额偏差 ≤1.49e-7）；P2 固定接触电阻异质性仅带来相对匹配均匀基线 +0.0316 mAh/100 圈的额外衰减（约 0.1%，且减速：早/晚 10 圈斜率 −4.51e-4→−2.08e-4 mAh/圈，份额偏差 0.0961→0.0920 减小），亦无正反馈。当前证据不支持局部 LAM 单独或固定接触电阻触发 knee，P4 不提出（无独立演化证据）。**阶段二已收口（2026-12-15）**，结果与图已同步 GitHub #37（评论 7723773489）及主树结果索引，不再消耗剩余预算。
- 待办：当前无待办。如需继续，待用户决定阶段三是否纳入随损伤演化的接触电阻/压力、析锂可逆性或干涸边界验证，并给予新资源预算；阶段二不关单、不合流、不改正式基线。
- 资源账本：总计 **365 min / 480 min（6.08 / 8 核时）** 按申请核时；阶段一 220 min；阶段二 11 作业共 145 min（62393 8+62394 5+62395 5+62396 5+62397 5+62398 5+62399 25+62400 12+62401 30+62402 10+62403 35；含 62393–62397 五个修复前失败作业，未自动重投）；余 **115 min（1.92 核时）**。全部 CPUcompute 1 核单线程、`--no-requeue`、省略 `--mem`；无运行作业。
- 阻塞：无。质量标志保持 `release_ready=false, parameter_truth_available=false, verdict_emitted=false, exact_waveform_match=false`。

## 当前主线（`feat/digital-twin`）

- 已完成并合入：Stage A CCCV 引擎（[Issue #31](https://github.com/Dianzhuanshaokao/BetaBattery/issues/31)，成果冻结保留）、数字孪生 Path 1 科学边界（Issue #33，保持 `release_ready=false`，并非全精度通过）与数值等价的单核优化及多进程吞吐基准（[Issue #36](https://github.com/Dianzhuanshaokao/BetaBattery/issues/36)，单核热态单圈 `5.304→1.977 s` / **2.68×**、完整 RPT400 `111.61→68.42 s` / **1.63×**、16 物理核 `1,541.6 轨/小时` / **26.3×** 相对未优化单核且位级一致；运行时缓存强制启用，旧速度基线回退已移除）。六芯 `9/13/69/80/77/21` 评分及未执行的配对 overhang smoke 已退役；本阶段没有再次使用 `test48`。科学证据与数据边界见 [CCCV 结果索引](results/CCCV/README.md#issue-33-第五轮实测精度) 与 [Issue #36 基准索引](results/CCCV/README.md#issue-36-单核优化与多进程吞吐基准)。
- 当前主线按 Issue #37（双支路局部损伤/非线性拐点机理）、#38（非等温/可逆容量机制与干净 Dev51 11D+7D 重建、条件六芯评估）推进；活动工作树、交接与阻塞见对应 Issue 与 T3 线程。

### 后续事项（新 Issue）

- 扩展冻结的 11D+7D 基线物理，覆盖非等温、未记录静置和可逆镀锂动力学。
- 可选执行干净 Dev51 `3×128` 11D 试点；任何未来六芯评分前先完成该 lineage 门控。

## V2.5 工作流架构升级（workflows）

V2.5 架构重构 Slice 3（单主对话原生 `subagent` 树 + 多 Issue 并行 Worktree 自治闭环）已完成审查指出的 P1 与 P2 修复并通过 62 项测试与 live T3 正反双向实跑，等待跨家族只读最终复核（`claudeAgent / deepseek-v4-flash`, `effort=high`）。

- **已核验**：`node --test tests/test_t3_team_workflows.ts`（62/62）、`deploy --variant=v25`（SHA-256 `99929c9d46b5c10cc3f8075b6fc60cc52ddd33d93a9a60bf035911a806d887e9`）、`deploy --variant=v242 --check`、`git diff --check`、live T3 跨轮省略 pending 阻断反例（`b46159a345879c34fe275307e1e8a2ea`）与 Reviewer 消解 + 合流后闭环正例（`9c7c3a41a9dcd8a86ebe468231e2dbab`）。
- **V2.4.2 保护**：活跃/历史 V2.4.2 归属、`2fa9a96e...`、主树、定时任务及 `~/.t3/workflows/betabattery-team-v242.ts`（`a89c5bb...`）均未改动。
- **待办**：完成最终只读复核并收尾汇报。

## 仓库维护（2026-12-14，已完成）

- Issue #33 遗留工作树（A 组 R5 子代理 20 个；B 组早期 R1–R4 20 个）已全部清理：移除 40 个工作树、删除 40 个本地分支（其中 B 组 18 个 patch 等价分支经授权后 `-D`，2 个脏工作树经授权丢弃草稿后强制移除）；清单见 `results/workflows_cleanup_v25/worktree_cleanup_issue33_postpush.json`。
- 后续分支、远端与旧工作树清理：删除 7 个冗余本地分支（`feat/cccv-engine`、`codex/7d-degradation-parameters`、`codex/mscc-core`、`codex/mscc-env`、`codex/sbi-0p1c-physical-prior`、`feat/t3-team-workflow-v25`、`feat/stage-a-11d-train`）与 7 个已合入/patch 等价 `origin` 远端分支；移除 8 个旧工作树（6 个干净旧树的对应分支保留，`feat/t3-team-workflow-v25` 与归档旧模型后的 `feat/stage-a-11d-train` 分支一并删除）。归档日志与旧模型分别在 `results/workflows_cleanup_v25/preserved_slurm_logs/` 与 `preserved_models/stage-a-11d-train/`（均被 `.gitignore` 忽略）。
- 当前状态：工作树 11（主树 + 7 个 Issue #36 相关 + 3 个保留旧树 `feat/mj1-p1-rpt100-anchor`、`mscc-n8-v5`、`stage-a-nonlinear-m3`），本地分支 23，远端分支 3；主工作树干净且 Issue #36 开发树未触碰。
