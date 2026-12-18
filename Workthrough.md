# 当前进展（Workthrough.md）

## Issue #38 Round 2（`feat/issue-38`）

- Wave 1B v7 四臂 `62545–62548` 均为 `FAILED 1:0`，完整度 `0/4`。已归档[部分诊断图](results/CCCV/issue38_round2/track_a_physics/data/issue38_track_a_figure_manifest.json)和[阶段报告草稿](scratch/issue38_round2_stage_notes.md)。A-6 的探针修复 `81a5868` 与图表提交 `6fc7d8c` 留在子分支，等待合并。Track A 已确认的规则登记 12 个作业，历史补充批准和提交数待核对。
- 研究者决定保留独立原始孔体积差严格为零。`8c20fa7` 保留原孔体积记录并拦截重新分配湿孔目标的父状态。`5f64daa` 的代码基线沿用 321 项通过、按约定排除 4 项真实检查点用例的回归证据。Wave 1A-2 v15 父状态和 v7 四臂只作诊断。统一表示先做[方案检查](results/CCCV/issue38_round2/pore_state_representation_review.md)，验证另行安排。
- 工作记录 `f2302cf90fea83ef9c6a3de9bb2db4c2` 停在 `leader-slurm/2`。A-6 第 3 次订阅运行在启动前取消，第 4 次运行已完成。该次运行与 Leader 第 51–53 次运行均绑定 API 实例 `codex_2`，与 `paidRun=false` 不符。等待管理员核对路由，再对齐作业确认记录、按集成提交请 DeepSeek 做只看不改的检查，并向 Issue #38 回贴阶段报告。

## 主线

- 分支 `feat/digital-twin`（主树 `/home/zxsun/BetaBattery`）。
- 已收尾并合入：Stage A CCCV 引擎（Issue #31）、数字孪生 Path 1 边界（Issue #33）、单核优化与多进程基准（Issue #36，单核单圈 5.304→1.977 s，16 核 1541.6 轨/小时）。test48 已用完并封存，不再使用。
- 活跃工作树（2 个）：
  - Issue #38：分支 `feat/issue-38`，工作树 `/home/zxsun/.t3/worktrees/BetaBattery/feat-issue-38-1cd9999ff4dbca83`
  - Issue #39：分支 `feat/issue-39`，工作树 `/home/zxsun/.t3/worktrees/BetaBattery/feat-issue-37-nonlinear-7503a4cc2ea1f5ca`（上游协作分支 `origin/feat/Heterogeneous-model` 保留，待推送合并）

## Issue #38（非等温 / 可逆容量机制）

当前进度见该工作树的 `Workthrough.md`：Wave 1B v7 四个作业 62545–62548 均失败（FAILED 1:0），部分诊断图和阶段报告草稿已保存；等待路由核对后重跑或调整。

## Issue #39（非均质老化机制）

当前进度见该工作树的 `Workthrough.md`：已完成三芯（54/55/71）clean 11D + prior 7D 连续轨迹（cycles 101–500），固定 k 驱动与共享阈值离线筛查完成；三芯均未复现实测 late knee；正式 clean 7D 标定与整芯留出预测尚未启动，等待用户审批 `results/issue-39-heterogeneity/clean7d_early_approval_request.md`。

## 已完成的仓库治理（2026-12-16）

- 分支从 35 个清理到 4 个（`feat/digital-twin`、`feat/issue-38`、`feat/issue-39`、`master`），工作树从 21 个清理到 3 个检出（主树 + #38 + #39）。
- 已停用 V2.5/V2.4.2 工作流：`workflows/` 代码从仓库移除，`~/.t3/workflows/` 下已部署文件移到 `~/.t3/workflows-disabled/`。
- 旧 results 目录与旧 slurm 日志已清理（归档目录已按用户要求删除）。
- 备份：GitHub tag `pre-governance-20261216`；git bundle `/home/zxsun/backups/pre-gov-20261216/BetaBattery-allrefs-20261216.bundle`。