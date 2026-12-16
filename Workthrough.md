# 当前进展（Workthrough.md）

## 主线

- 分支 `feat/digital-twin`（主树 `/home/zxsun/BetaBattery`）。
- 已收尾并合入：Stage A CCCV 引擎（Issue #31）、数字孪生 Path 1 边界（Issue #33）、单核优化与多进程基准（Issue #36，单核单圈 5.304→1.977 s，16 核 1541.6 轨/小时）。test48 已用完并封存，不再使用。
- 活跃工作树（2 个）：
  - Issue #38：分支 `feat/issue-38`，工作树 `/home/zxsun/.t3/worktrees/BetaBattery/feat-issue-38-1cd9999ff4dbca83`
  - Issue #39：分支 `feat/heterogeneous-model`，工作树 `/home/zxsun/.t3/worktrees/BetaBattery/feat-issue-37-nonlinear-7503a4cc2ea1f5ca`

## Issue #38（非等温 / 可逆容量机制）

当前进度见该工作树的 `Workthrough.md`：Wave 1B v7 四个作业 62545–62548 均失败（FAILED 1:0），部分诊断图和阶段报告草稿已保存；等待路由核对后重跑或调整。

## Issue #39（非均质老化机制）

当前进度见该工作树的 `Workthrough.md`：已完成三芯（54/55/71）clean 11D + prior 7D 连续轨迹（cycles 101–500），固定 k 驱动与共享阈值离线筛查完成；三芯均未复现实测 late knee；正式 clean 7D 标定与整芯留出预测尚未启动，等待用户审批 `results/CCCV/issue39_heterogeneity/clean7d_early_approval_request.md`。

## 已完成的仓库治理（2026-12-16）

- 分支从 35 个清理到 4 个（`feat/digital-twin`、`feat/issue-38`、`feat/heterogeneous-model`、`master`），工作树从 21 个清理到 3 个检出（主树 + #38 + #39）。
- 已停用 V2.5/V2.4.2 工作流：`workflows/` 代码从仓库移除，`~/.t3/workflows/` 下已部署文件移到 `~/.t3/workflows-disabled/`。
- 旧 results 目录归档到 `/home/zxsun/archive/betabattery-pre-gov-20261216/`，旧 slurm 日志归档。
- 备份：GitHub tag `pre-governance-20261216`；git bundle `/home/zxsun/backups/pre-gov-20261216/BetaBattery-allrefs-20261216.bundle`。