# 当前任务

V2.5 架构重构 Slice 3（单主对话原生 `subagent` 树 + 多 Issue 并行 Worktree 自治闭环）已在分支 `feat/t3-team-workflow-v25` 完成实现、单测、部署及 live T3 恢复冒烟，等待跨家族只读复核（`claudeAgent / deepseek-v4-flash`, `effort=high`）终核。

- **交付**：`WorkerSubtask[]` 写隔离校验、`validateSingleLeaderSubagentTree`、`validateMergeAndCloseGate`、`formatIssueStageComment`（[task-contract.ts](workflows/task-contract.ts)）、`resolveSingleLeaderRoleDefaults`（[model-policy.ts](workflows/model-policy.ts)）、`mode:"leader-ledger"` 与 `singleLeaderSubagent` 冒烟（[research-team-v25.ts](workflows/research-team-v25.ts)）、`--allow-replace-v242` 误覆写保护（[deploy.mjs](workflows/deploy.mjs)）、网页端多 Issue 派发模板（[workflows/README.md](workflows/README.md)）及 61 项回归测试（[test_t3_team_workflows.ts](tests/test_t3_team_workflows.ts)）。
- **已核验**：`node --test tests/test_t3_team_workflows.ts`（61/61）、`deploy --variant=v25`（`b70d6690...`）、`deploy --variant=v242 --check`、`git diff --check`、live T3 `singleLeaderSubagent` 冒烟（`5d44ba84d64736bdb4ae13ed3f760d9d`）及 `leader-ledger` 断点恢复闭环（`36d09c28f4cd1c32e79595613fc6457e`）。
- **V2.4.2 保护**：活跃/历史 V2.4.2 归属、`2fa9a96e...`、主树、定时任务及 `~/.t3/workflows/betabattery-team-v242.ts`（`a89c5bb...`）均未改动。
- **待办**：完成针对 Slice 3 精确 Commit SHA 的跨家族只读复核。
