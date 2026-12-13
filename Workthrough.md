# 当前任务

V2.5 工作流升级（`betabattery-team-v25`）与 V2.4.2 之前旧版本安全清理已在分支 `feat/t3-team-workflow-v25` 完成主要实现与实测，等待跨家族独立审阅（`claudeAgent / deepseek-v4-flash`, `effort=high`）终核后定稿。

- **交付**：`betabattery-team-v25`（[workflows/research-team-v25.ts](workflows/research-team-v25.ts)）、[TaskContract](workflows/task-contract.ts)、[Slurm 预授权与对账](workflows/slurm-bridge.ts)、[Fencing/Outbox 本地协调器](scripts/t3_team_coordinator.ts)、[T3 回执桥](scripts/t3_receipt_bridge.ts)、旧入口退役（`deploy.mjs` 仅保留 `v242` 与 `v25`）及安全清理清单（主树归档 `/home/zxsun/BetaBattery/results/workflows_cleanup_v25/cleanup_manifest.md`）。
- **已核验**：
  - `node --test tests/test_t3_team_workflows.ts`（58 passed, 0 failed）、`deploy --variant=v25`（SHA-256 `2b837862...`）、`deploy --variant=v242 --check`、`git diff --check`。
  - live T3 `mode: "fixture"`（`e1060b004c7c8d924350927e807cbfa7`）、22 轮 110 门 live `smoke`（`47be6b22f45e64c8a6d207a4c6a1632a`：`110/110 acked`，`p50=2413ms`，`p95=2615ms`，`max=2814ms`，`0 timeouts/missed`）及混合 `smokeScript`（`b4594b656b101356d3e2e110cb2a696e`：`8/8`，`p95=2647ms`）。
  - Yanli 真实集群 `CPUcompute` 无害单核原子 smoke（`jobId: 62250`，节点 `c8`，`COMPLETED|0:0`，1 core，`OMP/OPENBLAS/MKL=1`）及 `test48`/`cell_9`/`sac`/2 核/`GPUcompute` 零提交拦截。
- **V2.4.2 保护**：活跃研究归属文件、主树、`fix/t3-v241-autohandoff`、`t3-9cb983ee`、`69381771...`、定时任务及 `~/.t3/workflows/betabattery-team-v242.ts`（`a89c5bb...`）均未修改或取消；外部观测到 `2fa9a96e7474449e6134b67a661139d8` 于 `2026-12-13T15:42:16Z` 停止于 `Verification gate expired: worker/2/0`。
- **待办/阻塞**：完成跨家族 `deepseek-v4-flash (high)` 只读源码审阅与 P0/P1 清零复核。T3 v0.1.15 无出站 wait webhook 与线程/run 永久删除 CLI（仅支持 `archive`）。
