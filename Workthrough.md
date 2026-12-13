# 当前任务

V2.5 Workflow Engine Slice 2 已在隔离分支 `feat/v25-workflow-engine`、基线 `a362c7f` 完成实现、验证并提交。

- **交付**　V2.5 workflow、fenced watcher/outbox/event log、严格回执补发、Slurm intent/reconcile/terminal gate、文档和退役入口已整理；V2.4.2 workflow source 与活跃 run 未触碰。
- **验收**　`node --test tests/test_t3_team_workflows.ts`：57 passed，40.13 s；`deploy --variant=v25 --check` 与 `deploy --variant=v242 --check` 均通过；脚本 `node --check`、`git diff --check` 通过。
- **范围限制**　使用隔离临时 Git 仓库和 mock T3/ACP/Slurm CLI；未运行真实模型、GitHub 写入、T3 workflow run 或 Slurm 作业。T3 v0.1.15 没有 webhook/`t3 thread configure` CLI；schedule_task watchdog 需部署方显式配置。
- **阻塞**　无。
