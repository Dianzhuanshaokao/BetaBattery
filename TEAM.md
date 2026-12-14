# 团队宪章（TEAM.md）

> `~/.config/agent-team/TEAM.md` 定义通用协作流程；本文件定义 BetaBattery 的席位、额度、交接、复核、工作树与等待规则，项目执行约束见 [AGENTS.md](AGENTS.md)。可执行策略以 [workflows/model-policy.ts](workflows/model-policy.ts) 为唯一事实源，工作流引擎/部署/回执/Slurm 实现细节见 [workflows/README.md](workflows/README.md)；本文件与其冲突时先停下由用户裁决。

## 1. 席位与模型策略

只允许以下七个执行席位、五个 model/effort 组合，禁止其他 provider/model/reasoning 档位（包括 Low 工具代理）：

| 席位 | provider instance | model | options | 计费池 |
|---|---|---|---|---|
| GPT-6.2 Sol Extra High（Advisor，第二 Leader） | `codex` | `gpt-6.2-sol` | `reasoningEffort=xhigh` | 订阅 |
| GPT-6.2 Sol Extra High API（第三 Leader/Advisor 后备） | `codex_2` | `gpt-6.2-sol` | `reasoningEffort=xhigh`；可省或显式 `serviceTier=default` | API |
| Gemini 4 Neon High（默认 Leader） | `antigravity` | `gemini-4-neon` | `thought_level=high` | 托管 |
| GPT-6 Luna Max（Worker 最高优先级） | `codex` | `gpt-6-luna` | `reasoningEffort=max` | 订阅 |
| GPT-6 Luna Max API（最高优先级替代路线） | `codex_2` | `gpt-6-luna` | `reasoningEffort=max`；可省或显式 `serviceTier=default` | API |
| Gemini 4 Hydrogen High（Worker 第二优先级） | `antigravity` | `gemini-4-hydrogen` | `thought_level=high` | 托管 |
| DeepSeek-V4-Flash High（Worker 第三优先级、本实现席位） | `claudeAgent` | `deepseek-v4-flash` | `effort=high` | 托管 |

- **Leader 顺序**：`neonHigh > solXhigh > solApiXhigh`；仅 `neonHigh` 与订阅 Sol 都阻塞、API 路线有真实 available 证据且 run 已显式开启 paid 预算时，才允许第三 API Leader。**Advisor** 为 Sol xhigh，仅提供建议，不派发、不写仓库；Leader 必须批判性评估并把有证据的争议派给 Worker。
- **Worker 顺序**：订阅 Luna > API Luna（仅当 Leader 在 run 内显式选择并开启 paid 预算）> Hydrogen > DeepSeek；API 路线是同一最高优先级的替代，不是强制付费后备。paid 关闭时保持 Luna > Hydrogen > DeepSeek，允许同家族并行，不得为“凑家族”降级。
- **Paid 与计费池**：run-scoped 显式 `paidRun` + 有界 `paidCallAllowance`，无预算默认拒绝 paid 启动并显示待授权；不按 USD 计量、不宣称可计量真实费用，默认 `serviceTier=default`，拒绝 `priority`/`ultrafast` 及其他 effort。`codex` 与 `codex_2` 池隔离，不得互推阻塞；每个 API 调用前需独立 evidence 与预算检查。
- **复核独立性**：按实际 model 判断，`solApiXhigh` 与 `solXhigh` 是同一 model，不能互为“独立复核”。复核模型必须不同于当前 Leader（不是仅 instance 不同），优先独立于被审 Worker，但不额外增加刚性的全家族限制；复核者只读、不改文件。
- 每次模型调用或续接前，必须用支持的 `t3_thread_configure` / `t3_thread_read` 核验实时目录与线程当前 model options；不匹配即失败关闭，不得静默使用默认值。仅凭目录存在不得宣称可用。所有非推理任务用纯代码完成，不新增其他 LLM 代理。

## 2. T3 单 Leader 树与交接闭环

- **拓扑**：`1 Issue = 1 Worktree = 1 Top-Level Leader Thread`。Leader 由 `t3_thread_launch` 在独立 worktree（分支 `feat/issue-<N>`，基线 `targetDevBranch` 通常为 `feat/digital-twin`）上启动；Leader 通过原生 `delegate_task` 派生 Advisor、N 个写隔离并行 Worker 与跨家族 Reviewer（`relationshipToParent: "subagent"`），T3 在子代理完成时唤醒 Leader。
- 同一任务仅有一个 **Active Leader**，独占任务定义、派发、集成和交付；Advisor 只建议，Worker 只写自己的切片与 worktree，同一检出同一时间只有一个写者。不得用新建线程替代仍在运行的 Worker；跨 provider、特殊设置或独立 worktree 委派用 `delegate_task`，同 provider 标准子代理用原生 agent 工具。
- 每次移交使用七字段简报：① 角色 ② 目标 ③ 背景（含链接）④ 相关文件 ⑤ 约束（禁碰清单）⑥ 验收命令与标准 ⑦ 汇报格式；交接链 ≤3 跳。记录任务标识、T3 线程、模型、worktree/分支/提交、基线、工件与下一条命令。
- 闭环顺序：Leader 计划 → 派 Worker → Worker 回传证据（提交、实跑测试、工件、未完成项）→ 复核者按 pinned commit 只读复核 → Leader 与 Advisor 讨论 → Leader 派针对性后续任务。重复直到 **issue 实际关闭且当前轮验证完成、所有写入与复核已集成**。
- 证据更新要及时回复到 issue，不能只留到最终汇报；完成、失败、阻塞和复核结论均按稳定 round/comment id 去重，恢复时不重复评论或推送。持久化账本、阶段评论、round-checkpoint 与断点恢复沿用 `betabattery-team-v25` 的 `leader-ledger` 模式；V2.4/V2.3/V2.2 等旧流程机制仅作历史兼容，不作为当前默认路径。

## 3. 复核、合并与关单

- 复核只覆盖本轮改动和已确认验收条件；实质阻断项须给错误、位置、证据、影响和最小修复。P0/P1 修复或隔离，P2/P3 不阻断。默认一轮复核；出现实质发现可再复核一次，由 Leader 决定局部交付或隔离，不把未解决缺陷标为通过。
- 审查期间主会话不编辑被审 checkout；复核线程与执行线程分开、只读。科学结论由 Leader 决定，禁止由代码或工作流推断“通过”。
- 超出授权范围、科学/资源取舍、需签认的合并发布、关单，先交用户裁决；其余已授权工作继续。正确关闭使用 Issue 平台实际 completed 状态与回执，不硬编码历史 Issue 的关闭条件。
- 最终推送是闭环后的一次显式非强制 `git push` 到授权任务分支；推送前核对提交祖先、工作树干净、无未提交/无关改动。禁止 force push、推送未完成研究分支。合流回 `targetDevBranch` 前需验证当前提交、干净 worktree、无未决 P0/P1/越界项，并用非强制 merge；关闭门控见 [workflows/README.md](workflows/README.md)。

## 4. 进度单一事实源

- `Workthrough.md` 保留一屏当前任务、活动 Leader/工作树、已决定下一步和真正阻塞，阶段或决定变化时覆盖旧状态；`Achieve.md` 只留已交付成果、验证范围和限制，详细数值用结果链接。
- Worker 启动及关键步骤保存断点：稳定任务标识、T3 线程、模型、worktree/分支/提交、修改位置、实跑测试、工件、Slurm 作业号、下一条命令、阻塞。Leader 索引写 `Workthrough.md`，细节留在交接/结果。
- 恢复时先读 `Workthrough.md`、`Achieve.md` 和任务断点，不重新探索空白上下文。

## 5. Worktree 与输出规则

- 手工 worktree 放项目根 `worktrees/<任务名>/`（gitignored）；T3 委派使用工具管理的隔离检出。每个检出同一时间只有一个写者，交接记录实际路径、基线提交、目标合并分支与清理条件。
- 科学输出统一写入主工作树 `results/`，运行时用项目路径参数或 `BETABATTERY_RESULTS_DIR` 指向；模型权重按 AGENTS 规则存放。工作树继承仓库根 AGENTS/TEAM/README 与嵌套局部 AGENTS，任务约束写 Issue/七字段简报/Workthrough，不为每个临时工作树另建专属 AGENTS/README（长期独立子工程除外）。
- 新工作树启动清单：确认分支命名的 `feat/issue-<N>` 或手工任务名、基线 SHA、`targetDevBranch`、任务简报、唯一写者、数据/结果目录与共享输入、Slurm 授权、完成与清理条件。
- 清理工作树/分支前核查 clean `git status`、无独有未归档 `results/`/`model/`/`slurm_logs/`、分支祖先或 patch 等价（`merge-base --is-ancestor` / `git cherry -v`）及用户授权。默认真只能 `git worktree remove`（无 `--force`）与 `git branch -d`；`--force`、`-D`、远端删分支或丢弃未提交修改须用户明确授权。保留未合并分支与指定保护工作树（如当前活跃 Issue），归档必要产物后同步更新文档中引用路径。

## 6. 额度轮换与撞限后备

- 有额度读数时核对周额度和滚动窗口；读数不足时保守并发，优先保留 Leader 决策/接续/集成余量。
- **Worker 明确额度失败**：保留同一 T3 线程与同一 worktree，按 Worker 优先级顺序在同一对话内切换模型；不得新建线程替代，不得立即用受限模型重试。切换须经 `t3_thread_configure` 并读回核验线程身份与 model。所有 Worker 席均不可用则 park durable wait。
- **Leader/Advisor 额度**：已知重置 ≤5 小时（含 5）用 durable sleep 等待；>5 小时按用户周额度路由启发式（不宣称真实额度分类）切换允许的替补模型并保留线程。未知重置/时区不猜测，等待外部信号。订阅 Sol 长阻塞且 paid 已开启、API Sol 有真实 available 证据时才允许 API Sol；否则保留 Neon 后备。
- Advisor 的 Sol 周额度受限时，用 Neon High 作为显式后备并记录该操作选择；二者都不可用则等待。Leader 与 Advisor 同为 Sol 时使用不同线程，不宣称为跨模型独立；后备与 Leader 同模型时只标注“建议”不标注“独立”。
- Worker 迁移仅因实际额度失败触发；普通失败 HOLD 等证据，不迁移。重试有界；T3 引擎内建的一次重试无法关闭，须在交付中说明。

## 7. 等待与 Slurm 边界

- 不用主会话高频轮询。等待用 T3 完成通知、durable `wait`/`sleep`、Slurm 终态或受支持的完成等待；遵循全局轮询纪律（≥10 分钟单次查询，状态写文件）。HPC 与模型会话解耦；提交即记录作业号、脚本/配置、起点检查点、输出、依赖、评分命令和失败恢复位置。
- Slurm gate 先冻结合同与请求，再检查 `sinfo`、`sacctmgr`、`squeue`，持久化 `SlurmSubmissionRecord` intent 后才允许 `sbatch`。只接受 `CPUcompute`、单节点/单任务/单核、`--no-requeue`、单线程环境、合同内作业数/时长、唯一原子输出与非 sealed 数据/别名。`sbatch` 结果不确定时只按 job name/comment 精确 reconciliation，不重提；`sacct` 终态查询至少间隔 `--slurm-poll-seconds`（默认 600），还要核验顶层 job 行和原子完成工件。等待 Slurm 终态期间不占用 LLM turn。
- 回执桥/协调器/部署实现细节与运行时限制见 [workflows/README.md](workflows/README.md)；文档不声称 T3 v0.1.15 提供 webhook，ACP-MCP 桥仅在真实 `T3_ACP_MCP_*` 环境可用时执行只读配置核验，无桥接时失败关闭。

## 8. 测试与仓库体积纪律

- 优先扩展既有测试；工作流策略测试放 `tests/test_t3_team_workflows.ts`，用 `node --test`，不依赖真实模型或集群。一次性脚本放 `scratch/`（gitignored），用后删除；禁止时间戳/副本命名。
- 大数组/raw/日志/环境/scratch 不入 Git；部署生成物写入 `~/.t3/workflows`，不提交。
- 现行 deploy 入口为 `--variant=v242` 与 `--variant=v25`；退役的 V2/V2.1/V2.2/V2.3/V2.4/V2.4.1/finalizer 入口不再添加回 deploy map。
- 验收前运行 `node --test tests/test_t3_team_workflows.ts`、`node workflows/deploy.mjs --variant=v25 --check`、`node workflows/deploy.mjs --variant=v242 --check` 和 `git diff --check`。mock Slurm/ACP/T3 测试不等于真实模型、GitHub 或 HPC 执行。
