# 团队宪章（TEAM.md）

> `~/.config/agent-team/TEAM.md` 定义通用协作流程。本文件定义 BetaBattery 的席位、额度、交接和复核规则。项目执行约束见 [AGENTS.md](AGENTS.md)。持久工作流的可执行策略以 `workflows/model-policy.ts` 为唯一事实源；本文件与其冲突时，先停下由用户裁决。

## 1. 席位与角色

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

- **Leader 顺序**：`neonHigh > solXhigh > solApiXhigh`。仅 `neonHigh` 与订阅 Sol 都阻塞、API 路线有真实 available 证据且 run 已显式开启 paid 预算时，才允许第三 API Leader。
- **Worker 顺序**：订阅 Luna > API Luna（仅当 Leader 在 run 内显式选择并开启 paid 预算）> Hydrogen > DeepSeek；API 路线是同一最高优先级的替代，不是强制付费后备。paid 关闭时保持 Luna > Hydrogen > DeepSeek。
- **Paid 规则**：run-scoped 显式 `paidRun` + 有界 `paidCallAllowance`；无预算默认拒绝 paid 启动并显示待授权，不按 USD 计量、不宣称可计量真实费用。仪表默认 `serviceTier=default`，拒绝 `priority`/`ultrafast` 及其他 effort。API 存在不等同 available。
- **计费池隔离**：`codex` 订阅阻塞不得推断 `codex_2` 阻塞，反之亦然；每个 API 调用前需独立 evidence 与预算检查。
- **复核独立性**：按实际 model 判断，`solApiXhigh` 与 `solXhigh` 是同一 model，不能互为“独立复核”。

- **主 Leader** 默认 Neon High；需要替补时用 Sol xhigh。**Advisor** 为 Sol xhigh，仅提供建议，不派发、不写仓库；Leader 必须批判性评估并把有证据的争议派给 Worker。
- **Worker 严格优先级**：Luna Max > Hydrogen High > DeepSeek Flash High。Leader 决定实际并发；允许同家族并行，不得为“凑家族”降级。
- **复核模型必须不同于当前 Leader 模型**（不是仅 instance 不同）；优先独立于被审 Worker，但不额外增加刚性的全家族限制。复核者在独立线程只读，不改文件。
- 每次模型调用或续接前，必须用支持的 `t3_thread_configure` / `t3_thread_read` 核验实时目录与线程当前 model options；不匹配即失败关闭，不得静默使用默认值。仅凭目录存在不得宣称可用。
- 所有非推理任务用纯代码完成；不新增其他 LLM 代理。

## 2. 交接与闭环

- 每次移交使用七字段简报：① 角色 ② 目标 ③ 背景（含链接）④ 相关文件 ⑤ 约束（禁碰清单）⑥ 验收命令与标准 ⑦ 汇报格式。交接链 ≤3 跳。
- 同一任务仅有一个 **Active Leader**，独占任务定义、派发、集成和交付。Worker 只在独立 worktree 写自己的切片，同一检出同一时间只有一个写者。
- 闭环顺序：Leader 计划 → 派 Worker → Worker 回传证据（提交、实跑测试、工件、未完成项）→ 复核者按 pinned commit 只读复核 → Leader 与 Advisor 讨论 → Leader 派针对性后续任务。重复直到 **issue 实际关闭且当前轮验证完成、所有写入与复核已集成**。
- V2.4.1 修复审计门：worker recovery 必须不同合法 seat、seatId/线程/worktree/新鲜度一致；generic failure 需原始来源并实际重试；阻塞 preflight 以 park wait 等新回执；关闭在 repo 验证之后且只用 completed 状态。旧 V21 等待 run 已按控制器核验取消。
- V2.4 为通用引擎：按 seat 只认最新 `observedAt` 证据（同一实例的较新可用覆盖旧阻塞/旧未来重置，较新失败覆盖旧成功），不凭时间戳推断恢复；跨 `codex`/`codex_2` 池隔离。线程 snooze 仅在有 `t3_thread_organize` 的 authorized+verified readback 后解除，不擅动 #33 或其他线程。原生关闭使用 `issues.read` 返回的实际 closed state 名（如 `Done`），无明确名称则等授权外部回执。
- 原生 issue close 权限失败时，V2.3 允许 **#34 专用 finalizer** 继承已完成的 approve/close/authorization 与 repo proof，等待已授权 GitHub connector 的外部关闭回执，再用原生 `issues.read` 确认；无模型调用、无权限绕过、最终 push 仍须精确 SHA 与远端回执。
- V2.3 允许 **#34 有限 resume-at-review（实验性）**：必须从已知真实 V2.2 run/commit/worker 身份与完整 prior evidence 恢复，携带已消耗 paid 调用数，跳过已完成的 advisor-initial/leader-plan/worker，不得用于其他科学绕过；同一 checkpoint 只允许一个 resume 锁。时间新鲜度只在具名持久步骤内判定，重放不回退已完成门。V2.2 仍是通用多轮路径，V2.3 normal 模式不宣称已完成替代。
- 证据更新要及时回复到 issue，不能只留到最终汇报；完成、失败、阻塞和复核结论均按稳定 round/comment id 去重，恢复时不重复评论或推送。
- 科学结论由 Leader 决定，禁止由代码或工作流推断“通过”。不得关闭 #33，除非用户另行明确授权且验收标准满足。
- 最终推送是闭环后的一次显式非强制 `git push` 到授权任务分支；推送前核对提交祖先、工作树干净、无未提交/无关改动。禁止 force push、合并/release、推送未完成研究分支。

## 3. 决策与审查

- 复核只覆盖本轮改动和已确认验收条件；实质阻断项须给错误、位置、证据、影响和最小修复。P0/P1 修复或隔离；P2/P3 不阻断。
- 默认一轮复核；出现实质发现可再复核一次，由 Leader 决定局部交付或隔离，不把未解决缺陷标为通过。
- 复核线程与执行线程分开；复核者只读。审查期间主会话不编辑被审 checkout。
- 跨家族复核优先，但“复核模型不同于当前 Leader”是硬约束，独立于 Worker 是软偏好。
- 超出授权范围、科学/资源取舍、需签认的合并发布、关单，先交用户裁决；其余已授权工作继续。

## 4. 进度单一事实源

- `Workthrough.md` 保留一屏当前任务、Active Leader、已决定的下一步和真正阻塞，阶段或决定变化时覆盖旧状态。
- Worker 启动及关键步骤保存断点：稳定任务标识、T3 线程、模型、worktree/分支/提交、修改位置、实跑测试、工件、Slurm 作业号、下一条命令、阻塞。Leader 索引写 `Workthrough.md`，细节留在交接/结果。
- `Achieve.md` 只留已交付成果、验证范围和限制；详细数值用结果链接。
- 恢复时先读 `Workthrough.md`、`Achieve.md` 和任务断点，不重新探索空白上下文。

## 5. Worktree 规则

- 手工 worktree 放项目根 `worktrees/<任务名>/`（gitignored）；T3 委派用工具管理的隔离检出。每个检出同一时间只有一个写者。
- 并行写入切片各用一个 worktree，完成后合并清理。交接记录实际路径和基线提交。
- 科学输出统一写入主工作树 `results/`，运行时用项目路径参数或 `BETABATTERY_RESULTS_DIR` 指向。
- 本工作流实现使用独立 worktree 与 `feat/t3-team-workflow` 分支；不得改动 `feat/digital-twin` 科学检出。

## 6. 额度轮换与撞限后备

- 有额度读数时核对周额度和滚动窗口；读数不足时保守并发，优先保留 Leader 决策/接续/集成余量。
- **Worker 明确额度失败**：保留同一 T3 线程与同一 worktree，按 Worker 优先级顺序在同一对话内切换模型；不得新建线程替代，不得立即用受限模型重试。切换须经 `t3_thread_configure` 并读回核验线程身份与 model。所有 Worker 席均不可用则 park durable wait。
- **Leader/Advisor 额度**：已知重置 ≤5 小时（含 5）用 durable sleep 等待；>5 小时按用户周额度路由启发式（不宣称真实额度分类）切换允许的替补模型并保留线程。未知重置/时区不猜测，等待外部信号。订阅 Sol 长阻塞且 paid 已开启、API Sol 有真实 available 证据时才允许 API Sol；否则保留 Neon 后备。
- Advisor 的 Sol 周额度受限时，用 Neon High 作为显式后备并记录该操作选择；二者都不可用则等待。Leader 与 Advisor 同为 Sol 时使用不同线程，不宣称为跨模型独立；后备与 Leader 同模型时只标注“建议”不标注“独立”。
- Worker 迁移仅因实际额度失败触发；普通失败 HOLD 等证据，不迁移。重试有界；T3 引擎内建的一次重试无法关闭，须在交付中说明。

## 7. 等待与 Slurm 桥

- 不用主会话高频轮询。等待用 T3 完成通知、durable `wait`/`sleep`、Slurm 终态或受支持的完成等待；`/goal` 仅用于开放研究，不作为主主动轮询。
- HPC 与模型会话解耦；提交即记录作业号、脚本/配置、起点检查点、输出、依赖、评分命令和失败恢复位置。
- V2.5 由 `scripts/t3_team_coordinator.ts` 在本机按 `--poll-ms`（默认 1000）短周期读取 T3 run/store；这不是 webhook，也不承诺远程 callback。`<runId>.lease.json` 使用 heartbeat 与递增 fencing epoch，只在租约过期后接管；`<runId>.outbox.json` 先持久化原始 `signalId`/payload，再调用 `t3 workflow signal`，只有 `runShow` 确认 wait 完成才 ACK。事件追加到 `<runId>.events.ndjson`，不得覆写或清理未结操作。
- `schedule_task` 可作为租约 watchdog 的重启/续跑后备，但必须由任务配置方显式设置；实现不声称已创建计划，也不假设 T3 v0.1.15 提供 webhook。ACP-MCP 回执桥仅在真实 `T3_ACP_MCP_*` 环境可用时执行只读 `t3_thread_configure` + `t3_thread_read`；无桥接时失败关闭。
- V2.5 Slurm gate 先冻结合同与请求，再检查 `sinfo`、`sacctmgr`、`squeue`，持久化 `SlurmSubmissionRecord` intent 后才允许 `sbatch`。只接受 `CPUcompute`、单节点/单任务/单核、`--no-requeue`、单线程环境、合同内作业数/时长、唯一原子输出与非 sealed 数据/别名。`sbatch` 结果不确定时只按 job name/comment 精确 reconciliation，不重提；`sacct` 终态查询至少间隔 `--slurm-poll-seconds`（默认 600），还要核验顶层 job 行和原子完成工件。`slurm-terminal/<round>/<jobKey>` 期间释放所有 LLM turn。
- V2.4.2 仍只桥接已记录的现有 job id，不提交、不取消作业。`squeue --wait` 仅在本地帮助/手册确认支持且不违反全局配置时用于普通等待；本任务不执行真实 Slurm 作业。

## 8. 测试与仓库体积纪律

- 优先扩展既有测试；本次工作流策略测试放 `tests/test_t3_team_workflows.ts`，用 `node --test`，不依赖真实模型或集群。
- 一次性脚本放 `scratch/`（gitignored），用后删除；禁止时间戳/副本命名。
- 大数组/raw/日志/环境/scratch 不入 Git；部署生成物写入 `~/.t3/workflows`，不提交。
- 现行 deploy 入口为 `--variant=v242` 与 `--variant=v25`；V2.5 纯 TypeScript helper、模型/文件 API、迁移回滚与 capability 边界见 `workflows/README.md`。退役的 V2/V2.1/V2.2/V2.3/V2.4/V2.4.1/finalizer 入口不再添加回 deploy map。
- 验收前运行 `node --test tests/test_t3_team_workflows.ts`、`node workflows/deploy.mjs --variant=v25 --check`、`node workflows/deploy.mjs --variant=v242 --check` 和 `git diff --check`。mock Slurm/ACP/T3 测试不等于真实模型、GitHub 或 HPC 执行。
