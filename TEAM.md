# 团队宪章（TEAM.md）

> 本文件是团队各席位的共享宪章，放在仓库根。各家全局指令文件（`~/.codex/AGENTS.md`、`~/.gemini/GEMINI.md`、`~/.claude/CLAUDE.md`）各自引用它。调整角色或额度策略时，只改这里。

## 1. 席位与角色

| 席位 | 档位 | 角色 | 额度策略 |
|---|---|---|---|
| Codex Plus | GPT-6.2 Sol Extra High（Lead A）· GPT-6-Luna-Max（日常执行）· Astra（跨家族挑刺，若可用） | **Lead A**：规格、拆分、委派、终审（Sol）；日常执行/跑量（Luna-Max） | 周额度耗尽 → 席位不可用（5h 以周额度未耗尽为前提）；Sol 只打硬仗；撞限 → DeepSeek 降级 |
| Gemini Pro（Antigravity） | Argon（周额度：issue 攻坚与关键决策）· Hydrogen High（日常执行）· Neon（文档/文案） | **Lead B**（与 Codex 分担 Lead）+ 日常执行 + Copywriter | 主周额度耗尽 → Hydrogen/Neon 不可用（5h 以主周额度未耗尽为前提）；Argon 有独立周窗口，只打硬仗 |
| Claude Code CLI → DeepSeek-V4 | deepseek-flash | **Builder**：并行切片、批量重复活、日常调试；Codex 撞限时降级 Lead | 按 token 计费、无窗口限制，放开用 |
| Grok Bot | 备用 | 不参与日常 | — |
| 用户本人 | — | **Dispatcher**：任务收集与分派；3 轮审查后的裁决者 | — |

## 2. 交接简报模板（七字段，每次移交必填）

① 角色 ② 目标 ③ 背景（含项目链接） ④ 相关文件 ⑤ 约束（禁碰清单） ⑥ 验收标准 ⑦ 汇报格式

> 子 agent 只看到简报、看不到你的会话历史——简报就是它的全部上下文。

- Worker 返回规则：子代理返回前必须自行摘要——只交决策、结果与验证证据，禁止过程流水账；摘要超限视为错误，不截断接受。
- 交接走文件：跨席位交接把结论写入 `Workthrough.md`/`Achieve.md` 或 PR 描述，不把对话历史贴给对方。
- 交接链 ≤3 跳：更深的任务拆分要么由 Lead 直接委派多个平级 worker，要么人类介入。
- 合规边界（方向性）：禁止把 Antigravity（agy）当作其他 agent 的程序化子代理——即其他 agent delegate 到 agy（Google 消费者订阅条款不支持把 agy 当工人）。反向允许：agy 线程由人类启动后，可作为主控用 delegate_task 向 Codex/DeepSeek 委派，也可拉自家子代理。
- 单主控会话模式：项目由一个 Lead 主控会话推进（Codex Sol / DeepSeek / 人类启动的 agy 均可）——Lead 用 delegate_task 委派切片（七字段简报），子代理返回摘要，Lead 汇总并维护 Workthrough/Achieve；人类只回答提问与做裁决（科学取舍、合并发布、撞限换路）。
- 委派成本意识：单上下文装得下的小任务不委派、自己做（社区实测委派小任务 ≈+40% 成本）；每轮委派用新 worker（跨轮次复用同一子会话 ≈3x 成本）；worker 交付摘要后即结束。
- 并行与消息批次：delegate_task 调用与原生子代理调用要分消息发送——同一消息内的调用不会并行（T3 实测 #34706）；并行切片必须各用独立 worktree（Fork/侧聊共享工作目录，不能并行写）。
- 权限继承：子线程权限不高于父线程——Lead 主控会话用 Full access，crew 才能继承执行权限。

## 3. 审查规则

- 跨家族互审：Codex ↔ Argon ↔ DeepSeek；同家族模型不互审（共享盲区）。
- 审查只读、不编辑；往返最多 3 轮，之后由人类裁决。
- 关键合并前，用 Argon（周额度内）或 GPT-6.2 Sol 做终审。
- 审查期间，主会话不编辑被审的 checkout（等审查返回再动）；审查者是盲审（无会话历史，只凭简报）。

## 4. 进度单一事实源

- `Workthrough.md`：当前目标、计划、决策、待办、阻塞。
- `Achieve.md`：交付物、验证结果、限制。
- 每个 agent 开工前必读这两份文件；每完成一个阶段或产生决策后必须更新。禁止"另开对话重新检查项目进度"式的从零同步——状态已经被写下来了。
- 每项任务固记三要素：任务输入、改动文件清单、本地验收命令——不要以"GUI 里看起来完成"当作代码完成。

## 5. Worktree 规则

- 主检出只有一个写者；真正独立的并行任务各自新建 worktree；完成后合并并清理。
- Worktree 放在项目根的 `worktrees/<任务名>/` 下——中立位置，不属于任何智能体；`.gitignore` 须含 `/worktrees/`；分支名不带工具前缀（如 `issue-30-mscc-capacity-drift`，不用 `codex/…`）。任何席位都能进入同一 worktree 接手。
- 科学输出仍统一写主工作树的 `results/`（BetaBattery 经 `BETABATTERY_RESULTS_DIR` 指向）。

## 6. 额度轮换与撞限后备

- **两级额度门**：每个席位有两个额度窗口——周额度（weekly）与 5 小时窗口（5h）。**5h 窗口只有在对应周额度未耗尽时才可用**；周额度耗尽时，5h 即使显示 0% 也不可用，该席位视为撞限。可用性判定顺序：先周额度、后 5h，两者都未耗尽才可用。
- 日常执行：GPT-6-Luna-Max ↔ Hydrogen High ↔ DeepSeek-V4 三方轮换（前两者任一周额度或 5h 耗尽就切下一个；DeepSeek 无窗口，作常开底座）。
- Codex 撞限：DeepSeek-V4 降级 Lead 顶上（只做维持推进的必要决策，不擅自做架构级变更）。
- Argon 周额度：只用于 issue 攻坚与关键决策；用完不再动用（Argon 周窗口独立于 Gemini 主周额度）。

## 7. 轮询与等待纪律

- 优先条件等待，不猜时间：等待集群作业用终态条件（sacct/squeue 显示 COMPLETED/FAILED），不用"X 分钟后唤醒"式时间猜测。
- 优先 Slurm 原生机制代替轮询：下游作业用 `--dependency=afterok:<jobid>` 自动衔接；关键作业加 `--mail-type=END,FAIL` 邮件通知；轮询只作最后手段。
- 轮询回合最小化上下文：每回合只做三件事——单条状态命令 → 一行结论写入 Workthrough/结果日志 → 结束回合等待下次唤醒；禁止重读大文件或重新探索。
- 频率上限：任何席位的轮询间隔 ≥10 分钟，每回合只查一次；中间状态写文件、不写聊天，只有状态变化（终结/失败）才汇报。
- 定时唤醒不可靠（Antigravity 实测）：agy 内部定时器/计划任务在重启或睡眠后会静默失效（社区证实转 CANCELED），headless 模式还会挂起等待计时器；禁止依赖 agy 内部定时唤醒——跨会话等待用 T3 调度/条件等待或人类 continue。
- 长任务隔离：长时间运行的命令放进独立 worktree/后台任务（用 `/fork` 须先获人类批准——它产生并行会话并消耗额外配额），不要用轮询污染主会话历史。
- /goal 用法：钉终点时写一条可打印的 done 命令，不设重复计时器——完成通知会自动唤醒编排者，这是 T3 原生的等待机制，优先于轮询。

## 8. 测试文件与仓库体积纪律

- 优先扩展既有测试文件：新增用例优先并入现有 tests/ 文件，不按 issue/任务新建平行测试文件。
- 一次性验证脚本放 scratch/（gitignored），验证后删除；不进入 Git。
- 禁止时间戳/副本命名（new/final/tmp/old）；正式测试只放 tests/ 的既有结构。
- 阶段收尾时清理过期/被替代的测试；删除前核对归属与依赖（遵循项目 AGENTS.md §6.4）。
