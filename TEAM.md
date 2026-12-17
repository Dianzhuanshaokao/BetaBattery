# 协作约定（TEAM.md）

这是给学生本人和协助的 AI（Codex / Claude / Gemini 等）看的协作说明。技术约束见 [AGENTS.md](AGENTS.md)。

## 1. 只保留一个任务的最小循环

- 一个任务 = 一个 issue = 一个分支（`feat/issue-<N>`）= 一个工作树 = 一个会话。
- 开 issue 只写三件事：**目标、背景、怎样算完成**（200 字内）。
- 完成后合回 `feat/digital-twin`，删分支和工作树。除非用户要求，不建长期子分支、不开多级 Worker/Reviewer。
- 需要并行时最多 2–3 个代理；每个代理写自己的工作树，不共享检出写同一时间。

## 2. Issue 评论模板（必须用）

每条评论只写四行，正文 ≤500 字：

```
做了什么：
结果（关键数字）：
下一步：
关联提交 / 作业号：
```

长表格、诊断过程、失败记录放到仓库内 `reports/YYYY-MM-DD-issueN-<主题>.md` 或 `results/` 下对应目录，评论里给路径链接即可。

## 3. 用平实语言，不用工作流黑话

研究完整性要求本身保留（不动 test48、保留数据来源、记录提交号与作业号），但写成人话。禁用下列词及同类表达：

- 合同、冻结、账本、门控、放行、准入、口径、血缘/lineage、预登记、回执、席位、裁定、终态、分母、审计、复核、只读、预算、授权、sealed、contract、gate、provenance 等。

替换示例：

| 不写 | 写成 |
|---|---|
| 冻结物理证据 | 已确认不改的物理基线 |
| 门控通过 | 检查通过 |
| 未授权读取 test48 | 没有用 test48 |
| 账本停在 leader-slurm/2 | 记录停在第二轮 Slurm 作业 |
| 复核（只读） | 检查（只看不改） |
| 合同 | 约定 / 规则 |

调度类事件（订阅额度、路由、smoke 测试）不要写进研究 issue，写在自己的工作日志或会话里。

## 4. 代理分工（可选，不再强制）

- 用户可以直接把任务交给任意一个可用的 AI 订阅（Codex、Claude、Gemini 等），一句话说明任务、约束和完成标准即可。
- 不再强制模型席位表、计费池、配额路由、多轮 Advisor/Reviewer 流程，也不再使用已停用的 `workflows/` 和 T3 自动工作流（已移到 `~/.t3/workflows-disabled/`）。
- 如果确实需要别人帮看代码，用同一个对话里让另一个订阅只看不改，评论用上面四行模板。

## 5. 工作树与结果

- 手工工作树放项目根 `worktrees/<任务名>/`（已 gitignore）；T3 会话的工作树放 `~/.t3/worktrees/BetaBattery/`。
- 科学输出统一写主树的 `results/`（用 `BETABATTERY_RESULTS_DIR` 或项目路径参数指向）。
- 新结果目录按前缀命名：`results/issue-<N>-<用途>/`、`results/11d-*`、`results/7d-*`、`results/mscc-*`，不再新增 wave/stage/round 顶层目录。失败或中间产物放 `failed_runs/` 或 `scratch/`。

## 6. 11D 模型与 results 目录

- `model/11D/` 只放一个 11D 参数辨识模型（当前为 `joule_mj1_stage_a_m1_conditional_11d_r1r2`）。开发版本必须先过 M1 门槛（起点容量误差 <5 mAh），工作树合入 `feat/digital-twin` 时覆盖该模型并更新 SHA。
- `results/` 只放仿真信息、代表性图、REPORT.md 和 README.md，不放 `.py` 等代码文件；脚本放 `scratch/`（已纳入 Git 跟踪）或 `scripts/`。

## 7. 提交与合并

- 提交信息用英文或中文一句话说做了什么；不写合同式长文。
- 合并用普通 `git merge`（非强推）；推送前确认工作树干净、没有未提交改动。
- 禁止 force push；删分支（`-D`）或删远端分支前先确认分支已合并或用户同意。
- 在 `Workthrough.md` 记录当前任务、下一步和阻塞，阶段收尾时更新。