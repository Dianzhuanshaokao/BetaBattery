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
- 不再强制模型与订阅表、计费池、配额路由、多轮 Advisor/Reviewer 流程，也不再使用已停用的 `workflows/` 和 T3 自动工作流（已移到 `~/.t3/workflows-disabled/`）。
- 如果确实需要别人帮看代码，用同一个对话里让另一个订阅只看不改，评论用上面四行模板。

## 5. 工作树、分支与结果

### 5.1 位置与命名

- T3 Code 使用默认全局目录 `~/.t3/worktrees/BetaBattery/`。项目根下的 `worktrees` 是指向该目录的软链接（已 gitignore），方便从项目里直接访问；工作树实际位置在 `~/.t3/worktrees/BetaBattery/feat-issue-<N>-<hash>/`。
- 一个任务 = 一个 issue = 一个分支 = 一个工作树 = 一个会话；本地开发分支统一 `feat/issue-<N>`。T3 按首条消息自动起的分支名在会话第一步用 `git branch -m feat/issue-<N>` 改掉；上游协作分支名按上游约定保留（如 #39 的上游分支 `origin/feat/Heterogeneous-model`），推送合并时按上游分支名发布。
- 主检出（`/home/zxsun/BetaBattery`）保持开发分支 `feat/digital-twin`，只用于合并和主树文档/结果维护。Git 限制同一分支不能同时在两个检出里；因此 `feat/digital-twin` 只在主树检出，各 issue 分支在各自工作树里并行开发（如 `feat/issue-38` 与 `feat/issue-39`），开发完成后一次一个合入 `feat/digital-twin`，每合一个跑测试、更新主树结果，再合下一个。
- 新工作树里 `data/LG_MJ1/raw`、`data/LG_MJ1/cleaned`、`data/VITO_MJ1/raw`、`data/VITO_MJ1/cleaned`、`data/VITO_MJ1/inference_MJ1_new_200.pkl` 和 `model/11D/.../estimator.pt`、`train9_q25_local_phys_mmse_cell_equal.joblib` 默认不存在（被 ignore 的大文件不进工作树）；按需在工作树内建仅用于读取的软链接指向主树（见 5.3），不复制。

### 5.2 工作树本机记录（不提交）

每个工作树根目录放两个本机记录文件，已在 `.git/info/exclude` 中忽略（`/TASK.md`、`/开发分支.md`），不提交、不合入：

- `TASK.md`：Issue 号与链接、目标、当前阶段、完成标准、约束（封存数据/结果目录/边界）、当前阻塞。
- `开发分支.md`：分支名、基线、工作树路径、当前 HEAD、未提交改动、结果目录、脚本位置、下一步、提交记录、合并与清理清单。

合入前确认两文件已按需更新；它们只做本机会话记录，正式信息以 `Workthrough.md`、Issue 评论和 `results/` 为准。

### 5.3 新 issue 会话启动清单

1. 在 T3 里从 `feat/digital-twin` 新建 worktree 会话；确认工作树在 `~/.t3/worktrees/BetaBattery/` 下（`worktrees/` 软链接可直接看到）。
2. 分支改名：`git branch -m feat/issue-<N>`；把分支、基线 SHA、工作树路径写进 `开发分支.md`，按模板写 `TASK.md`。
3. 建仅用于读取的数据/模型软链接（按需；`$W` 用 `worktrees/feat-issue-<N>-<hash>`）：
   ```bash
   W=worktrees/feat-issue-<N>-<hash>
   ln -sfn /home/zxsun/BetaBattery/data/LG_MJ1/raw $W/data/LG_MJ1/raw
   ln -sfn /home/zxsun/BetaBattery/data/LG_MJ1/cleaned $W/data/LG_MJ1/cleaned
   ln -sfn /home/zxsun/BetaBattery/data/VITO_MJ1/raw $W/data/VITO_MJ1/raw
   ln -sfn /home/zxsun/BetaBattery/data/VITO_MJ1/cleaned $W/data/VITO_MJ1/cleaned
   ln -sfn /home/zxsun/BetaBattery/data/VITO_MJ1/inference_MJ1_new_200.pkl $W/data/VITO_MJ1/inference_MJ1_new_200.pkl
   ln -sfn /home/zxsun/BetaBattery/model/11D/joule_mj1_stage_a_m1_conditional_11d_r1r2/estimator.pt $W/model/11D/joule_mj1_stage_a_m1_conditional_11d_r1r2/estimator.pt
   ln -sfn /home/zxsun/BetaBattery/model/11D/joule_mj1_stage_a_m1_conditional_11d_r1r2/train9_q25_local_phys_mmse_cell_equal.joblib $W/model/11D/joule_mj1_stage_a_m1_conditional_11d_r1r2/train9_q25_local_phys_mmse_cell_equal.joblib
   ```
4. 开发阶段的科学输出写**本工作树自己的** `results/`（独立于主树 `results/`，该目录被 git 忽略，不提交）；新结果目录仍按前缀命名：`results/issue-<N>-<用途>/`、`results/11d-*`、`results/7d-*`、`results/mscc-*`，不再新增 wave/stage/round 顶层目录。不要把工作树 `results/` 整体软链接到主树，也不要在开发阶段直接写主树结果目录。如果某脚本需要主树已归档的大结果作为仅用于读取的输入（例如 `7d-interval-posterior`），只对那个子目录在工作树里建仅用于读取的软链接或用参数指向主树对应子目录，输出仍留在工作树自己的 `results/`。
5. 失败或中间产物放工作树 `results/` 内 `failed_runs/` 或 `scratch/`（工作树内 `scratch/` 可写本机脚本）。
6. 阶段收尾更新主树 `Workthrough.md` 与 `Achieve.md`，并按四行模板回贴 Issue。

### 5.4 合并、提前集成与结果复制

1. **默认规则**：对应 GitHub issue 彻底关闭前，只在各自工作树分支（`feat/issue-<N>`；#39 的上游协作分支 `origin/feat/Heterogeneous-model` 保留）上提交内容和保留结果，不合并到 `feat/digital-twin`，不把工作树结果复制到主树 `results/`。
2. **提前集成**：用户明确要求把某个 issue 的代码提前合入 `feat/digital-twin` 时，只合代码和文档；结果仍以开发分支工作树为准。若用户同时要求复制结果，主树结果索引必须标注“未验收快照”，GitHub issue 保持 OPEN；合入代码不等于关单。
3. 在 issue 关闭后，确认工作树代码干净（`git status`），结果在本工作树 `results/`；主树 `git merge feat/issue-<N>`（一次只合一个 issue；`TASK.md`/`开发分支.md` 不随合并进入主树）。
4. 把该工作树 `results/` 中与本 issue 相关的最终结果复制到主树 `results/issue-<N>-<用途>/`（更新主树结果索引、报告和图；不要整棵覆盖）；跑主树测试与 `git status` 检查。
5. 清理分支与工作树：
   - 先确认未提交改动和 ignored 结果已保存，并已做外部备份或哈希清单；
   - 确认分支已合并（`git merge-base --is-ancestor feat/issue-<N> feat/digital-twin` 或 `git cherry`）；
   - 主树 `git worktree remove <path>`、`git branch -d feat/issue-<N>`，并删除对应本地 `TASK.md`/`开发分支.md`；`--force`、`-D`、删远端分支前需用户同意。
6. 记入 `Workthrough.md`；不改写历史 Issue，结论以评论为准。

### 5.5 按 issue 验收条件推进开发（2026-12-18）

每个 issue 的开工、阶段推进和关闭都按下面顺序做；旧轮次只作参考，不机械延续轮次编号：

1. **先把 issue 原文拆成验收表**：目标问题、允许数据、固定对照、必须通过的检查、主要指标、停止条件、交付物。写入本工作树 `TASK.md`，并在 `Workthrough.md` 只保留当前阶段、状态、下一步和阻塞。
2. **先做零新计算的前置检查**：数据清单和来源、已有证据能否回答、读取与守恒检查、小规模单核预检。前置检查未过，不申请大算力；新物理模型改动和 Slurm 算力先取得用户明确同意。
3. **每个阶段写清退出条件**：失败只作诊断，不算阶段完成；修 bug 先补回归测试，并合回当前开发分支，不留悬空提交或只放在未跟踪 `scratch/` 的正式报告。
4. **脚本和结果留在当前检出**：默认路径从当前检出根推导或显式传参，不在 worktree 中默认写主树结果；开发结果写本工作树 `results/`，清理工作树前保留备份。
5. **运行记录先对齐**：每次 Slurm 提交记录目的、输入、作业号、结果目录和费用/确认依据；先核对已有作业和记录，再决定新提交，不覆盖失败结果。
6. **阶段收尾只写必要内容**：更新 `Workthrough.md`、`Achieve.md` 和 issue 四行评论；未达 issue 原文条件不写“完成/可关闭”。关闭前逐条核对原文；需要缩小范围时由用户明确确认并记录。

## 6. 11D 模型与 results 目录

- `model/11D/` 只放一个 11D 参数辨识模型（当前为 `joule_mj1_stage_a_m1_conditional_11d_r1r2`）。开发版本必须先过 M1 门槛（起点容量误差 <5 mAh），工作树合入 `feat/digital-twin` 时覆盖该模型并更新 SHA。
- `results/` 只放仿真信息、代表性图、REPORT.md 和 README.md，不放 `.py` 等代码文件；脚本放 `scratch/`（已纳入 Git 跟踪）或 `scripts/`。

## 7. 提交与合并

- 提交信息用英文或中文一句话说做了什么；不写长篇套话。
- 合并用普通 `git merge`（非强推）；推送前确认工作树干净、没有未提交改动。
- 禁止 force push；删分支（`-D`）或删远端分支前先确认分支已合并或用户同意。
- 在 `Workthrough.md` 记录当前任务、下一步和阻塞，阶段收尾时更新。