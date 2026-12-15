# 当前任务

## Issue #39 两项 P0：首轮离线证据 + 第二轮可执行研究工具（待 clean 起点与 ≤8 核时审批）

- 当前分支/工作树：`feat/heterogeneous-model`（小写，从已合流大写 `feat/Heterogeneous-model@3ba82f8` 安全创建并切换；工作树 `/home/zxsun/.t3/worktrees/BetaBattery/feat-issue-37-nonlinear-7503a4cc2ea1f5ca`）；保留大写本地/远端分支，未改名/删除/强推；基线 `3ba82f8`，本轮无正式代码/模型改动、无 Slurm、无新仿真/独立评分；文档记录提交见 `git log`（仅 docs）。
- 已完成：读取 #39 完整正文与 #37/#38/#36 记录、AGENTS/TEAM/审批规则；T3 原生 `link_issue` 成功关联 #39（外部 MyT3 credential 无 issues 权限已记录）；#39 首轮评论已发布：https://github.com/Dianzhuanshaokao/BetaBattery/issues/39#issuecomment-7730064522 。
- 现有证据：Cell54/81/55 实测表型与检查点/历史/缺失；#37 双支路仅 Cell55 且无跳水复现；Cell54 无原生检查点，Cell81 仅 legacy trapping_pool 链，Cell55 Stage A 链旧血缘 contaminated（clean prior pools 0/12）且 RPT100 conditioned prefix、无401–500 Stage A archive；未发现 #37 之外双支路跳水算例，也无 H 双支路算例。
- 最小设计：U0/T1/T2(r=4)/T3(λ=3; λ=1 等价 T1)/U3(kbar=1.4k0)/U3_recal（同预算重标定均匀），f=0.2 先扫；`L(T3)-L(U3)` 为空间增量，`L(U3)-L(U0)` 为平均系数效应；先 H 段 Cell54/81（需 clean 起点），再 Cell55 M 201–458；因果时序/停止条件与核时估算（最小6臂≈1.0–1.25核时/100圈；三芯合计约6–8核时申请，待审批）已写入 #39 评论与工件报告。
- Weibull：离线已生成 Dev51 51芯筛选表与图、三芯实测筛选图/可用性矩阵、legacy 驱动非负性审计（Cell55/81 仅101–400圈，Cell54无；D 驱动缺 clean 轨迹）；未做 Weibull 拟合/耦合/DFN；仅提出 D 定义、φ_max{5,10,20%}×m{2,3,5}×共享D_c候选、按 #38 分组整芯留出、误报/漏报与基线方案；当前证据不足，不支持耦合 DFN 或启动 R1。
- 工件：`/home/zxsun/BetaBattery/results/CCCV/issue39_first_round/`（`issue39_first_round_report.md`、`issue39_checkpoint_inventory.json`、`issue39_weibull_driver_audit.json`、`issue39_dev51_measured_screening.csv`、`issue39_cell54_55_81_measured_screening.png`、`issue39_dev51_screening_and_availability.png`、`issue39_provenance.json`、`build_issue39_first_round.py`）；零新仿真、未读 test48/预登记六芯、未改 #38 阈值/分组/授权。

- 第二轮开发（2026-12-15，仅新增独立研究模块/脚本/合成单测，无正式模型改动、无新仿真/Slurm）：新增 `src/cccv_simulation/issue39_twin.py`（U0/T1/T2/T3/U3/U3_recal 配对配置、空间增量/平均系数效应、诊断/守恒/同参一致性）、`issue39_history.py`（连续历史状态保存/恢复与 arm/cycle/time/clean identity 校验）、`issue39_clean_gate.py`（clean Dev51 checkpoint fail-closed 路径/血缘/哈希门禁）、`issue39_weibull.py`（非负驱动审计、Weibull φ、q、存活乘积、禁双计数账本、共享 Dc 标定、整芯留出/误报漏报评估、无未来泄漏）、`issue39_runner.py`（clean-gated T3/U3 可执行 runner 与连续快照）、`scripts/joule_mj1_issue39_prepare.py`、`scripts/joule_mj1_issue39_twin.py` 及 3 个测试文件；`PYTHONPATH=src:. pp -m pytest` 覆盖 Issue #37/#39 共 **25 passed（#39 17）**；当前离线 CLI `check-clean-checkpoint` 拒绝 legacy Cell55（exit3）。已生成审批请求 `/home/zxsun/BetaBattery/results/CCCV/issue39_development/issue39_round2_status_and_approval_request.md`（代码范围、clean manifest 契约、输入检查点、作业合同、6–8 核时预算、停止条件）。clean 起点仍无（#38 最新 64 次仅诊断级、heldout=false），未执行真实配对/Weibull 标定，未追加 Slurm，未强推/合流/关单。第二轮评论：https://github.com/Dianzhuanshaokao/BetaBattery/issues/39#issuecomment-7730394209 。
- 第三轮（2026-12-15，用户取消 #39 人工预算上限并直接授权 Slurm 时间/提交，不自动启动 R1/析锂矩封闭）：新增 `slurm/joule_mj1_issue39_twin.sbatch`（CPUcompute 单核、`--no-requeue`、省略 `--mem`/`--time`，无人工总时长上限；调用 clean-gated `scripts/joule_mj1_issue39_twin.py`）。核查 clean 输入：Cell55 Stage A、Cell81 legacy m3 均被 clean gate 拒绝；Cell54 无 checkpoint；#38 round1 目录仅运行中 `local_evaluation_ledger.json`，无 endpoint_checkpoint/pkl/clean manifest；队列 `62410/62411/62412`（#38 i38r1_b11d_c55/c71/c54）RUNNING 33–34min（UNLIMITED，c8）。**本轮无符合条件的 #39 作业可提交，未提交任何 #39 Slurm（避免绕过 clean gate/旧血缘）**；readiness 与阻塞记录 `results/CCCV/issue39_development/clean_input_readiness.json`、`issue39_round3_submission_status.md`；待 #38 产出合规 clean checkpoint+manifest 后立即按既定六臂合同提交并记录 job IDs/队列/实际核时。Weibull 等待 clean 物理驱动，不启动耦合仿真。第三轮评论：https://github.com/Dianzhuanshaokao/BetaBattery/issues/39#issuecomment-7731715725 。

- 已纠偏并直接提交（2026-12-15，用户取消 #39 串行等待与人工时限上限）：停止本线程等待 #38 后台任务（#38 jobs 62410–62412 未受影响），新增历史机制层门禁（提交 `99217e5`）；**Job 62420 `issue39-c55-rpt400-consistency` COMPLETED 00:01:48 (UNLIMITED CPUcompute 1核)** 全 gate 通过；**Job 62421 `issue39-c55-t3u3-401-458` 完成全部5臂×58圈数据/诊断/连续快照后因 CLI 汇总打印 `a["name"]` bug 报 FAILED (Elapsed 00:29:18, UNLIMITED)**，已修复 `ee560d1` 且不自动重投；结果：U0/T1/T2/U3/T3 衰减 12.31256599/12.31256108/12.31257040/12.32948011/12.32949299 mAh；平均系数效应 L(U3)-L(U0)=+0.016914 mAh；空间增量 L(T3)-L(U3)=+1.288e-5 mAh（相对cycle401末值−1.288e-5，max|ΔQ|1.238e-5，无加速）；local LAM B/A≈3.000，share max dev 2.23e-6→1.31e-4（高LAM支路份额降，弱负反馈），wetting dev ≤4.32e-8，plating η min 0.31765→0.32254 V，守恒全通过；输入血缘 Cell55 RPT400 Stage-A历史checkpoint（`historical_mechanism_stage_a_cell55_lineage_limited`，formal_calibration_allowed=false）。工件：`results/CCCV/issue39_heterogeneity/cell55_rpt400_t3u3_401_458/`；Weibull 历史/合成筛查工件 `results/CCCV/issue39_development/weibull_*`；结果评论：https://github.com/Dianzhuanshaokao/BetaBattery/issues/39#issuecomment-7736725458 。
- 阻塞/待审批：① 干净 Dev51-only 11D+7D 起点（Cell54/81 缺，Cell55旧血缘；需 Track B/另行批准）；② 双支路最小6臂扫描新 Slurm 预算与合同；③ 若 Weibull 离线有信号后的最小 DFN 耦合预算；④ 正式代码改动/独立评分/正式模型改动。获批前不执行；不合流、不关单、不推送、不强推。

## Issue #37 非线性退化机理（阶段三已完成，科学收束并关闭 #37；待合流授权）

- Worktree：`/home/zxsun/.t3/worktrees/BetaBattery/feat-issue-37-nonlinear-degradation`（分支 `feat/issue-37-nonlinear-degradation`，基线 `c340829`）；结果统一写主树 `results/CCCV/issue37_nonlinear_degradation/`，各阶段新增独立子目录，未覆盖历史结果。
- 最终证据（阶段一 / 二 / 三）：
  - 阶段一 Dev51 实测诊断：15 clear sustained acceleration / 10 insufficient / 26 no clear；RPT 边界 204/204 正跳，中位 +27.60 mAh；最小双支路（固定 accessible fraction）P3 弱负反馈、无膝点。
  - 阶段二官方 CCCV wetting/dryout 边界恢复（Cell55 RPT200→M 201–300）：P0 100 圈衰减 29.956086 mAh（官方归档 29.96 mAh/100 圈），P1 一致性/守恒全通（max capacity diff 6.46e-6 mAh，Li 残差 5.16e-14 mol，EC 差 4.88e-13 mol）；P3−matched uniform final −2.03e-5 mAh；P2 固定接触电阻相对匹配均匀基线额外 +0.0316 mAh/100 圈且减速；均无正反馈/拐点。
  - 阶段三晚期配对（Cell55 RPT400→M 401–500，实测 knee≈427.5）：使用 Stage A 原生 RPT400 continuation_tail checkpoint（DHMMM，38/38 batches、144/144 steps，状态有效）；401–403 P0/P1 一致性/守恒/rest/reload 全通（容量差 2.415e-6 mAh、Li 残差 1.554e-14 mol、EC 差 6.757e-13 mol）。100 圈 U0/T1/P3/matched uniform 均衰减 20.578571 mAh；P3−U0 max |ΔQ| 2.18e-5 mAh、final −1.69e-5；P3−matched final −1.29e-5（relative-to-cycle401 final −1.50e-5，slope −2.05e-7 mAh/cycle）；初始 cycle401 效应 <2.2e-6 mAh；local LAM B/A=4.00049；share 偏差 2.09e-6→2.12e-4；wetting 份额偏差 ≤9.81e-8；plating overpotential 0.3177→0.3262 V（始终正；plating inventory 早期剥离下降，无新增析锂）。**晚期共同初态开始的局部 LAM 异质性仍仅 ~1e-5 mAh 极弱负反馈，无拐点；仅检验晚期敏感性，不代表全历史。**
  - 实测对照：Cell55 实测 1C 401–500 衰减 101.793 mAh（3028.760→2926.967 mAh；Stage 1 稳健 knee 427.5，早/晚斜率 −0.4568/−0.9375 mAh/cycle，extra 35.09 mAh，ΔBIC 628.6；RPT400 jump +25.617 mAh / excess 26.298 mAh / 半衰 12 圈）。模型 U0 起点 3028.085 mAh 接近实测（差 0.675），但 100 圈衰减仅 20.579 mAh、cycle500 比实测高 80.539 mAh；固定窗斜率 −0.2168→−0.2002 mAh/cycle（略减速、无加速膝点），RPT400 模型 jump −2.402 mAh、首圈 excess 0.334 mAh（数圈衰减完）。**当前等温 11D+7D+官方边界基线未能重现实测晚期 knee 与 RPT 瞬态；空间异质性（局部 LAM、固定接触）在已测试条件下不是主因。**
- 收束：本地提交 `062b136`（阶段三代码/测试/文档）；GitHub #37 最终评论已发布并关闭 #37（用户授权收束）；结论已补充至 GitHub #38（仅评论，不改 #38 阈值/封存规则、不启动 #38 实现或计算）；未合流、未推送主分支，留待合流授权。#37 最终评论: https://github.com/Dianzhuanshaokao/BetaBattery/issues/37#issuecomment-7725049021 ; #38 结论评论: https://github.com/Dianzhuanshaokao/BetaBattery/issues/38#issuecomment-7725057434
- 资源：全 Issue #37 20 个作业累计按申请 **430 min / 480 min（7.17 / 8 核时）**，实际 Slurm elapsed **193.78 min（3.23 核时）**；阶段三 62404/62405/62406 申请 65 min / elapsed 39.15 min，无失败、无运行作业。剩余 50 min 不再消耗。失败记录：62375/62376（阶段一早失败）、62393–62397（阶段二修复前失败），均计入申请且未自动重投。
- 边界：仅 Dev51（Cell55 为主）与选定窗口/参数；未读取 test48/预登记六芯；未改正式 11D/7D/MSCC；质量标志 `release_ready=false, parameter_truth_available=false, verdict_emitted=false, exact_waveform_match=false`。

## 当前主线（`feat/digital-twin`）

- 已完成并合入：Stage A CCCV 引擎（[Issue #31](https://github.com/Dianzhuanshaokao/BetaBattery/issues/31)，成果冻结保留）、数字孪生 Path 1 科学边界（Issue #33，保持 `release_ready=false`，并非全精度通过）与数值等价的单核优化及多进程吞吐基准（[Issue #36](https://github.com/Dianzhuanshaokao/BetaBattery/issues/36)，单核热态单圈 `5.304→1.977 s` / **2.68×**、完整 RPT400 `111.61→68.42 s` / **1.63×**、16 物理核 `1,541.6 轨/小时` / **26.3×** 相对未优化单核且位级一致；运行时缓存强制启用，旧速度基线回退已移除）。六芯 `9/13/69/80/77/21` 评分及未执行的配对 overhang smoke 已退役；本阶段没有再次使用 `test48`。科学证据与数据边界见 [CCCV 结果索引](results/CCCV/README.md#issue-33-第五轮实测精度) 与 [Issue #36 基准索引](results/CCCV/README.md#issue-36-单核优化与多进程吞吐基准)。
- 当前主线按 Issue #37（双支路局部损伤/非线性拐点机理）、#38（非等温/可逆容量机制与干净 Dev51 11D+7D 重建、条件六芯评估）推进；活动工作树、交接与阻塞见对应 Issue 与 T3 线程。

### 后续事项（新 Issue）

- 扩展冻结的 11D+7D 基线物理，覆盖非等温、未记录静置和可逆镀锂动力学。
- 可选执行干净 Dev51 `3×128` 11D 试点；任何未来六芯评分前先完成该 lineage 门控。

## V2.5 工作流架构升级（workflows）

V2.5 架构重构 Slice 3（单主对话原生 `subagent` 树 + 多 Issue 并行 Worktree 自治闭环）已完成审查指出的 P1 与 P2 修复并通过 62 项测试与 live T3 正反双向实跑，等待跨家族只读最终复核（`claudeAgent / deepseek-v4-flash`, `effort=high`）。

- **已核验**：`node --test tests/test_t3_team_workflows.ts`（62/62）、`deploy --variant=v25`（SHA-256 `99929c9d46b5c10cc3f8075b6fc60cc52ddd33d93a9a60bf035911a806d887e9`）、`deploy --variant=v242 --check`、`git diff --check`、live T3 跨轮省略 pending 阻断反例（`b46159a345879c34fe275307e1e8a2ea`）与 Reviewer 消解 + 合流后闭环正例（`9c7c3a41a9dcd8a86ebe468231e2dbab`）。
- **V2.4.2 保护**：活跃/历史 V2.4.2 归属、`2fa9a96e...`、主树、定时任务及 `~/.t3/workflows/betabattery-team-v242.ts`（`a89c5bb...`）均未改动。
- **待办**：完成最终只读复核并收尾汇报。

## 仓库维护（2026-12-14，已完成）

- Issue #33 遗留工作树（A 组 R5 子代理 20 个；B 组早期 R1–R4 20 个）已全部清理：移除 40 个工作树、删除 40 个本地分支（其中 B 组 18 个 patch 等价分支经授权后 `-D`，2 个脏工作树经授权丢弃草稿后强制移除）；清单见 `results/workflows_cleanup_v25/worktree_cleanup_issue33_postpush.json`。
- 后续分支、远端与旧工作树清理：删除 7 个冗余本地分支（`feat/cccv-engine`、`codex/7d-degradation-parameters`、`codex/mscc-core`、`codex/mscc-env`、`codex/sbi-0p1c-physical-prior`、`feat/t3-team-workflow-v25`、`feat/stage-a-11d-train`）与 7 个已合入/patch 等价 `origin` 远端分支；移除 8 个旧工作树（6 个干净旧树的对应分支保留，`feat/t3-team-workflow-v25` 与归档旧模型后的 `feat/stage-a-11d-train` 分支一并删除）。归档日志与旧模型分别在 `results/workflows_cleanup_v25/preserved_slurm_logs/` 与 `preserved_models/stage-a-11d-train/`（均被 `.gitignore` 忽略）。
- 当前状态：工作树 11（主树 + 7 个 Issue #36 相关 + 3 个保留旧树 `feat/mj1-p1-rpt100-anchor`、`mscc-n8-v5`、`stage-a-nonlinear-m3`），本地分支 23，远端分支 3；主工作树干净且 Issue #36 开发树未触碰。
