# 当前进展（Workthrough.md）

## 主线

- 分支 `feat/digital-twin`（主树 `/home/zxsun/BetaBattery`）。
- 已收尾并合入：Stage A CCCV 引擎（Issue #31）、数字孪生 Path 1 边界（Issue #33）、单核优化与多进程基准（Issue #36，单核单圈 5.304→1.977 s，16 核 1541.6 轨/小时）。test48 已用完且不再使用。
- 活跃工作树（2 个）：
  - Issue #38：分支 `feat/issue-38`，工作树 `/home/zxsun/.t3/worktrees/BetaBattery/feat-issue-38-1cd9999ff4dbca83`
  - Issue #39：分支 `feat/issue-39`（本地对应分支 `feat/Heterogeneous-model` 跟踪 `origin/feat/Heterogeneous-model`），工作树 `/home/zxsun/.t3/worktrees/BetaBattery/feat-issue-37-nonlinear-7503a4cc2ea1f5ca`

## Issue #38（非等温 / 可逆容量机制）

当前进度见该工作树的 `Workthrough.md`：Wave 1B v7 四个作业 62545–62548 均失败（FAILED 1:0），部分诊断图和阶段报告草稿已保存；等待路由核对后重跑或调整。

## Issue #39（非均质老化机制）

当前进度见该工作树的 `Workthrough.md`：

- 分支/工作树：`feat/issue-39`（对应上游 `feat/Heterogeneous-model`；本地 `feat/Heterogeneous-model` 跟踪 `origin/feat/Heterogeneous-model`），worktree `/home/zxsun/.t3/worktrees/BetaBattery/feat-issue-37-nonlinear-7503a4cc2ea1f5ca`；已完成三芯（54/55/71）clean 11D + prior 7D 连续轨迹（cycles 101–500），固定 k 驱动与共享阈值离线筛查；三芯均未复现实测 late knee。
- P0-A 固定：`62505` Cell55 cycle421 CC2 flag=-4 与 `62506` Cell71 cycle243 CC2 flag=-3 经同状态诊断 `62538`/`62539` 确认为长区间 IDA 数值刚度而非物理不可行/截止/重载错误；最小 event-phase chunk600 预检 `62542` 通过（capacity差1.29e-5/5.14e-6 mAh、X相对差~3e-10）。保存原失败/部分工件，不盲重投、不重跑62504。`62543` Cell55 chunk600续接421–500 COMPLETED；`62544` Cell71 chunk600续接243–500 至cycle406（含RPT300/400后）在cycle407 CC2 chunk1 flag=-4 失败，诊断 `62549`/`62550` 后实现仅失败chunk自适应减半 fallback（下限10s，同一状态，物理/参数/网格/事件不变），预检 `62551` 通过（capacity2935.563717 mAh），`62552` adaptive续接407–500 COMPLETED。三芯最终完整连续101–500（各400行无重复/缺失、分支检查全过、末态Li残差 -6.6e-14/-1.39e-13/-1.09e-13 mol；Q500 2899.722497/2932.098152/2909.748326 mAh）。
- 固定k驱动与共享阈值：逐cycle/RPT机械LAM分解/阶段积分残差≤1.3e-20/8.2e-20 mol；全k_b正、权重和1；面积/湿润计权一次；D=0 at RPT100、cycles1–100缺口。完整101–500总暴露 C54/C55/C71 = 44977.266/43184.255/46345.551 mol·s；共同窗口101–242速率 111.359/109.490/115.278 mol·s/cycle；共享阈值假设需C54/C55早期速率比≈1.386（实测knee比1.3857），实际仅1.00–1.05且无膝点C71最高→不兼容，不能早期辨识阈值或早晚/无跳水分类。离线共享Dc/m/phi_max网格与三芯完整容量/阶段斜率输出，实测膝点未复现；不宣称预测/正式标定。
- Clean 7D早期条件化：交付已确认不变的规则与批准检查、`validate_early_observations` fail-closed批准检查、bounded prior多起点拟合+运行额度+Jacobian SVD/rank/多解/独立回放工具、纯合成参数回收与秩亏/泄漏/禁用数据测试（26 Issue #39 tests passed）；明确列出缺失审批与输入（RPT200/early cycles训练观测、物理自由轴与定义确认、整芯留出评分批准、clean manifest绑定、真实DFN运行额度），`formal_7d_calibration_allowed=false`、`formal_holdout_scoring_allowed=false`，不启动DFN耦合。
- 工件：`results/issue-39-heterogeneity/clean7d_early_conditioning_report.md`、`clean7d_early_approval_request.md`、`clean7d_early_conditioning_contract.json`、`clean7d_early_synthetic_recovery.json`、`clean_cell_conditioned_input_audit.md`、`weibull_fixed_k_driver_audit.md`、`clean11d_weibull_driver_screen.{json,csv,png}`、`clean11d_weibull_dc_sensitivity.{json,csv,png}`、`weibull_fixed_k_linearity_validation.json`、`weibull_shared_threshold_identifiability.json`、诊断/预检 JSON 与各轨迹目录；图待同步 GitHub #39；无运行作业。
- 阻塞/限制：正式 Weibull-DFN 耦合需先取得批准的 clean 7D cell-conditioned 训练与整芯留出早期/晚期/无跳水证据；当前机制驱动不兼容共享阈值且无实测膝点复现，不启动耦合；不启动 R1/8D/SBI/析锂矩封闭。下一动作需用户审阅 `clean7d_early_approval_request.md` 或指定新方向。
- 合并同步：2026-12-18 已将 `feat/digital-twin` 治理改动合入 `feat/issue-39`；结果目录按主分支命名改为 `results/issue-31-stage-a/`、`results/issue-37-nonlinear-degradation/`、`results/issue-39-heterogeneity/`、`results/issue-39-first-round/`、`results/issue-39-development/`；旧 `results/CCCV/README.md` 已删除并并入 `results/issue-index.md`。随后更新 Issue #37/#39 代码中的旧路径/模块引用、将待登记 manifest 改为显式参数，并统一清理全部受跟踪 Markdown 的旧工作流用语；相关测试 37 passed。本工作树 `results/` 已保留 issue-37/39 结果（未跟踪），合并后归档到主树 `results/issue-39-*`；`scratch/` 保留原样。

## Issue #37 非线性退化机理（阶段三已完成，科学收束并关闭 #37）

- Worktree：历史分支 `feat/issue-37-nonlinear-degradation` 已合入 `feat/issue-39`（基线 `c340829`；上游协作分支 `origin/feat/Heterogeneous-model`）；结果统一写主树 `results/issue-37-nonlinear-degradation/`，各阶段新增独立子目录，未覆盖历史结果。
- 最终证据（阶段一 / 二 / 三）：
  - 阶段一 Dev51 实测诊断：15 clear sustained acceleration / 10 insufficient / 26 no clear；RPT 边界 204/204 正跳，中位 +27.60 mAh；最小双支路（固定 accessible fraction）P3 弱负反馈、无膝点。
  - 阶段二官方 CCCV wetting/dryout 边界恢复（Cell55 RPT200→M 201–300）：P0 100 圈衰减 29.956086 mAh（官方归档 29.96 mAh/100 圈），P1 一致性/守恒全通（max capacity diff 6.46e-6 mAh，Li 残差 5.16e-14 mol，EC 差 4.88e-13 mol）；P3−matched uniform final −2.03e-5 mAh；P2 固定接触电阻相对匹配均匀基线额外 +0.0316 mAh/100 圈且减速；均无正反馈/拐点。
  - 阶段三晚期配对（Cell55 RPT400→M 401–500，实测 knee≈427.5）：使用 Stage A 原生 RPT400 continuation_tail checkpoint（DHMMM，38/38 batches、144/144 steps，状态有效）；401–403 P0/P1 一致性/守恒/rest/reload 全通（容量差 2.415e-6 mAh、Li 残差 1.554e-14 mol、EC 差 6.757e-13 mol）。100 圈 U0/T1/P3/matched uniform 均衰减 20.578571 mAh；P3−U0 max |ΔQ| 2.18e-5 mAh、final −1.69e-5；P3−matched final −1.29e-5（relative-to-cycle401 final −1.50e-5，slope −2.05e-7 mAh/cycle）；初始 cycle401 效应 <2.2e-6 mAh；local LAM B/A=4.00049；share 偏差 2.09e-6→2.12e-4；wetting 份额偏差 ≤9.81e-8；plating overpotential 0.3177→0.3262 V（始终正；plating inventory 早期剥离下降，无新增析锂）。**晚期共同初态开始的局部 LAM 异质性仍仅 ~1e-5 mAh 极弱负反馈，无拐点；仅检验晚期敏感性，不代表全历史。**
  - 实测对照：Cell55 实测 1C 401–500 衰减 101.793 mAh（3028.760→2926.967 mAh；Stage 1 稳健 knee 427.5，早/晚斜率 −0.4568/−0.9375 mAh/cycle，extra 35.09 mAh，ΔBIC 628.6；RPT400 jump +25.617 mAh / excess 26.298 mAh / 半衰 12 圈）。模型 U0 起点 3028.085 mAh 接近实测（差 0.675），但 100 圈衰减仅 20.579 mAh、cycle500 比实测高 80.539 mAh；固定窗斜率 −0.2168→−0.2002 mAh/cycle（略减速、无加速膝点），RPT400 模型 jump −2.402 mAh、首圈 excess 0.334 mAh（数圈衰减完）。**当前等温 11D+7D+官方边界基线未能重现实测晚期 knee 与 RPT 瞬态；空间异质性（局部 LAM、固定接触）在已测试条件下不是主因。**
- 收束：本地提交 `062b136`（阶段三代码/测试/文档）；GitHub #37 最终评论已发布并关闭 #37（用户批准收束）；结论已补充至 GitHub #38（仅评论，不改 #38 阈值/禁用规则、不启动 #38 实现或计算）；未合流、未推送主分支，留待合流。#37 最终评论: https://github.com/Dianzhuanshaokao/BetaBattery/issues/37#issuecomment-7725049021 ; #38 结论评论: https://github.com/Dianzhuanshaokao/BetaBattery/issues/38#issuecomment-7725057434
- 资源：全 Issue #37 20 个作业累计按申请 **430 min / 480 min（7.17 / 8 核时）**，实际 Slurm elapsed **193.78 min（3.23 核时）**；阶段三 62404/62405/62406 申请 65 min / elapsed 39.15 min，无失败、无运行作业。剩余 50 min 不再消耗。失败记录：62375/62376（阶段一早失败）、62393–62397（阶段二修复前失败），均计入申请且未自动重投。
- 边界：仅 Dev51（Cell55 为主）与选定窗口/参数；未读取 test48/事先登记六芯；未改正式 11D/7D/MSCC；质量标志 `release_ready=false, parameter_truth_available=false, verdict_emitted=false, exact_waveform_match=false`。

## 已完成的仓库治理（2026-12-16）

- 分支从 35 个清理到 5 个（`feat/digital-twin`、`feat/issue-38`、`feat/issue-39`、`feat/Heterogeneous-model`、`master`），工作树从 21 个清理到 3 个检出（主树 + #38 + #39）。
- 已停用 V2.5/V2.4.2 工作流：`workflows/` 代码从仓库移除，`~/.t3/workflows/` 下已部署文件移到 `~/.t3/workflows-disabled/`。
- 旧 results 目录与旧 slurm 日志已清理（归档目录已按用户要求删除）。
- 备份：GitHub tag `pre-governance-20261216`；git bundle `/home/zxsun/backups/pre-gov-20261216/BetaBattery-allrefs-20261216.bundle`。