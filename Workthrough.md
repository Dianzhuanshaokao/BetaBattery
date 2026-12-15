# 当前任务

## Issue #39 两项 P0（连续 RPT 配对与 Weibull 机械驱动离线审计已完成；正式 clean 跨芯验证待合规输入）

- 分支/工作树：`feat/heterogeneous-model`，worktree `/home/zxsun/.t3/worktrees/BetaBattery/feat-issue-37-nonlinear-7503a4cc2ea1f5ca`；未推送、未合流、未关单；未改 #38 分组/阈值/封存规则或正式 11D/7D/MSCC 基线；未读 test48/预注册六芯。
- 已完成（2026-12-16）：
  - 独立构建 Cell54/81 协议匹配合成参考检查点（固定注册 11D box 中点 + 7D 三角中心；`synthetic_reference_mechanism`，非实芯标定；jobs 62426/62427）；Cell81 cycles101–103 含 rest600s 的一致性/重载/守恒全 gate 通过（job 62456，`branch_current_atol_a=1e-10 A` 修复零电流静置失败，物理静置电流仍 0 A）。
  - 三跑连续历史+RPT200/300 配对全完成（5 臂×239 圈，f=0.2，λ=3；U0/T1/T2(r=4)/T3(λ=3)/U3(1.4k0)）：job `62454` Cell55 历史 RPT100（DHMMM，00:02:07）COMPLETED；job `62452` Cell54 合成参考（DDHHH，03:05:26）COMPLETED；job `62453` Cell81 合成参考（DHHHH，03:04:31）COMPLETED。全部 RPT 38/38 batches 完成，branch audits 全通过，Li 残差 ≤1.60e-13 mol，EC ≤3.47e-18 mol，pore 0。
  - 结果：平均系数效应 L(U3)-L(U0) = +0.012924 / +0.012947 / +0.076181 mAh（C54/C81/C55）；空间增量 L(T3)-L(U3) = −2.55e-6 / +3.01e-6 / +1.445e-4 mAh（空间/平均 −2.0e-4 / +2.3e-4 / +1.9e-3）；T2−U0 = +4.03e-6 / −1.24e-6 / +1.20e-4 mAh；T1−U0 max abs ≤1.54e-5 mAh。全窗无容量膝点/加速；高 LAM 支路 B 份额略降（share dev 末值 3.35e-5/3.36e-5/5.49e-4），湿边界几乎随面积权重，析锂过电位始终正且上升；弱负反馈/自限，未触发 λ/f 扩展、U3_recal 或 R1。
  - Weibull：机械 LAM 驱动审计 3 跑全部臂非负、窗口内无 gap，pre-start cycles1–100 缺口单列条件化；T3/U3 总驱动比 = 1.0000080/1.0000102/1.0000658，T1/U0≈1；仅机制层筛选，不做正式共享 Dc/拐点预测，不耦合 DFN。工件 `results/CCCV/issue39_heterogeneity/weibull_mechanism_cell{54_reference,81_reference,55_rpt100}_101_339.json`。
- 工件/图：`/home/zxsun/BetaBattery/results/CCCV/issue39_heterogeneity/continuous_pairing_analysis_t3u3_101_339/`（`issue39_continuous_pairing_report.md`、`continuous_pairing_combined_summary.json`、`continuous_pairing_timeseries.csv`、9 PNG + Weibull 图）；图已传至 GitHub gist commit `3d9bcc73c4b4b64cc89b895c2a3b6e6f743455ee` 并内嵌 #39 评论。
- 待办/阻塞：正式 Weibull 共享 Dc 标定与整芯留出预测需等待合规 clean Dev51 机制轨迹与授权（当前无 clean 机制轨迹；#38 不是当前阻塞，后续仅按要求交叉复核）；不启动 P1 R1 或析锂矩封闭；无运行作业，未自动重投；旧失败部分归档 `results/CCCV/issue39_heterogeneity/failed_runs/`。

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
