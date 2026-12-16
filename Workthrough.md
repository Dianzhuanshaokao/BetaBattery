# 当前任务

## Issue #39 两项 P0（P0-A Cell55 101–458 续接评估与 P0-B Weibull 驱动修正/clean 初态建设已完成，本轮负结果收口）

- 分支/工作树：`feat/heterogeneous-model`，worktree `/home/zxsun/.t3/worktrees/BetaBattery/feat-issue-37-nonlinear-7503a4cc2ea1f5ca`；本地提交 `086ba2c`、`1ad18e1`（及前一阶段 `28cd197` 等）；未推送/合流/关单；未改 #38 规则、未读 test48/预注册六芯、未改正式 11D/7D/MSCC。
- P0-A Cell55 续接（历史机制层，DHMMM，非正式 clean）：预检 `62497` COMPLETED（从cycle200重载后5臂 RPT200+cycle201 与原始连续结果 state/metadata/容量/RPT账本 **diff=0.0**，RPT审计全过，T3加载入T1被拒）；5 臂独立续接 jobs `62517–62521` COMPLETED（cycles340–458 含 RPT400，38/38 batches，Li≤1.2e-13 mol/EC≤3.5e-18/pore0）。合并101–458：平均系数效应 +0.108223 mAh，空间增量 +3.017e-4 mAh（0.279%），T2−U0 +2.629e-4，T1−U0 max1.541e-5；RPT400 0.1C空间−1.94e-4/平均−0.0991 mAh；post-knee 428–458斜率−0.205 vs pre-knee−0.371 mAh/cyc（减速无膝点）；高LAM支路B相对单位活性负荷0.99677（弱负反馈/自限）。**条件P1：不扩展 λ=10/30/100，双支路负结果收口**；R1/析锂矩封闭暂缓。
- P0-B Weibull 驱动审查：旧 raw branch_lam 求和含实际 k_b 损伤尺度，非固定共同 k0 暴露；已改为按分支实际 k_b 逐段换算 `Delta_E=sum(Delta_lam_b/k_b)`（mol·s，固定参考尺度1.0，不重复面积/湿润权重，保留 raw 字段；PyBaMM stress-driven LAM 对 beta_LAM/k 线性依据已记录）。修正后三跑 T3/U3、T2/U0、T1/U0 固定 k 比值均近1（±7e-5内）；旧 raw JSON 归档 `failed_runs/superseded_raw_lam_driver/`。离线 φmax 0.05/0.10/0.20 × m 2/3/5 × 固定Dc 10^1–10^5 mol·s 敏感性完成（仅机制响应，无膝点拟合/每芯归一化）。
- P0-B clean Dev51 初态/驱动建设：核查 #38 Round1 仅 clean 11D theta（allowlist 55/71/54，test48/sac/cell8 false，无 clean manifest/holdout）；新增显式 tier `clean_dev51_cell_conditioned_11d_prior7d_mechanism`（formal_calibration_allowed=false），独立构建 3份 RPT100 检查点（jobs `62501–62503` COMPLETED，gate pass）；连续 U0 轨迹 `62504` Cell54 COMPLETED 101–500，`62505` Cell55 至 cycle420 后 CC2失败、`62506` Cell71 至 cycle242 后 CC2失败（失败/部分状态保留，不盲重试）。固定 k 驱动：Cell54/55/71 总暴露44977.27/34630.01(部分)/16369.46(部分) mol·s，非负无gap，cycles1–100条件化缺口；混合模型未复现实测膝点、2/3未完整到500圈，故仅作 clean初态/驱动建设与机制审计，**不做正式共享Dc拟合、整芯留出分类或DFN耦合**。
- 工件：`results/CCCV/issue39_heterogeneity/cell55_rpt100_101_458_merged_analysis/`（报告/图/诊断）、`cell55_rpt100_continuation_340_458/`、`cell55_rpt100_continuation_preflight_200_201/`、`cell55_62454_cycle339_state_audit.json`、`weibull_fixed_k_driver_audit.md`、`clean_cell_conditioned_input_audit.md`、`weibull_mechanism_fixed_k_*`、`clean11d_weibull_driver_screen.*`、`continuous_pairing_analysis_t3u3_101_339/weibull_offline_dc_sensitivity.*`；图待/已同步 GitHub #39 评论；无运行作业。
- 阻塞/限制：正式 Weibull 7D clean 标定/整芯留出需完整 clean 7D cell-conditioned 参数/检查点、经批准训练与留出轨迹、以及完整数值稳定轨迹；#38 当前不阻塞 #39，后续仅交叉复核；不启动 R1/8D/SBI/析锂矩封闭。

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
