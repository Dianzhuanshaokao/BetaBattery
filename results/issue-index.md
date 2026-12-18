# Issue 专题结果索引（前缀 `issue-`）

按 GitHub issue 归档的专题结果；目录名 = `issue-<N>-<用途>`。2026-12-17 清理：阶段 A 的旧 wave 和更早的 wave 已删除（可用 `git show pre-governance-20261216:<路径>` 恢复）；当前默认模型为 `model/7D/joule_mj1_cccv_interval_model.json`（7D-C）与 `model/11D/joule_mj1_stage_a_m1_conditional_11d_r1r2/`（条件 11D）。CCCV 引擎与 M1/M2/M3 检查定义见 [AGENTS.md Stage A 一节](../AGENTS.md#stage-a-cccv-闭环)。

## 目录

| 目录 | 作用 | Issue | 入口 |
| --- | --- | --- | --- |
| `issue-31-stage-a/` | Stage A 共用 11D/7D 组合运行：`p1_02/`、`p1_02_stage2/`（P1 六芯 M1/M2/M3 汇总）、`stage_a_m1/conditional_11d_r1r2/`（现行 11D 的 M1 证据）、`stage_a_cccv_18cells/`（18 芯 100 圈运行，供 #37/#39 与端点 SBI 使用） | #31 | [P1 汇总](issue-31-stage-a/p1_02/summary/m1_summary.json) |
| `issue-33-digital-twin/` | 数字孪生：反事实分叉、动作条件化退化预测、早期寿命、第 2–5 轮实测精度 | #33 | [第二轮](issue-33-digital-twin/round2/summary.md)、[第三轮](issue-33-digital-twin/round3/summary.md)、[第四轮](issue-33-digital-twin/round4/summary.md)、[第五轮](issue-33-digital-twin/round5/round5_round2_controls_report.md)、[Track B](issue-33-digital-twin/track_b_full_rollout/summary.md)、[Track C](issue-33-digital-twin/track_c_degradation/summary.md)、[Track D](issue-33-digital-twin/track_d_early_rul/summary.md)、[离线检查](issue-33-digital-twin/offline_audit/summary.md) |
| `issue-36-perf/` | 加速仿真基准：单核 2.68×、完整 RPT400 1.63×、16 核 26.3×，结果位级一致 | #36 | [基线](issue-36-perf/round1_baseline/baseline_report.md)、[消融](issue-36-perf/round2_ablation/ablation_report.md)、[扩展](issue-36-perf/round3_scaling/scaling_report.md) |
| `issue-37-nonlinear-degradation/` | 非线性衰减双支路小试（已关闭，作为 #39 历史证据） | #37 | [README](issue-37-nonlinear-degradation/README.md) |
| `issue-39-heterogeneity/`、`issue-39-first-round/`、`issue-39-development/` | 非均质老化机制的机制轨迹、配对分析、首轮筛查与开发记录 | #39 | [机制报告](issue-39-heterogeneity/clean7d_early_conditioning_report.md)、[首轮报告](issue-39-first-round/issue39_first_round_report.md) |

## 结论摘要

- **#31 Stage A（已收尾）**：一次性用 test48 做终验，44/44 可运行完成，M3 `<5 mAh` 固定总数 34/48、`<10 mAh` 41/48，可运行 MAE 2.9898 mAh；test48 已消耗，不再用于选模。
- **#33 数字孪生（Path 1 边界）**：现有 25°C 等温 11D+7D 基线没有复现 H/D 差异；`test48` 与事先登记的六芯本阶段零新增读取。
- **#36 加速仿真**：运行时缓存 `StepRuntimeCache` 已强制启用，单核与多核基准见上表。
- **#37 / #39**：#37 双支路小试未复现膝点；#39 三芯 clean 11D + prior 7D 轨迹未复现 late knee，正式 clean 7D 标定尚未执行（进行中）。
- **#38**：非等温/可逆容量机制，本机结果未合入主树（见 issue 与独立工作树）。

## Issue #37 详细摘要

Dev51 实测诊断为 15 芯 clear sustained acceleration / 10 芯证据不足 / 26 芯未见明显加速（RPT 边界首圈回容 204/204 为正，中位 +27.60 mAh）。阶段二将现有 CCCV 逐圈 wetting/dryout 边界迁移与 EC 外账接入同参双支路：Cell55 RPT200→M cycles 201–300 的 P0 原生单支路衰减 **29.956086 mAh/100 圈**（官方归档 29.96 mAh/100 圈），P1 一致性/守恒全通（最大容量差 6.46e-6 mAh、整芯 Li 残差 5.16e-14 mol、EC 差 4.88e-13 mol）；官方尺度下 P3 局部 LAM r=4 相对匹配均匀基线末值 −2.03e-5 mAh、P2 固定接触电阻相对初始压降匹配均匀基线额外衰减 +0.0316 mAh/100 圈且减速，两者均无正反馈/膝点。阶段三使用 Stage A 原生 RPT400 checkpoint（DHMMM，401–500 M）做最后晚期配对：401–403 P0/P1 一致性/守恒/rest/reload 全通（容量差 2.415e-6 mAh、Li 残差 1.554e-14 mol、EC 差 6.757e-13 mol）；100 圈 U0/T1/P3/matched uniform 均衰减 20.578571 mAh，P3−matched final −1.288e-5 mAh（relative cycle401 −1.505e-5），局部 LAM B/A=4.000494、share 偏差 2.09e-6→2.12e-4、wetting 偏差 ≤9.81e-8、析锂过电位 0.3177→0.3262 V（无新增析锂），仍为极弱负反馈/无拐点（仅晚期敏感性）。但 Cell55 实测 1C 401–500 衰减 101.793 mAh、稳健 knee 427.5（early/late −0.4568/−0.9375 mAh/cycle，extra 35.09 mAh，ΔBIC 628.6）、RPT400 jump +25.617 mAh/half-life12 圈；模型基线仅衰减 20.579 mAh、略减速无膝点、RPT jump −2.402 mAh，未能重现实测晚期膝点/RPT 瞬态。结论：已测试条件下局部 LAM/固定接触空间异质性不是 MJ1 knee 主因；当前等温 11D+7D+官方边界基线仍不能解释实测晚期衰减，需按 #38 优先 Track A（非等温/可逆析锂）与 Track B（干净 Dev51 11D+7D 辨识）。结果与图索引见 [Issue #37 结果索引](issue-37-nonlinear-degradation/README.md)；GitHub #37 已关闭（阶段三图嵌入评论，既有 gist commit `26e05d8cf288d30f0a8675c43dbe96ff0aebf80b`），#38 已补充结论评论。质量标志 `release_ready=false, parameter_truth_available=false, verdict_emitted=false, exact_waveform_match=false`。

## Issue #39 详细摘要

### 首轮离线证据与最小设计（2026-12-15，零新计算）

- 仅既有 Dev51 数据离线核对：Cell54/55/81 表型（Cell54 knee308.5 clear；Cell55 knee427.5 clear；Cell81 no clear）与原生检查点清单：Cell54 无原生 checkpoint；Cell81 仅 legacy trapping_pool chain（protocol DHHHH 101–400）；Cell55 Stage A chain RPT100 conditioned prefix + RPT200/300/400 qualified（DHMMM，101–200 H、201–400 M），旧 model/11D/7D 来源检查发现含已保留不用的电芯数据（clean prior pools 0/12）；#37 仅 Cell55 双支路算例且无跳水复现，无其他双支路跳水或 H 双支路算例。
- Weibull 驱动检查：现有 legacy Cell55/81 mechanical LAM 增量 cycles101–400 全非负（sum 1.861e-3/1.793e-3 mol）但历史 cycles1–100 缺口、401–500 缺失且来源不干净；Cell54 无轨迹；当前无 clean Dev51-only 驱动，未做 Weibull 拟合、未耦合 DFN、未启动 R1。已给出 D 定义/归一化约束、φ_max{5,10,20%}×m{2,3,5}×共享 D_c 候选、#38 兼容整芯留出与误报/漏报/基线方案。
- 双支路最小设计：U0/T1/T2(r=4)/T3(λ=3)/U3(kbar=1.4k0)/U3_recal，f=0.2；空间增量 `L(T3)-L(U3)`，平均系数效应 `L(U3)-L(U0)`；核时估算最小6臂约1.0–1.25核时/100圈，三芯约6–8核时申请（未提交/待确认）；停止条件与因果时序判据见 #39 评论与工件。
- 工件：`/home/zxsun/BetaBattery/results/issue-39-first-round/`（报告/CSV/JSON/2 PNG/来源哈希/离线脚本）；#39 首轮评论 https://github.com/Dianzhuanshaokao/BetaBattery/issues/39#issuecomment-7730064522 ；实际开发分支 `feat/issue-39`（对应上游分支 `feat/Heterogeneous-model`，基线 `3ba82f8`），已合入 `feat/digital-twin`，GitHub #39 仍开放；正式 Weibull 标定和整芯留出预测尚未完成。

### 第二轮可执行研究工具与合成验证（2026-12-15，无新计算）

- 新增独立研究模块（不改正式引擎/模型/configs）：`src/cccv_simulation/issue39_twin.py`、`issue39_history.py`、`issue39_clean_gate.py`、`issue39_weibull.py`、`issue39_runner.py`；CLI `scripts/joule_mj1_issue39_prepare.py`、`scripts/joule_mj1_issue39_twin.py`；测试 `tests/test_joule_mj1_issue39_{twin,clean_gate,weibull}.py`。
- 验证：Issue #37 + #39 测试 **25 passed**（#39 新测试 17）；合成覆盖 q 条件失联/存活乘积/零损伤/禁双计数/无未来泄漏、共享 Dc 合成回收与整芯留出误报/漏报、T3/U3 配置 area-weight 一次计权、空间增量 vs 平均系数效应分离、连续历史状态往返/arm-cycle-time 错误拒绝、clean 检查拒绝 legacy/禁用数据/trapping/hash/protocol。离线 CLI `twin-plan`/`check-clean-checkpoint`/Weibull 工具烟雾通过；现有 legacy Cell55 checkpoint 被 clean 检查拒绝（exit3）。无 Slurm/新仿真；审批请求与代码范围/运行额度/检查点约定/作业规则/停止条件记录于 `results/issue-39-development/issue39_round2_status_and_approval_request.md`；第二轮评论：https://github.com/Dianzhuanshaokao/BetaBattery/issues/39#issuecomment-7730394209 。

### 第三轮：仿真直接批准与 clean 输入阻塞（2026-12-15）

- 新增 `slurm/joule_mj1_issue39_twin.sbatch`（CPUcompute 单核、`--no-requeue`、省略 `--mem`/`--time`，按集群默认/UNLIMITED 时限，不设人工运行额度上限）；调用带 clean 检查的 runner。当前合格 clean Dev51 checkpoint/manifest 数为 0：现有 Cell55/81 legacy 路径被 clean 检查拒绝、Cell54 无 checkpoint、#38 round1 仅运行中记录（无 endpoint_checkpoint/pkl/manifest）。队列仅 #38 jobs `62410/62411/62412` RUNNING (33–34min, UNLIMITED, c8)；**#39 未提交任何作业/仿真**，未绕过检查、未读保留不用/test48、未改 #38 分组/阈值。状态工件：`results/issue-39-development/clean_input_readiness.json`、`issue39_round3_submission_status.md`。待 #38 合规 clean input 产出后立即提交 U0/T1 一致性及 T3/U3 配对。第三轮评论：https://github.com/Dianzhuanshaokao/BetaBattery/issues/39#issuecomment-7731715725 。

### 第四轮：历史机制层双支路实跑（2026-12-15）

- 检查分层（`clean_dev51` vs `historical_mechanism`，历史层仅限批准的 #37 Cell55 Stage-A/RPT checkpoint并标来源受限）；提交 Slurm `62420`（U0/T1一致性+rest/reload，COMPLETED 00:01:48，UNLIMITED，1核；全检查通过）与 `62421`（Cell55 RPT400→M 401–458，f=.2 λ=1,3，5臂×58圈，UNLIMITED 1核，Elapsed 00:29:18；科学数据/诊断/连续快照完整，仅完成后 CLI print `a["name"]` KeyError 致 FAILED，修复 `ee560d1`，不自动重投）。结果：U0/T1/T2/U3/T3 衰减 12.31256599/12.31256108/12.31257040/12.32948011/12.32949299 mAh；L(U3)-L(U0)=+0.016914 mAh，空间增量 L(T3)-L(U3)=+1.288e-5 mAh（无加速）；local LAM B/A≈3.000，高LAM支路电流份额降（2.23e-6→1.31e-4 share dev，弱负反馈），wetting dev≤4.32e-8，析锂过电位0.31765→0.32254 V，Li/EC/pore守恒全过。工件 `results/issue-39-heterogeneity/cell55_rpt400_t3u3_401_458/`；评论 https://github.com/Dianzhuanshaokao/BetaBattery/issues/39#issuecomment-7736725458 ；分支 feat/issue-39（上游分支 feat/Heterogeneous-model），当时未合流/关单；后续代码已合入 feat/digital-twin，issue 仍开放。

### 第五轮：连续 RPT 历史配对、静置容差修复与 Weibull 机械驱动离线检查（2026-12-16）

- 修复：双支路耦合系统零电流 RPT 静置因分支电流接近 0 与名义 `atol=1e-12 A` 失配而失败；新增可选 `branch_current_atol_a`（仅 #39 连续 twin RPT 入口设 `1e-10 A`，物理静置电流严格 0 A；`0ceb4e4`）。Cell81 合成参考 cycles101–103 含 rest600s 全检查通过（job 62456，00:01:39；rest 电压差 4.41e-9 V，dq=0）。
- 实跑完成：Cell55 历史 RPT100（DHMMM）job 62454 02:07:21；Cell54 合成参考（DDHHH）job 62452 03:05:26；Cell81 合成参考（DHHHH）job 62453 03:04:31；均 CPUcompute 1核 UNLIMITED，5 臂×239 圈（cycles101–339，含 RPT200/300），全部 RPT 38/38 batches 完成，分支检查/Li≤1.60e-13 mol/EC≤3.47e-18 mol/pore=0 全通过。Cell54/81 为已确认先验中点合成参考、非实芯标定；Cell55 为历史来源；均 `formal_calibration_allowed=false`。
- 配对结果（f=.2, λ=3）：平均系数效应 L(U3)-L(U0)=+0.012924/+0.012947/+0.076181 mAh；空间增量 L(T3)-L(U3)=−2.55e-6/+3.01e-6/+1.445e-4 mAh；T2−U0=+4.03e-6/−1.24e-6/+1.20e-4 mAh；T1−U0 max abs≤1.54e-5 mAh；全窗无加速膝点，高 LAM 支路份额略降（share dev 3.35e-5/3.36e-5/5.49e-4），湿边界偏差≤7.5e-7，析锂过电位正且上升；平均系数主导，空间异质性极弱/自限。
- Weibull 离线机制驱动（`issue39_weibull_trajectory.py`、`joule_mj1_issue39_weibull_mechanism.py`、`joule_mj1_issue39_weibull_plot.py`，提交 ac576c6 及后续）：3 跑全臂机械 LAM 驱动非负、窗口内无 gap、cycles1–100 缺口单列条件化；T3/U3 总驱动比 1.0000080/1.0000102/1.0000658，T1/U0≈1；仅 offline mechanism screening，不做正式 clean 跨芯 Dc 标定/预测。
- 工件：`results/issue-39-heterogeneity/continuous_pairing_analysis_t3u3_101_339/`（`issue39_continuous_pairing_report.md`、combined summary/CSV、9 PNG、Weibull 图）；`results/issue-39-heterogeneity/weibull_mechanism_cell*_101_339.json`；图内嵌 GitHub #39 评论（gist commit `3d9bcc73c4b4b64cc89b895c2a3b6e6f743455ee`）。未触发 λ/f 扩展、U3_recal、R1 或析锂矩封闭；当时未合流/关单；后续代码已合入 feat/digital-twin，issue 仍开放。

### 第六轮：Cell55 101–458 续接评估、固定 k Weibull 驱动修正与 clean 11D 轨迹建设（2026-12-16）

- P0-A：预检 job 62497 证明分段重载与连续 state/metadata/容量/RPT记录 diff=0，分支隔离通过；5 臂续接 jobs 62517–62521 COMPLETED（cycles340–458 + RPT400，全检查通过）。合并101–458平均效应+0.108223 mAh、空间增量+3.017e-4 mAh（0.279%）、T2−U0+2.629e-4、T1−U0 max1.541e-5；RPT400 0.1C/0.5C空间−1.94e-4/−2.04e-4、平均−0.0991/−0.0871 mAh；post-knee428–458斜率−0.205 vs pre-knee−0.371（无加速），高LAM支路份额/单位活性负荷下降（弱负反馈）；固定 k 驱动 T3/U3=1.000000144。P1 决策：不扩展λ=10/30/100，双支路负结果收口；R1暂缓。
- P0-B：修正 Weibull 驱动为固定共同 k 暴露 Delta_E=sum(Delta_lam_b/k_b)（mol·s；保留 raw 记录；旧 raw JSON 归档）；三跑 T3/U3/T2/U0/T1/U0 驱动近1；完成 φmax×m×固定Dc网格离线敏感性（仅机制响应）。clean检查仅#38 clean 11D theta可用、无clean 7D/holdout；新增 clean_dev51_cell_conditioned_11d_prior7d_mechanism tier并构建3份RPT100检查点（62501–62503 COMPLETED）；连续轨迹62504 Cell54完整101–500、62505/62506部分到420/242后CC2失败（保留失败、不盲重试）；驱动筛查总暴露44977/34630/16369 mol·s、无gap、cycles1–100缺口；因7D非cell-conditioned、无holdout、2/3未完整且未复现实测膝点，不做正式Dc/分类/DFN耦合，不造结论。
- 工件：`results/issue-39-heterogeneity/cell55_rpt100_101_458_merged_analysis/`、`weibull_fixed_k_driver_audit.md`、`clean_cell_conditioned_input_audit.md`、`weibull_mechanism_fixed_k_cell*`、`clean11d_weibull_driver_screen.*`、`continuous_pairing_analysis_t3u3_101_339/weibull_offline_dc_sensitivity.*`；提交 `086ba2c`、`1ad18e1`；Issue #39 相关测试 25 passed；当时未合流/关单；后续代码已合入 feat/digital-twin，issue 仍开放。

### 第七轮：clean 11D+prior7D 完整轨迹、固定 k 验证与 clean 7D 早期工具（2026-12-16）

- 数值修复：`62505` Cell55 cycle421 与 `62506` Cell71 cycle243 的 CC2 失败经诊断（62538/62539）为长区间 IDA 数值刚度；chunk600 预检62542等价通过。保存失败并续接：62543 Cell55 421–500 COMPLETED；62544 Cell71 243–500 至cycle407失败（62549/62550诊断后加入仅失败chunk自适应减半下限10s），62551预检通过，62552 adaptive续接407–500 COMPLETED；62504 Cell54未重跑。三芯完整101–500各400行、无缺重、分支检查/守恒通过（末态Li残差 -6.6e-14/-1.39e-13/-1.09e-13 mol）。
- 固定k暴露：分解残差≤1.3e-20 mol、阶段积分残差≤8.2e-20 mol、k_b正且权重和1、面积/湿润计权一次；完整101–500总暴露44977.266/43184.255/46345.551 mol·s（C54/C55/C71）；共同窗口速率与多臂比值已核验；共享阈值需要速率比≈1.386而观测1.00–1.05且无膝点C71最高，不兼容（`weibull_shared_threshold_identifiability.json`）；离线共享Dc/m/phi_max网格仅机制筛选，三芯完整容量未复现实测膝点，不做正式Dc/分类/DFN耦合。
- Clean 7D早期工具：`issue39_clean7d_early.py` 已确认不变的规则、批准情况检查、fail-closed观测校验、bounded多起点拟合/运行额度/Jacobian SVD/多解/独立回放、纯合成回收与秩亏/泄漏/禁用数据测试；明确缺失审批与输入（`clean7d_early_approval_request.md`），不声称正式7D标定或留出增益。
- 工件：`results/issue-39-heterogeneity/clean7d_early_conditioning_report.md`、`clean7d_early_approval_request.md`、`clean7d_early_conditioning_contract.json`、`clean7d_early_synthetic_recovery.json`、`clean_cell_conditioned_input_audit.md`、`weibull_fixed_k_driver_audit.md`、`clean11d_weibull_driver_screen.*`、`clean11d_weibull_dc_sensitivity.*`、`weibull_fixed_k_linearity_validation.json`、`weibull_shared_threshold_identifiability.json`；提交 `bb34820`、`d2aba58`；Issue #39 相关测试 26 passed；当时未合流/关单；后续代码已合入 feat/digital-twin，issue 仍开放。

## 运行约定

- 新结果写入 `results/issue-<N>-<用途>/`，不再新建 wave/stage 顶层目录。
- 旧 wave 运行脚本已随结果删除；可用 `git show pre-governance-20261216:<路径>` 查看。

## Issue #39 修复与流程重排（2026-12-18）

- 代码修复：`issue39_clean7d_early.py` 改为从当前检出根找检查来源，不再自动把 55/71/54 当作已批准起点；提供的 manifest 必须满足 `heldout_cells_excluded_verified=true`、`test48_read=false`、`sac_read=false`、`cell_8_read=false`、电芯在 Dev51 train_all 内且 `allowed_rpt_cycle>=100`，否则不批准任何起点；前向调用计数覆盖优化、Jacobian 差分、预测和独立回放，超出上限直接报错。11 个 `scripts/joule_mj1_issue39_*.py` 默认结果/数据路径改为从当前检出根推导。
- 工件更新：重新生成 `clean7d_early_conditioning_contract.json`（批准电芯列表为空、`formal_7d_calibration_allowed=false`、`formal_holdout_scoring_allowed=false`）和 `clean7d_early_synthetic_recovery.json`（120/256 次前向调用，全部通过）；旧文件保留在 `results/issue-39-heterogeneity/failed_runs/superseded_*_20261218.json`。相关测试 30 passed。
- 流程重排：按 issue 原文拆分为 M0 代码与规则检查、M1 双支路机制结论（主对照已完成，待确认是否补 `f=0.05/0.10` 和重新标定均质对照）、M2 Weibull 正式跨芯标定与整芯留出预测（当前主阻塞）、M3 关闭检查；详见工作树 `Workthrough.md`。

