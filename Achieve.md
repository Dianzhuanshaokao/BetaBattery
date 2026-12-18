# 成果与验证（Achieve.md）

## Stage A CCCV（Issue #31，已收尾）

- Wave 9 独立 test48 终验：44/44 可运行区间完成，M2 严格递减 4,400/4,400，守恒与反混并均 44/44；固定总数 48 下 M3 `<5 mAh` 为 34/48、`<10 mAh` 为 41/48，可运行区间 MAE 2.9898 mAh。T1（RPT200–400）与 T2（RPT100→200）使用不同的 11D/P1 起点与 7D-E 观测约定。4 条 `cell_74` 排除项保留在总数。
- 定义与旧结果见 [AGENTS.md Stage A](AGENTS.md#stage-a-cccv-闭环) 和 [Issue 专题结果索引](results/issue-index.md)。test48 已用完且不再使用，不能再用于新模型选择。默认 7D-C、11D 条件映射及 405 端点/324 区间总盘保留。

## Issue #33 数字孪生边界

- Track A 观测与状态接口：观测历史、信念状态、候选动作、状态转移上下文（`src/cccv_simulation/twin_observation.py`）。
- Track B 反事实分叉与多区间前推：原生 CCCV 引擎 200/200 圈完成，两次模拟 RPT 各 38 批、144 步；父状态隔离（`track_b_physical_smoke/summary.md`、`track_b_full_rollout/summary.md`）。
- Track C 动作条件化退化预测：170 个 RPT200–400 区间、57 芯外层五折按芯留出；Ridge+ExtraTrees 候选 MAE 在 K=0/20/50 为 7.78/4.80/3.69 mAh（`track_c_degradation/summary.md`）。
- Track D 早期寿命：retention 观测止于 500 圈，80% SOH 达标/右删失率 0.1C 定义 1/57、98.2%，1C 定义 7/57、87.7%；不足以监督 80% EOL RUL。
- 第二轮至第五轮：控制环境与多区间递推、真实观测绑定、RPT400/sham 对照、Dev51 边界签名等，详见 `results/issue-33-digital-twin/` 与 [Issue 专题结果索引](results/issue-index.md)。关键结论：现有已确认不变的 25°C 等温 11D+7D 模型没有复现 H/D 差异，也没有经验证的 11D 精度修复。

## Issue #36 单核优化与多进程基准

- 新增 `src/cccv_simulation/step_runtime_cache.py`、`perf_profiler.py` 及 `scripts/joule_mj1_perf_*.py`；在 `ageing_forward.py`、`wetted_domain_forward.py`、`cccv_engine.py`、`rpt_protocol.py` 中强制启用运行时缓存，保持 PyBaMM 26.4.3 + CasADi + IDAKLU 方程、网格、容差、守恒检查不变。
- 单核：Step 1 基线（`62357`）构建+求解器设置占 93–94%；Step 2 消融（`62365`）单核热态单圈 5.304→1.977 s（2.68×），完整 RPT400 111.606→68.416 s（1.63×），数值差全部为 0。
- 多进程：Step 3（`62371`，c6 32 核）16/16 条开发轨迹完成，P=2/4/8/16 吞吐 243/469/887/1542 轨/小时（相对未优化单核 26.3×），与单进程结果位级一致。
- 报告：`results/issue-36-perf/`。限制：未改物理模型与积分器；边界保持 `release_ready=false`。

## Issue #37 非线性退化机理（阶段一+阶段二+阶段三晚期配对，已收束关闭）

- **Dev51 实测诊断**（仅 51 个 Dev51 电芯，保留不用的列未读）：同协议 101–500 圈 1C 容量单斜率 vs 连续分段线性（k=5 主规则，k=0/10 敏感性；ΔBIC≥10、后段更负≥0.20 mAh/圈、拐点后≥30 观测、额外损失≥5 mAh、knee 位移≤25 圈）：**15 芯明确持续加速**（4,14,17,18,19,25,36,37,39,52,53,54,55,58,75），**10 芯证据不足**，**26 芯未见明显加速**。RPT 边界 `Q[b+1]-Q[b]` 204/204 为正（中位 +27.60 mAh，半衰期 7 圈）；换协议核心台阶中位 +15.91 mAh；80% EOL 另计：0.1C RPT **0/51**，1C/Q1 **4/51**（17@494,53@474,54@423,71@456），对应 0.1C RPT500 仍 81–84%。[报告与图表](results/issue-37-nonlinear-degradation/measured_diagnosis/report.md)。
- **最小双支路耦合与 P0/P1 一致性**（cell55 RPT200 checkpoint，DHMMM，cycle201 M；CasADi/IDAKLU 联立，fraction 0.8/0.2，未改正式基线）：P0 cycle201 对齐归档官方 `m_cycle_201.json`（时长差 5.4e-5 s，容量差 2.0e-5 mAh）；P1 同参双支路 vs P0：最大相位时长差 4.0e-5 s、容量差 8.9e-6 mAh、电压差 1.5e-13 V、份额误差 3.7e-11、总锂差 2.17e-13 mol、孔体积差 1.28e-18 m3；rest 与重载续接差 0。见[一致性报告](results/issue-37-nonlinear-degradation/twin_consistency/report.md)。
- **P3 r=1 vs 4 配对（230 圈 cycles 201–430）**：U0/T1/P3 r=4（k_A=0.625k0,k_B=2.5k0，面积加权 1.0 k0）1C 容量衰减 6.976241/6.976239/6.976344 mAh；P3−U0 最大 |ΔQ| 1.04e-4 mAh、末值 −1.03e-4 mAh；局部 negative LAM 面积归一化损失比 B/A=4.001，支路活性材料变化 A −6.73e-5 / B −2.69e-4（加权平均与 U0 −1.08e-4 一致）；支路份额偏离面积权重线性增至 4.93e-4（A 份额升、B 降，弱负反馈；早期 2.00e-6/圈→晚期 2.18e-6/圈），电压约束差 ≤2.1e-13 V，析锂过电位最小 0.295–0.318 V 无析锂驱动。匹配早期校准均匀基线（k/k0=1.000081）与 P3 最大 |ΔQ| 9.48e-5 mAh、末值 −8.66e-5 mAh，无容量拐点/加速曲率。结论：**最小双支路模型中局部 LAM 异质性单独不产生容量跳水，分流呈弱负反馈**；当前最小模型固定 accessible fraction、未纳入每圈 wetting/dryout 边界更新（230 圈基线衰减弱于官方归档/实测），故对真实 MJ1 主因仍属证据不足，不能排除接触电阻/压力演化、析锂或干涸边界耦合。[延长分析](results/issue-37-nonlinear-degradation/p3_extended_230cyc_analysis/analysis_report.md) · [均匀匹配分析](results/issue-37-nonlinear-degradation/p3_uniform_match_230cyc_analysis/analysis_report.md)。
- **阶段二：官方 CCCV 边界恢复与双支路 P0/P1、P3/P2（2026-12-15）**：复用现有 `advance_accessible_domain_boundary`、wet/dryout 边界迁移、EC 外账与 handoff 重映射到独立双支路；分支面积权重只计一次，局部/整芯锂、孔体积、EC 与检查逐圈检查。
  - **官方基线恢复（P0/P1，cycles 201–300）**：Cell55 RPT200→M 原生单支路 P0 100 圈容量 3087.312732→3057.356647 mAh，衰减 **29.956086 mAh/100 圈**，与官方归档 **29.96 mAh/100 圈**一致（归档容量差 ≤8.05e-6 mAh、fraction ≤8.70e-11、dry pore ≤3.59e-16 m3）；同参双支路 P1 全部检查通过：P1−P0 最大容量差 **6.46e-6 mAh**、相位时长 **4.47e-4 s**、相位 dq **2.36e-4 mAh**、电压 **2.90e-13 V**、fraction 和 **6.61e-11**、dry pore 和 **2.72e-16 m3**、LAM 和 **3.91e-12 mol**、整芯 Li 残差 **5.16e-14 mol**、EC 差 **4.88e-13 mol**；短程 201–203 的 600 s rest 电压差 4.63e-9 V、重载容量/状态差 0。见 [P0/P1 长程报告](results/issue-37-nonlinear-degradation/official_boundary_p0p1_201_300/report.md)、[短程 rest/reload](results/issue-37-nonlinear-degradation/official_boundary_short_201_203/report.md)。
  - **官方尺度 P3（局部 LAM r=1 vs 4）**：100 圈 201–300 中 U0/T1/P3 及 20 圈早期 LAM 匹配均匀基线均衰减 29.9561 mAh；P3−U0 最大 |ΔQ| 2.64e-5 mAh、末值 −2.04e-5 mAh；P3−匹配均匀基线末值 −2.03e-5 mAh（相对 cycle201 −1.74e-5 mAh，线性斜率 −2.05e-7 mAh/圈）。局部 LAM B/A=4.0005；高 LAM 支路 B 电流份额下降（max 份额偏差 1.96e-6→2.09e-4，早/晚 10 圈斜率 2.00e-6→2.15e-6/圈），湿边界份额权重偏差 ≤1.49e-7，析锂过电位最小 0.295→0.306 V（无析锂）。**官方尺度下仍为弱负反馈/近零，无正反馈拐点**；相对容量差仅 ~2e-5 mAh/100 圈（约 30 mAh 衰减的 7e-7）。见 [P3 分析](results/issue-37-nonlinear-degradation/official_boundary_p3_100cyc_201_300_analysis/analysis_report.md) 与 [汇总](results/issue-37-nonlinear-degradation/stage2_summary_100cyc/stage2_summary.md)。
  - **官方尺度 P2（固定接触电阻）**：支路 B 附加 `r=5e-4 Ω·m²` 与初始压降匹配均匀基线 `r=7.84e-5 Ω·m²` 比较（100 圈）：P2 衰减 29.9976 mAh vs 匹配均匀 29.9660 mAh（相对 U0 29.9561）；P2−匹配均匀基线首圈偏移 −0.2046 mAh，末值 −0.2362 mAh，**相对额外衰减 +0.0316 mAh/100 圈（总衰减约 0.1%）**，且减速（早/中/晚 10 圈斜率 −4.51e-4/−3.07e-4/−2.08e-4 mAh/圈，二次项 +1.46e-6）；份额最大偏差 0.0961→0.0920 减小，低阻支路 A 先前略微多分流/衰退后电流回移（LAM B/A 0.9721→0.9731）；湿边界份额偏差 ≤4.73e-5，析锂过电位最小 0.294→0.304 V（无析锂）。**固定接触电阻异质性仅产生小幅、减速的额外衰减，仍呈负反馈，无拐点**；无独立演化证据，不提出 P4。见 [P2 分析](results/issue-37-nonlinear-degradation/official_boundary_p2_100cyc_201_300_analysis/analysis_report.md)。
  - 图：[stage2_overview.png](results/issue-37-nonlinear-degradation/stage2_summary_100cyc/stage2_overview.png)；各臂详细图见对应 `*_analysis/` 子目录。限制：仅 Cell55 RPT200→M 单一开发芯/区间与选定参数，未取 test48/六芯，未拟合实测终点；P2 只测试单一 `r_B=5e-4` 无参数搜索；当前仅支持“官方基线下局部 LAM/固定接触异质性不产生正反馈/膝点”，不排除其他芯/协议、随损伤演化接触/压力、可逆析锂或干涸边界耦合。
- **阶段三：最后一次晚期配对（Cell55 RPT400→M cycles 401–500，2026-12-15，已收束关闭 #37）**：使用 Stage A 原生 RPT400 continuation_tail checkpoint（Stage A 来源完整：DHMMM、completed_cycle 400、next_m_cycle 401、full_rpt_protocol_complete=true、38/38 batches、144/144 steps、physical_state_valid；真实后续协议 M）与阶段二完整 wetting/dryout/EC 双支路引擎，无真实终点重置。
  - 401–403 P0/P1 一致性与状态续接全检查通过：max capacity diff 2.415e-6 mAh、phase duration 4.42e-4 s、phase dq 1.337e-4 mAh、voltage 1.714e-13 V、fraction sum 4.375e-11、dry pore 1.798e-16 m3、LAM sum 8.282e-13 mol、whole-cell Li residual 1.554e-14 mol、EC diff 6.757e-13 mol；rest 600 s 电压差 4.51e-9 V / dq 0；reload next cycle 404 容量/fraction/state 差 0（该窗口无 Stage A m_cycle401 归档，archive 检查 N/A）。
  - 100 圈（401–500，覆盖实测 knee 427.5 前后）：U0/T1/P3 r=4/matched uniform（k/k0=1.0000072，来自 20 圈早期 LAM 损失比）均衰减 **20.578571 mAh**；P3−U0 max |ΔQ| 2.18e-5、final −1.687e-5 mAh；P3−matched final −1.288e-5 mAh、relative-to-cycle401 final −1.505e-5 mAh、slope −2.047e-7 mAh/cycle；初始 cycle401 效应 P3−U0 −8.72e-7 / P3−matched +2.17e-6 mAh。local LAM B/A 4.000002→4.000494；current-share max deviation 2.091e-6→2.121e-4（mean slope 早/中/晚 6.171e-7/5.971e-7/5.723e-7）；wetting fraction weight deviation max 9.814e-8；plating overpotential min 0.3177→0.3262/0.3263 V（始终正）；plating inventory 8.081e-5/2.020e-5→7.278e-5/1.819e-5 mol（RPT 后早期剥离/松弛为主，未新增析锂）；dead-Li 3.249→3.712 mol/m3。**晚期共同初态开始的局部 LAM 异质性仍仅 ~1e-5 mAh 极弱负反馈，无正反馈/拐点；仅检验晚期敏感性，不代表从早期积累空间损伤的全历史。**
  - 实测对照：Cell55 实测 1C 401–500 3028.760→2926.967 mAh（衰减 101.793 mAh，raw slope −0.9283 mAh/cycle；RPT400/500 3030.746/2974.077 mAh，RPT500 retention 87.50%，1C 86.46%）；Stage 1 稳健 knee 427.5（k=0/10:424.5/429.5），early/late slopes −0.4568/−0.9375 mAh/cycle，extra late loss 35.09 mAh，ΔBIC 628.6；RPT400 boundary jump +25.617 mAh、first excess 26.298 mAh、half-life 12 cycles。模型 U0 起点 3028.085 mAh（与实测差 0.675），但 cycle500 3007.506 vs 2926.967（高 80.539 mAh），模拟衰减 20.579 vs 101.793 mAh；固定窗斜率 401–427 −0.2168 / 428–500 −0.2002 mAh/cycle（略减速；break fit knee443 slope change +0.0138，非加速膝点）；模型 RPT400 jump −2.402 mAh，首圈 excess 0.334 mAh（数圈内衰减完）。**当前等温 11D+7D+官方边界基线未能重现实测晚期 knee 与 RPT 瞬态；空间异质性在已测试条件下不是 MJ1 knee 主因。**
  - 产物：`results/issue-37-nonlinear-degradation/late_rpt400_consistency_401_403/`、`late_rpt400_p3_pilot_401_420*`、`late_rpt400_p3_100cyc_401_500*`、`late_rpt400_stage3_summary/`（含 `stage3_timeseries.csv`、`stage3_late_overview.png`、`stage3_late_diagnostics.png`）；GitHub #37 最终评论内嵌 5 图（既有 gist commit `26e05d8cf288d30f0a8675c43dbe96ff0aebf80b`）；#37 已关闭；#38 已补充结论评论（不改 #38 阈值/禁用规则、不启动 #38 实现或计算）。#37 最终评论: https://github.com/Dianzhuanshaokao/BetaBattery/issues/37#issuecomment-7725049021 ; #38 结论评论: https://github.com/Dianzhuanshaokao/BetaBattery/issues/38#issuecomment-7725057434
- **资源记录**：全 Issue #37 20 个作业按申请累计 **430 min / 480 min（7.17 / 8 核时）**，实际 Slurm elapsed **193.78 min（3.23 核时）**；阶段一 6 作业 220 min、阶段二 11 作业 145 min、阶段三 3 作业 65 min（62404 5min/1:45 elapsed、62405 10min/7:18、62406 50min/30:06；无失败）；失败作业 62375/62376 与 62393–62397 计入申请且未自动重投；无运行作业。均 CPUcompute 1 CPU 单线程 `--no-requeue`、省略 `--mem`；未读取 test48/事先登记六芯，未改正式 11D/7D 基线，未合流/推送主分支。质量标志保持 `release_ready=false, parameter_truth_available=false, verdict_emitted=false, exact_waveform_match=false`。

## Issue #38 / #39（进行中）

- #38 进行中：非等温/可逆容量机制；Wave 1B 四个作业 62545–62548 失败，A-6 探针和图表修复已合回 `feat/issue-38`（`31bc6b03`、`f230afc5`）；Track A/B 均未达到关闭条件。
- #39 进行中：双支路主对照完成（三芯弱自限、无膝点，按停止条件不扩展）；Weibull 离线驱动与共享阈值筛查完成，但正式共享 Dc 标定和整芯留出预测未执行；clean 7D 工具与规则修复完成，等待用户确认训练/留出观测和 clean 起点清单。

## Issue #39 首轮离线证据与最小设计（2026-12-15，零新计算）

- 仅既有 Dev51 数据离线核对：Cell54/55/81 表型（Cell54 knee308.5 clear；Cell55 knee427.5 clear；Cell81 no clear）与原生检查点清单：Cell54 无原生 checkpoint；Cell81 仅 legacy trapping_pool chain（protocol DHHHH 101–400）；Cell55 Stage A chain RPT100 conditioned prefix + RPT200/300/400 qualified（DHMMM，101–200 H、201–400 M），旧 model/11D/7D 来源检查发现含已保留不用的电芯数据（clean prior pools 0/12）；#37 仅 Cell55 双支路算例且无跳水复现，无其他双支路跳水或 H 双支路算例。
- Weibull 驱动检查：现有 legacy Cell55/81 mechanical LAM 增量 cycles101–400 全非负（sum 1.861e-3/1.793e-3 mol）但历史 cycles1–100 缺口、401–500 缺失且来源不干净；Cell54 无轨迹；当前无 clean Dev51-only 驱动，未做 Weibull 拟合、未耦合 DFN、未启动 R1。已给出 D 定义/归一化约束、φ_max{5,10,20%}×m{2,3,5}×共享 D_c 候选、#38 兼容整芯留出与误报/漏报/基线方案。
- 双支路最小设计：U0/T1/T2(r=4)/T3(λ=3)/U3(kbar=1.4k0)/U3_recal，f=0.2；空间增量 `L(T3)-L(U3)`，平均系数效应 `L(U3)-L(U0)`；核时估算最小6臂约1.0–1.25核时/100圈，三芯约6–8核时申请（未提交/待确认）；停止条件与因果时序判据见 #39 评论与工件。
- 工件：`/home/zxsun/BetaBattery/results/issue-39-first-round/`（报告/CSV/JSON/2 PNG/来源哈希/离线脚本）；#39 首轮评论 https://github.com/Dianzhuanshaokao/BetaBattery/issues/39#issuecomment-7730064522 ；实际开发分支 `feat/issue-39`（对应上游分支 `feat/Heterogeneous-model`，基线 `3ba82f8`），已合入 `feat/digital-twin`，GitHub #39 仍开放；正式 Weibull 标定和整芯留出预测尚未完成。

## Issue #39 第二轮可执行研究工具与合成验证（2026-12-15，无新计算）

- 新增独立研究模块（不改正式引擎/模型/configs）：`src/cccv_simulation/issue39_twin.py`、`issue39_history.py`、`issue39_clean_gate.py`、`issue39_weibull.py`、`issue39_runner.py`；CLI `scripts/joule_mj1_issue39_prepare.py`、`scripts/joule_mj1_issue39_twin.py`；测试 `tests/test_joule_mj1_issue39_{twin,clean_gate,weibull}.py`。
- 验证：Issue #37 + #39 测试 **25 passed**（#39 新测试 17）；合成覆盖 q 条件失联/存活乘积/零损伤/禁双计数/无未来泄漏、共享 Dc 合成回收与整芯留出误报/漏报、T3/U3 配置 area-weight 一次计权、空间增量 vs 平均系数效应分离、连续历史状态往返/arm-cycle-time 错误拒绝、clean 检查拒绝 legacy/禁用数据/trapping/hash/protocol。离线 CLI `twin-plan`/`check-clean-checkpoint`/Weibull 工具烟雾通过；现有 legacy Cell55 checkpoint 被 clean 检查拒绝（exit3）。无 Slurm/新仿真；审批请求与代码范围/运行额度/检查点约定/作业规则/停止条件记录于 `results/issue-39-development/issue39_round2_status_and_approval_request.md`；第二轮评论：https://github.com/Dianzhuanshaokao/BetaBattery/issues/39#issuecomment-7730394209 。

## Issue #39 第三轮：仿真直接批准与 clean 输入阻塞（2026-12-15）

- 新增 `slurm/joule_mj1_issue39_twin.sbatch`（CPUcompute 单核、`--no-requeue`、省略 `--mem`/`--time`，按集群默认/UNLIMITED 时限，不设人工运行额度上限）；调用带 clean 检查的 runner。当前合格 clean Dev51 checkpoint/manifest 数为 0：现有 Cell55/81 legacy 路径被 clean 检查拒绝、Cell54 无 checkpoint、#38 round1 仅运行中记录（无 endpoint_checkpoint/pkl/manifest）。队列仅 #38 jobs `62410/62411/62412` RUNNING (33–34min, UNLIMITED, c8)；**#39 未提交任何作业/仿真**，未绕过检查、未读保留不用/test48、未改 #38 分组/阈值。状态工件：`results/issue-39-development/clean_input_readiness.json`、`issue39_round3_submission_status.md`。待 #38 合规 clean input 产出后立即提交 U0/T1 一致性及 T3/U3 配对。第三轮评论：https://github.com/Dianzhuanshaokao/BetaBattery/issues/39#issuecomment-7731715725 。

## Issue #39 第四轮：历史机制层双支路实跑（2026-12-15）

- 检查分层（`clean_dev51` vs `historical_mechanism`，历史层仅限批准的 #37 Cell55 Stage-A/RPT checkpoint并标来源受限）；提交 Slurm `62420`（U0/T1一致性+rest/reload，COMPLETED 00:01:48，UNLIMITED，1核；全检查通过）与 `62421`（Cell55 RPT400→M 401–458，f=.2 λ=1,3，5臂×58圈，UNLIMITED 1核，Elapsed 00:29:18；科学数据/诊断/连续快照完整，仅完成后 CLI print `a["name"]` KeyError 致 FAILED，修复 `ee560d1`，不自动重投）。结果：U0/T1/T2/U3/T3 衰减 12.31256599/12.31256108/12.31257040/12.32948011/12.32949299 mAh；L(U3)-L(U0)=+0.016914 mAh，空间增量 L(T3)-L(U3)=+1.288e-5 mAh（无加速）；local LAM B/A≈3.000，高LAM支路电流份额降（2.23e-6→1.31e-4 share dev，弱负反馈），wetting dev≤4.32e-8，析锂过电位0.31765→0.32254 V，Li/EC/pore守恒全过。工件 `results/issue-39-heterogeneity/cell55_rpt400_t3u3_401_458/`；评论 https://github.com/Dianzhuanshaokao/BetaBattery/issues/39#issuecomment-7736725458 ；分支 feat/issue-39（上游分支 feat/Heterogeneous-model），当时未合流/关单；后续代码已合入 feat/digital-twin，issue 仍开放。

## Issue #39 第五轮：连续 RPT 历史配对、静置容差修复与 Weibull 机械驱动离线检查（2026-12-16）

- 修复：双支路耦合系统零电流 RPT 静置因分支电流接近 0 与名义 `atol=1e-12 A` 失配而失败；新增可选 `branch_current_atol_a`（仅 #39 连续 twin RPT 入口设 `1e-10 A`，物理静置电流严格 0 A；`0ceb4e4`）。Cell81 合成参考 cycles101–103 含 rest600s 全检查通过（job 62456，00:01:39；rest 电压差 4.41e-9 V，dq=0）。
- 实跑完成：Cell55 历史 RPT100（DHMMM）job 62454 02:07:21；Cell54 合成参考（DDHHH）job 62452 03:05:26；Cell81 合成参考（DHHHH）job 62453 03:04:31；均 CPUcompute 1核 UNLIMITED，5 臂×239 圈（cycles101–339，含 RPT200/300），全部 RPT 38/38 batches 完成，分支检查/Li≤1.60e-13 mol/EC≤3.47e-18 mol/pore=0 全通过。Cell54/81 为已确认先验中点合成参考、非实芯标定；Cell55 为历史来源；均 `formal_calibration_allowed=false`。
- 配对结果（f=.2, λ=3）：平均系数效应 L(U3)-L(U0)=+0.012924/+0.012947/+0.076181 mAh；空间增量 L(T3)-L(U3)=−2.55e-6/+3.01e-6/+1.445e-4 mAh；T2−U0=+4.03e-6/−1.24e-6/+1.20e-4 mAh；T1−U0 max abs≤1.54e-5 mAh；全窗无加速膝点，高 LAM 支路份额略降（share dev 3.35e-5/3.36e-5/5.49e-4），湿边界偏差≤7.5e-7，析锂过电位正且上升；平均系数主导，空间异质性极弱/自限。
- Weibull 离线机制驱动（`issue39_weibull_trajectory.py`、`joule_mj1_issue39_weibull_mechanism.py`、`joule_mj1_issue39_weibull_plot.py`，提交 ac576c6 及后续）：3 跑全臂机械 LAM 驱动非负、窗口内无 gap、cycles1–100 缺口单列条件化；T3/U3 总驱动比 1.0000080/1.0000102/1.0000658，T1/U0≈1；仅 offline mechanism screening，不做正式 clean 跨芯 Dc 标定/预测。
- 工件：`results/issue-39-heterogeneity/continuous_pairing_analysis_t3u3_101_339/`（`issue39_continuous_pairing_report.md`、combined summary/CSV、9 PNG、Weibull 图）；`results/issue-39-heterogeneity/weibull_mechanism_cell*_101_339.json`；图内嵌 GitHub #39 评论（gist commit `3d9bcc73c4b4b64cc89b895c2a3b6e6f743455ee`）。未触发 λ/f 扩展、U3_recal、R1 或析锂矩封闭；当时未合流/关单；后续代码已合入 feat/digital-twin，issue 仍开放。

## Issue #39 第六轮：Cell55 101–458 续接评估、固定 k Weibull 驱动修正与 clean 11D 轨迹建设（2026-12-16）

- P0-A：预检 job 62497 证明分段重载与连续 state/metadata/容量/RPT记录 diff=0，分支隔离通过；5 臂续接 jobs 62517–62521 COMPLETED（cycles340–458 + RPT400，全检查通过）。合并101–458平均效应+0.108223 mAh、空间增量+3.017e-4 mAh（0.279%）、T2−U0+2.629e-4、T1−U0 max1.541e-5；RPT400 0.1C/0.5C空间−1.94e-4/−2.04e-4、平均−0.0991/−0.0871 mAh；post-knee428–458斜率−0.205 vs pre-knee−0.371（无加速），高LAM支路份额/单位活性负荷下降（弱负反馈）；固定 k 驱动 T3/U3=1.000000144。P1 决策：不扩展λ=10/30/100，双支路负结果收口；R1暂缓。
- P0-B：修正 Weibull 驱动为固定共同 k 暴露 Delta_E=sum(Delta_lam_b/k_b)（mol·s；保留 raw 记录；旧 raw JSON 归档）；三跑 T3/U3/T2/U0/T1/U0 驱动近1；完成 φmax×m×固定Dc网格离线敏感性（仅机制响应）。clean检查仅#38 clean 11D theta可用、无clean 7D/holdout；新增 clean_dev51_cell_conditioned_11d_prior7d_mechanism tier并构建3份RPT100检查点（62501–62503 COMPLETED）；连续轨迹62504 Cell54完整101–500、62505/62506部分到420/242后CC2失败（保留失败、不盲重试）；驱动筛查总暴露44977/34630/16369 mol·s、无gap、cycles1–100缺口；因7D非cell-conditioned、无holdout、2/3未完整且未复现实测膝点，不做正式Dc/分类/DFN耦合，不造结论。
- 工件：`results/issue-39-heterogeneity/cell55_rpt100_101_458_merged_analysis/`、`weibull_fixed_k_driver_audit.md`、`clean_cell_conditioned_input_audit.md`、`weibull_mechanism_fixed_k_cell*`、`clean11d_weibull_driver_screen.*`、`continuous_pairing_analysis_t3u3_101_339/weibull_offline_dc_sensitivity.*`；提交 `086ba2c`、`1ad18e1`；Issue #39 相关测试 25 passed；当时未合流/关单；后续代码已合入 feat/digital-twin，issue 仍开放。

## Issue #39 第七轮：clean 11D+prior7D 完整轨迹、固定 k 验证与 clean 7D 早期工具（2026-12-16）

- 数值修复：`62505` Cell55 cycle421 与 `62506` Cell71 cycle243 的 CC2 失败经诊断（62538/62539）为长区间 IDA 数值刚度；chunk600 预检62542等价通过。保存失败并续接：62543 Cell55 421–500 COMPLETED；62544 Cell71 243–500 至cycle407失败（62549/62550诊断后加入仅失败chunk自适应减半下限10s），62551预检通过，62552 adaptive续接407–500 COMPLETED；62504 Cell54未重跑。三芯完整101–500各400行、无缺重、分支检查/守恒通过（末态Li残差 -6.6e-14/-1.39e-13/-1.09e-13 mol）。
- 固定k暴露：分解残差≤1.3e-20 mol、阶段积分残差≤8.2e-20 mol、k_b正且权重和1、面积/湿润计权一次；完整101–500总暴露44977.266/43184.255/46345.551 mol·s（C54/C55/C71）；共同窗口速率与多臂比值已核验；共享阈值需要速率比≈1.386而观测1.00–1.05且无膝点C71最高，不兼容（`weibull_shared_threshold_identifiability.json`）；离线共享Dc/m/phi_max网格仅机制筛选，三芯完整容量未复现实测膝点，不做正式Dc/分类/DFN耦合。
- Clean 7D早期工具：`issue39_clean7d_early.py` 已确认不变的规则、批准情况检查、fail-closed观测校验、bounded多起点拟合/运行额度/Jacobian SVD/多解/独立回放、纯合成回收与秩亏/泄漏/禁用数据测试；明确缺失审批与输入（`clean7d_early_approval_request.md`），不声称正式7D标定或留出增益。
- 工件：`results/issue-39-heterogeneity/clean7d_early_conditioning_report.md`、`clean7d_early_approval_request.md`、`clean7d_early_conditioning_contract.json`、`clean7d_early_synthetic_recovery.json`、`clean_cell_conditioned_input_audit.md`、`weibull_fixed_k_driver_audit.md`、`clean11d_weibull_driver_screen.*`、`clean11d_weibull_dc_sensitivity.*`、`weibull_fixed_k_linearity_validation.json`、`weibull_shared_threshold_identifiability.json`；提交 `bb34820`、`d2aba58`；Issue #39 相关测试 26 passed；当时未合流/关单；后续代码已合入 feat/digital-twin，issue 仍开放。

## Issue #39 修复与流程重排（2026-12-18）

- 代码修复：`issue39_clean7d_early.py` 改为从当前检出根找检查来源，不再自动把 55/71/54 当作已批准起点；提供的 manifest 必须满足 `heldout_cells_excluded_verified=true`、`test48_read=false`、`sac_read=false`、`cell_8_read=false`、电芯在 Dev51 train_all 内且 `allowed_rpt_cycle>=100`，否则不批准任何起点；前向调用计数覆盖优化、Jacobian 差分、预测和独立回放，超出上限直接报错。11 个 `scripts/joule_mj1_issue39_*.py` 默认结果/数据路径改为从当前检出根推导。
- 工件更新：重新生成 `clean7d_early_conditioning_contract.json`（批准电芯列表为空、`formal_7d_calibration_allowed=false`、`formal_holdout_scoring_allowed=false`）和 `clean7d_early_synthetic_recovery.json`（120/256 次前向调用，全部通过）；旧文件保留在 `results/issue-39-heterogeneity/failed_runs/superseded_*_20261218.json`。相关测试 30 passed。
- 流程重排：按 issue 原文拆分为 M0 代码与规则检查、M1 双支路机制结论（主对照已完成，待确认是否补 `f=0.05/0.10` 和重新标定均质对照）、M2 Weibull 正式跨芯标定与整芯留出预测（当前主阻塞）、M3 关闭检查；详见工作树 `Workthrough.md`。

## 工作流（已停用）

- V2.5 / V2.4.2 T3 工作流（`workflows/` 与 `~/.t3/workflows/`）已于 2026-12-16 停用并从仓库移除；代码保留在 git 历史（`git show 4ac76cd` 等）和备份 bundle 中。