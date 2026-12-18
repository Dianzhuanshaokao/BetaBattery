# 当前进展与开发流程（Workthrough.md）

## 主线

- 分支 `feat/digital-twin`（主树 `/home/zxsun/BetaBattery`）。
- 已收尾并合入：Stage A CCCV 引擎（Issue #31）、数字孪生 Path 1 边界（Issue #33）、单核优化与多进程基准（Issue #36）、非线性退化机理（Issue #37）。
- 当前活跃开发分支：
  - Issue #38：`feat/issue-38`，工作树 `/home/zxsun/.t3/worktrees/BetaBattery/feat-issue-38-1cd9999ff4dbca83`
  - Issue #39：`feat/issue-39`（上游协作分支 `origin/feat/Heterogeneous-model`），工作树 `/home/zxsun/.t3/worktrees/BetaBattery/feat-issue-37-nonlinear-7503a4cc2ea1f5ca`

## 开发流程（2026-12-18 按 issue 验收要求重排）

- 每个阶段先写清楚：要回答的问题、允许使用的数据、固定对照、必须通过的检查、主要指标、停止条件、交付物。阶段检查未过，不进入下一步。
- 先做不消耗新计算的前置检查（数据清单、已有证据、读取与守恒检查、小规模预检），再申请大算力；作业审批和运行记录先对齐。
- 失败结果只作诊断，不算阶段完成；修 bug 先补回归测试，并合回当前开发分支，不留悬空提交或只放在未跟踪 scratch 的正式报告。
- 所有脚本默认路径从当前检出根推导或显式传参；开发结果写本工作树 `results/`，不在开发阶段直接写主树结果。
- 阶段收尾只更新本文的必要状态和 issue 四行评论；未按 issue 原文达标，不写“完成/可关闭”。需要缩小范围时，由用户明确确认并记录。
- 旧轮次只作参考；若旧流程不能直接服务当前 issue 的验收条件，就重排阶段与检查，不机械延续轮次编号。

## Issue #38（非等温 / 可逆容量机制与干净 Dev51 重建）

- 状态：OPEN。A-6 探针修复 `31bc6b03` 和图表提交 `f230afc5` 已合回 `feat/issue-38`；Wave 1B v7 四臂 `62545–62548` 均失败、完整度 0/4；Track B 只有 RPT100 11D 起点辨识，Track A/B 均未达到关闭条件，Track C 未启动。
- 当前阻塞：A-6 提交次数 20 超过已登记 12 次、部分运行绑定 `codex_2` 与 `paidRun=false` 不一致，工作记录停在 leader-slurm/2；A0 统一孔体积表示检查和最小单核短回放尚未做；`feat/issue-38` 尚未推送，结果只在工作树 `results/issue-38-round*/`（未跟踪，约 1.1G）。
- 详细流程与阶段见 #38 工作树 `Workthrough.md`（A0→A1→B0→B1→B2，C 仅在 A/B 完成并经用户明确同意后启动）。

## Issue #39（非均质老化机制）

### 原始目标与当前判断

- 任务包含两条 P0 主线：① 双支路 P2D 补充验证局部 LAM 异质性的空间效应；② Weibull 局部失联模型的离线筛查、跨芯标定与留出预测。P1 R1 和析锂矩封闭仅在双支路/Weibull 证据支持时再讨论。
- 数据边界：只用 Dev51 已获准数据，不读 test48 和事先登记的六芯；不修改 #38 阈值、分组或封存规则。
- 当前结论：双支路主对照已完成并得到负结果（弱自限、无膝点）；Weibull 只完成机制层离线筛查，正式跨芯标定和整芯留出预测尚未执行。因此 **Issue #39 目前仍不满足关闭条件**。

### 已完成证据

- 双支路连续配对（`f=0.2, λ=3`）：Cell54/81 合成参考和 Cell55 历史 RPT100 检查点完成 cycles 101–339（Cell55 另完成 RPT400 后 401–458）。平均系数效应主导，空间增量 `L(T3)−L(U3)` 近零或不足平均系数效应的 0.2%，高 LAM 支路份额略降、析锂过电位始终为正，三窗均无膝点。按停止条件不扩展到 `λ=10/30/100`，不启动 R1 或析锂矩封闭。
- Weibull 固定 k 机械驱动：三芯 101–500 连续轨迹的机械 LAM 驱动非负、无 cycle gap，总分暴露 C54/C55/C71 = 44977.266/43184.255/46345.551 mol·s；cycles 1–100 未模拟，按条件化历史单列。共同窗口 101–242 速率约 111.359/109.490/115.278 mol·s/cycle；共享阈值要求 C54/C55 早期速率比约 1.386，实际仅 1.00–1.05，且无膝点 C71 速率最高，故共享阈值假设与现有驱动不兼容，不能做早晚/无跳水分类或正式预测。
- Clean 7D 工具与代码修复（2026-12-18）：
  - `src/cccv_simulation/issue39_clean7d_early.py`：检查路径改为相对当前检出根；不再在未提供 manifest 时自动把 55/71/54 当成已批准起点；manifest 必须通过 `heldout_cells_excluded_verified=true`、`test48_read=false`、`sac_read=false`、`cell_8_read=false`、电芯在 Dev51 train_all 内、`allowed_rpt_cycle>=100` 等检查；前向调用次数上限现在覆盖优化、Jacobian 差分、预测和独立回放。
  - 11 个 Issue #39 脚本的默认结果/数据路径改为从当前检出根推导，避免在 worktree 中默认写入主树 `results/`。
  - 重新生成 `clean7d_early_conditioning_contract.json`（同意的电芯列表为空、`formal_7d_calibration_allowed=false`、`formal_holdout_scoring_allowed=false`、来源哈希 `3be7416a...`）和 `clean7d_early_synthetic_recovery.json`（120/256 次前向调用，全部通过）；旧文件在 `results/issue-39-heterogeneity/failed_runs/superseded_*_20261218.json`。
  - 相关测试 30 项通过（passed）（含新增的规则、前向调用计数和脚本路径回归测试）。

### 按验收要求重排的阶段

1. **M0 代码与规则检查（2026-12-18 已完成）**
   - 退出条件：无自动列入的电芯；来源不清的 manifest 不放行任何起点；前向调用统计覆盖全部调用；Issue #39 代码和脚本中无主树绝对路径；相关测试通过。
2. **M1 双支路机制结论（主对照已完成，待确认原任务范围）**
   - 已完成 `f=0.2, λ=3` 的 U0/T1/T2/T3/U3 配对和三芯连续轨迹，结果足以支持“局部 LAM 异质性在该模型下是弱自限/近零效应、无膝点”的负结论。
   - 与 issue 原文逐条对照的未做项：`f=0.05/0.10` 未单独考察；同等早期数据重新标定的均质对照未做；Cell54/81 使用的是合成参考参数而不是实芯标定。若用户要求严格按原任务补齐，需要先定义最小补充试验；若接受现有停止条件，应在 #39 明确记录范围调整后再进入关闭检查。
3. **M2 Weibull 正式跨芯验证（未完成，当前主阻塞）**
   - 已有：机制层固定 k 驱动筛查、共享阈值可辨识性检查、离线 `Dc/m/phi_max` 敏感性网格；均不能当作正式预测。
   - 进入正式标定前必须由用户确认或提供：① 同意打开训练芯（至少 55/71/54）的 RPT200 与 cycles 101–200 早期观测；② 确认最小 7D 自由轴和实际前向模型版本；③ 同意 validation/dev_test（56/40/20、34/37/52）的整芯留出评分；④ 提供并检查 clean 11D 起点 + clean 7D cell-conditioned 起点及 `heldout_cells_excluded_verified=true` 的来源清单；⑤ 明确前向评估次数上限。
   - 执行顺序：只在校准芯上拟合共享 `Dc/m/phi_max`（不得逐芯拟合阈值或使用未来膝点），确定并固定后在整芯留出上比较原 7D 与同等计算量重新标定的均匀 LAM；报告膝点位置、前后斜率、误报、漏报、0.1C 容量、1C 未平移曲线、Q–V 和 RPT 后回容。若留出无增益或误报明显，停止 DFN 耦合；只有确有留出增益且参数可回收时，才提出最小 Weibull-DFN 耦合试验。
4. **M3 关闭检查**
   - 逐条对照 #39 原文：P0 双支路和 P0 Weibull 均有明确结论（或由用户确认范围调整），P1 决策有记录，结果索引和 issue 评论已更新，代码测试通过。达到前保持 OPEN。

### 当前阻塞与下一步

- 等待用户审阅 `results/issue-39-heterogeneity/clean7d_early_approval_request.md` 并确认 M1 是否按停止条件收束或补做 `f=0.05/0.10` 与重新标定均质对照。
- 在用户批准 M2 所需的观测访问、自由轴、留出评分和 clean 起点清单前，不启动正式 7D 标定、DFN 耦合、R1 或析锂矩封闭。

## 历史条目

- Issue #37（已关闭）：双支路 P2D 小试验证了局部 LAM 异质性和固定接触电阻在测试条件下是弱负反馈，未复现实测膝点；结论和结果见 `Achieve.md` 与 `results/issue-37-nonlinear-degradation/`。
- 仓库治理与工作树说明见 `TEAM.md`；正式结果索引见 `results/issue-index.md`。
