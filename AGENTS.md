# BetaBattery 项目约束

继承全局AGENTS，仅列项目差异；数值引用配置，模块细节按需读取局部AGENTS，不重复参数表或历史。概览见[README](README.md)，状态见[Achieve](Achieve.md)，当前任务见[Workthrough](Workthrough.md)。

## 1. 范围与工程适度性

- 主线为 25°C Joule MJ1 原生 11D+7D P2D。Stage A 按各芯名义两段 CCCV 历史完成区间闭环，验收见 [Stage A CCCV 闭环](#stage-a-cccv-闭环)（Issue #31 已验收关单，成果保留）。Issue #33 已按 Path 1 科学边界收口并合入 `feat/digital-twin`，并非全精度通过，保持 `release_ready=false`，成果保留。当前 CCCV `src/cccv_simulation` 主线按 #36（数值等价的单核与吞吐优化）、#37（双支路局部损伤/非线性拐点机理）、#38（非等温/可逆容量机制与干净 Dev51 11D+7D 重建、条件六芯评估）推进；MSCC 独立工程（`worktrees/mscc_simulation/src/mscc_simulation`，独立 worktree/分支；当前主树无 `src/mscc_simulation`）保持既有冻结基线，暂不切向。旧控制研究在 Issue #30 及 Git 历史中复现。
- 数字孪生与边界文件：[twin_observation.py](src/cccv_simulation/twin_observation.py)（观测/信念/动作合同）、[twin_rollout.py](src/cccv_simulation/twin_rollout.py)（原生反事实前推）、[action_conditioned_degradation.py](src/identification_7d/action_conditioned_degradation.py)（动作支持域、Mahalanobis OOD、Conformal 与轨迹评分）、[early_rul_control.py](src/cccv_simulation/early_rul_control.py)（删失审计、多区间 SOH 传播与早期 RUL/控制）、[round5_cell8_controls.py](src/cccv_simulation/round5_cell8_controls.py)（Round5 cell-8 开发态 RPT400 投影与等时 sham 对照）、[anode_overhang.py](src/cccv_simulation/anode_overhang.py)（可选负极 overhang，默认 `None`）。7D-E v7 仅 `log10(D_SEI)` 单轴有效，其余六轴冻结且 `second_mechanism_supported=false`，不宣称微观参数真值。K20/50 在线同化与真实观测绑定同芯/同轨迹/已执行窗口的因果观测；Conformal 与 Mahalanobis OOD 仅在 dev57/纯开发特征支持域内作为探索性诊断与 fail-closed 保护，不夸大已验证覆盖或外部泛化。早期寿命使用 `SOH@500` 固定视界与 85%/90% 删失感知里程碑，不外推伪 80% EOL 标签。
- 分开记录 DFN 前向与原生续接能力、完整引擎验收和后续推广。前向可行性按实跑范围交付。Stage A 的完整引擎验收由同一条区间运行的 M1、M2、M3 联合决定。
- 最小修复、复用入口，不增未来框架、冗余审计、SHA/job强绑定或手动放行字段。硬阻断限于必需输入/语义不兼容或求解/结果失效；研究指标及非必要metadata仅评价/诊断。
- 验证与改动相称，通过即收尾；适用旧证据直接引用，不自动全量重跑。常规实现自主推进，只有新增科学取舍或已确认范围/资源约束变化再询问；失败不造值、不改标成功。

## 2. 数据与证据

- 主数据Mendeley `10.17632/p5vbbytz3x.1`，discharge分卷Zenodo `10.5281/zenodo.17844207`/官方v1.0.4；raw只读。Joule/VITO不混源，已用于开发称Joule-adapted，不称外部盲验证。
- 405 条 Q–V 为 81 颗 × RPT100–500，无 fresh 完整 Q–V。放电 Q–V 源缺实测 I、时间和 Step，不重造时钟、寿命波形、首行 OCV 或未知静置。`cleaned` 非标准 SBI 入口，按[数据规范](data/LG_MJ1/AGENTS.md)保留。Stage A 已消耗的 `test48` 永久封存，不再用于新模型开发或选择；预登记六芯 `9, 13, 69, 80, 77, 21` 仅在用户明确授权下访问。
- 编码`(100,2) float32`：Q从0到源末端均匀100点、线性插值V，通道`[Q_Ah/3.5,(V-2.5)/1.7]`，展平200D；不按自身容量归一化、clip、裁尾或加实验噪声。缺LLI/LAM不补零/插值/借用，异常及excluded保留在预期分母。
- 整cell切分，区间用本cell/RPT起点；电流对外充电正，PyBaMM显式转换。脉冲R保留倍率/SOC/静置/来源，不混同Joule 2C/10s与VITO 1C/30s。
- 拟合不证明参数真值/可辨识性，无真值评价保留`parameter_truth_available:false, verdict_emitted:false`；隐态/储液假设不冒充辨识结果。

## 3. 11D与固定模型

- 固定物理以[spec](configs/cell_specs/lg_mj1_spec.py)为准：注册材料为NMC811 / Gr–SiOx，3.5Ah、298.15K、2.5–4.2V，使用本地Si–graphite / NMC811 OCP；材料身份与当前求解采用的单相有效石墨力学迁移假设分开表述，不推称纯石墨或零SiOx。不换OCP/加偏置，固定几何不冻结活性分数。
- 顺序/坐标/范围见[11D prior](configs/sbi_0p1c_prior.json)，不覆盖作者box基线。物理prior为box在几何/OCV域的联合条件化；不clip、不逐theta条件均匀，不按solver成功定义prior。
- D_s乘固定sto函数，D_e/sigma_e为缩放，R_f为5nm参考界面比膜电阻。快照为恒定5nm SEI/均匀有效theta，无7D老化；不用initial_soc覆盖或补造准备史。
- 沿用[simulation](configs/sbi_0p1c_simulation.json)、[posterior](configs/sbi_0p1c_posterior.json)、[split](configs/internal/sbi_0p1c_real_split.json)：固定尝试、全部终结后合并成功项，保留失败/选择效应。TARP为UNSUPPORTED，训练loss不代验证。

## 4. 7D与Joule协议

- [7D prior](configs/joule_mj1_7d_prior.json)/[边际](configs/internal/joule_mj1_7d_prior_margins.json)：七个log10三角参数，Li2025 best-fit为众数，不改轴/单位/分布。LAM用[s-1]比例项，kcr显式温度函数、25°C冻结既定活化能；不借其他电芯默认物理量。
- 观测顺序`[SOH,R,LLI,LAM_NE,LAM_PE]`，逐通道mask；特征/行映射见interval_index。验证取实际draw0，不取均值或按真实残差选优，验证候选不collect回训练。324个预期间隔、excluded及失败均保留。
- Joule 老化和 RPT 使用名义协议；M/D/H与S13顺序见[配置规范](configs/AGENTS.md#joule老化与rpt语义)。整场RPT完成才续M，单批/放电完成不升级资格。
- Stage A（7D区间辨识与Joule实测验证，关联#5/#15/#31）按各电芯实际历史名义6步两段CCCV M/D/H执行（RPT及截止见[配置规范](configs/AGENTS.md#joule老化与rpt语义)），固定分母324，缺失/失败均保留。
- 保持区间IDAKLU/分量容差/物质体积孔隙率及项目内corrected_spatial_averages；不改安装的PyBaMM或借重构改模型。Li2025 DOI `10.1038/s41467-025-57968-3`。

### Stage A CCCV 闭环

1. **M1 起点容量误差 <5 mAh**。用同芯起点 RPT 的实测 `0.1C Q–V` 辨识 11D 并热加载。独立回放 `0.1C` 放电，要求映射后的模拟容量与该 RPT **实测容量**之差的绝对值小于 5 mAh。通过后完成起点 RPT 剩余步骤。
2. **M2 容量逐圈严格下降**。从通过 M1 的状态加载 CCCV 专用 7D 辨识结果，按该芯名义 M/D/H 前推 100 圈。用同一测量协议在隔离分叉上记录第 0 至 100 圈容量，要求每一对相邻读数 `Q[k+1] < Q[k]`。
3. **M3 终点容量误差 <5 mAh**。完成终点名义 RPT，要求模拟 `0.1C` 放电容量与同芯同 RPT 实测容量之差的绝对值小于 5 mAh。留出区间的终点观测仅用于评分。

同一相邻 RPT 区间、同一运行链三项均通过才记为联合达标。报告逐区间误差、原始容量读数、失败与联合达标数。映射前的原生仿真容量、Q–V 曲线形状和 1C 衰减形状用于诊断。P1 的 `RPT100` 容量锚定、原生续接和 7D 搜索属于开发可行性证据。

## 5. 原生续接与端点映射

- 引擎实现位于 `src/cccv_simulation/`，主入口为 [CCCV 区间 CLI](scripts/joule_mj1_cccv_interval.py)。续接保留原生场、储液边界外账、机械 LAM、handoff 和累计时间。旧 CCCV 检查点的模块名在反序列化时映射，续接资格按名义 CCCV 来源检查。
- 11D全部自由坐标进入请求。先accepted handoff，再按`eps_new=eps_native*eps_target/<eps_native>_V`缩放；以新eps及体积权重算均值，`c_new=c_native+cmax*theta_target-<c_native>_(eps_new,V)`，保留梯度，越界拒绝不clip。一次DAE一致化后用target identity handoff；raw/H基准/投影锂差额分账。
- 保留其他锂池物质量、7D、L_SEI,ref、几何/f；SEI厚度、孔隙和电解液可按本构一致变化，不挪其他池配平。`rho_SEI=R_f/5nm`，膜项`R_f*L_SEI/5nm`；死锂`gamma=gamma0*Lref/L_SEI`，续接不刷新Lref。`N_e=c_e V_e`，可访问域满液；局部润湿与面积比例不相乘。
- 共享条件为同相位完整微分物理场（按native scale/reference解码）、7D/参考量、边界/外账；代数场重算，cell/RPT仅分组来源，24D摘要不替代完整场。缩放仅训练cell等权fit后冻结，不用val/test/query拟合或clip；训练常量在新context改变须报告unsupported。分组/次数见[共享配置](configs/joule_mj1_endpoint_sbi_shared.json)，独立test不复用选模坐标/上下文；旧forward不冒充修复后证据。

## 6. 文件与文档

- 唯一入口、lower_snake_case、Joule用joule_mj1前缀；禁止时间戳run目录及new/final/tmp副本，时间只记metadata；官方raw/既有稳定路径保留。
- src放实现、scripts薄CLI、tests正式测试；探针隔离template，active不引用。docs仅文献，.superpowers为本机忽略区，对外合同不得只放这里。
- 新 CCCV 结果写入 `results/CCCV/`，既有证据保留原路径，默认忽略；权重唯一放model/11D或model/7D。大数组/raw/日志/环境/scratch不入Git，禁整目录force-add。
- 每个活跃工作树按用途最多保留一套 11D 和一套 7D 模型，模型归属与恢复入口见 [model/README.md](model/README.md)。
- **每阶段收尾及切换任务时整理清理Achieve.md、Workthrough.md，禁止冗余叙述和流水账。** Workthrough只留当前目标、待办/决策/阻塞；Achieve只留有效成果、入口、验证范围/限制。合并重复结论，删除过时计划与逐轮过程；作业、事故、逐曲线细节用results索引链接，不复制，不另建历史副本。
- AGENTS放稳定要求，README放概览/用法；不复制全局规范、数值表和历史，不另造平行合同。

### 6.4 兼容与退役

清理先核归属/依赖，只删确认范围；保留正式测试及科学证据，不凭test/tmp命名删除。退役代码恢复前重新核验，不作默认入口；恢复方式在results索引，逐文件历史用Git。

## 7. 执行

- 手工 worktree 使用项目根的 `worktrees/<任务名>/`。T3 委派使用工具管理的隔离检出。每个检出同一时间只有一个写者。科学输出统一写入主工作树的 `results/`，运行时通过项目路径参数或 `BETABATTERY_RESULTS_DIR` 指向该目录。[Worktree 规则](TEAM.md#5-worktree-规则)
- 委派须获用户明确授权。阶段团队授权覆盖该阶段内符合条件的后续切片和复核，直到阶段收口、授权撤回或范围改变。仅批准方案或仅授权一批 Worker 时，按该授权的实际范围执行。越界前须获新授权。团队协作沿用 [团队宪章](TEAM.md) 与 `betabattery-team-v25` 的 single-leader-subagent / `leader-ledger` 模式。
- 科学选择须确认，常规实现按既有授权推进。固定尝试的预算按原授权执行，禁止自动复用已消耗预算或重试、补抽。
- pp、`PYTHONPATH=src:.`；CPUcompute仿真/GPUcompute训练，禁登录节点耗时计算及rtk proxy。集群预检沿用全局，mem省略或0；单个仿真实际仅占 1 核，Slurm 按 `--cpus-per-task=1` 申请，多分配核数无益；作业使用 `CPUcompute` 单核单线程（`OMP_NUM_THREADS=OPENBLAS_NUM_THREADS=MKL_NUM_THREADS=1`）、`--no-requeue`、省略 `--mem`。
- 计算/数据按RED→GREEN→REFACTOR、保留traceback。src用相对路径或BETABATTERY_DATA_DIR/BETABATTERY_RESULTS_DIR，CLI拒绝覆盖科学输出。

## 8. 按需读取

| 文档 | 用途 | 链接 |
| --- | --- | --- |
| 配置 | 数值权威入口、运行合同 | [configs/AGENTS.md](configs/AGENTS.md) |
| 数据 | 来源、摄取与语义 | [data/AGENTS.md](data/AGENTS.md)、[Joule](data/LG_MJ1/AGENTS.md)、[VITO](data/VITO_MJ1/AGENTS.md) |
| 数据/辨识/仿真 | 核心四域与配置边界 | [configs/AGENTS.md](configs/AGENTS.md)、[data/AGENTS.md](data/AGENTS.md) |
| 结果 | 科学运行与复现证据 | [results/CCCV/README.md](results/CCCV/README.md) |
