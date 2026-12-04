# BetaBattery 项目约束

继承全局AGENTS，仅列项目差异；数值引用配置，模块细节按需读取局部AGENTS，不重复参数表或历史。概览见[README](README.md)，状态见[Achieve](Achieve.md)，当前任务见[Workthrough](Workthrough.md)。

## 1. 范围与工程适度性

- 主线为 25°C Joule MJ1 原生 11D+7D P2D。Stage A 的交付目标是按各芯名义两段 CCCV 历史完成区间闭环，验收见 [Stage A CCCV 闭环](#stage-a-cccv-闭环)。MSCC 用独立四段控制协议，沿用原生状态、储液边界外账和守恒合同。两条路线各自说明模拟协议与终态。
- 分开记录 DFN 前向与原生续接能力、完整引擎验收和后续推广。前向可行性按实跑范围交付。Stage A 的完整引擎验收由同一条区间运行的 M1、M2、M3 联合决定。
- 最小修复、复用入口，不增未来框架、冗余审计、SHA/job强绑定或手动放行字段。硬阻断限于必需输入/语义不兼容或求解/结果失效；研究指标及非必要metadata仅评价/诊断。
- 验证与改动相称，通过即收尾；适用旧证据直接引用，不自动全量重跑。常规实现自主推进，只有新增科学取舍或已确认范围/资源约束变化再询问；失败不造值、不改标成功。

## 2. 数据与证据

- 主数据Mendeley `10.17632/p5vbbytz3x.1`，discharge分卷Zenodo `10.5281/zenodo.17844207`/官方v1.0.4；raw只读。Joule/VITO不混源，已用于开发称Joule-adapted，不称外部盲验证。
- 405 条 Q–V 为 81 颗 × RPT100–500，无 fresh 完整 Q–V。放电 Q–V 源缺实测 I、时间和 Step，不重造时钟、寿命波形、首行 OCV 或未知静置。`cleaned` 非标准 SBI 入口，按[数据规范](data/LG_MJ1/AGENTS.md)保留。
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
- 观测顺序`[SOH,R,LLI,LAM_NE,LAM_PE]`，逐通道mask；特征/行映射见interval_index。验证取实际draw0，不取均值或按真实残差选优，验证候选不collect回训练。324个预期间隔、excluded及失败均保留；30mV/10%仅对应区间开发评价，不作MSCC前置。
- Joule老化/RPT严格区分MSCC，名义协议不冒充实测波形；M/D/H与S13顺序见[配置规范](configs/AGENTS.md#joule老化与rpt语义)。整场RPT完成才续M，单批/放电完成不升级资格。
- Stage A（7D区间辨识与Joule实测验证，关联#5/#15/#31）按各电芯实际历史名义6步两段CCCV M/D/H执行（RPT及截止见[配置规范](configs/AGENTS.md#joule老化与rpt语义)），固定分母324，缺失/失败均保留。历史MSCC 7D与诊断结果作为具名MSCC协议下的工程和诊断证据（#30）保留，不作CCCV实测验收。
- 保持区间IDAKLU/分量容差/物质体积孔隙率及项目内corrected_spatial_averages；不改安装的PyBaMM或借重构改模型。Li2025 DOI `10.1038/s41467-025-57968-3`。

### Stage A CCCV 闭环

1. **M1 起点锚定**。用同芯起点 RPT 的实测 `0.1C Q–V` 经 11D 辨识模型取得参数，按端点映射合同热加载。用辨识结果独立重跑同口径 `0.1C` 放电，核对模拟与实测起点容量。容量通过后，从该热加载状态完成 RPT 剩余步骤并续接区间。
2. **M2 退化前推**。从 M1 验收的起点加载面向两段 CCCV 的 7D 辨识模型输出，启用退化动力学，按该芯名义 M/D/H 前推至下一 RPT。用同一测量协议在隔离分叉上记录第 0 至 100 圈的容量，要求每一对相邻读数 `Q[k+1] < Q[k]`，保留原始读数与失败。
3. **M3 终点验证**。完成该区间的终点名义 RPT，将模拟 `0.1C` 放电容量与同芯同 RPT 实测容量比较。预测时仅使用起点及此前可获得的观测，留出区间的终点观测用于评分。

起点和终点沿用 `<5 mAh` 容量口径，并报告逐区间误差和联合达标数。同一条运行链上的 M1、M2、M3 均通过，方可计入对应范围的完整引擎验收。P1 的 `RPT100` 容量锚定、原生续接和 7D 搜索属于开发可行性证据。

## 5. MSCC与状态合同

### 5.1 MSCC基础引擎合同

- SOC零点为实际0.1C放电至2.5V/CV 0.175A终态，净电量除3.5Ah；再0.5C充到10%。不用退化容量归一化，不将11D放电初态标100%；准备/返回耗时与退化另记，不额外静置。
- 仅MSCC引擎使用动作4D=`[C1,C2,C3,C4]`，SOC为10→20→40→60→80%，范围`[.5,.5,.5,.5]`至`[2,2,1.5,1]`。到80%或提前到4.2V即转4.2V CV至0.175A；无90% SOC截止，提前转CV不算不可行。随后1C回10%；未到命名事件、时长上限/求解错误不算完成。
- 单批反应锂账差额与全池锂量变化幅度只记录，非有限拒绝；逐圈反应锂账带符号和保留原amount tolerance。EC、储液混合、孔隙体积、非负状态和事件检查保留；累计仅记录，不新增拒绝阈值。
- 热续接保留原生场、边界/外账、机械LAM、pending handoff、SOC零点/电量基准和累计时间；参数更新不授权重写theta/eps或均匀化。分叉不回写，首次reset准备后缓存；seed不换物理隐态。环境只收引擎/工厂，五维真实观测非完整状态，缺值不填零；reward=0且禁用，25°C等温不作热安全结论。

### 5.2 端点映射与条件SBI

- 11D全部自由坐标进入请求。先accepted handoff，再按`eps_new=eps_native*eps_target/<eps_native>_V`缩放；以新eps及体积权重算均值，`c_new=c_native+cmax*theta_target-<c_native>_(eps_new,V)`，保留梯度，越界拒绝不clip。一次DAE一致化后用target identity handoff；raw/H基准/投影锂差额分账。
- 保留其他锂池物质量、7D、L_SEI,ref、几何/f；SEI厚度、孔隙和电解液可按本构一致变化，不挪其他池配平。`rho_SEI=R_f/5nm`，膜项`R_f*L_SEI/5nm`；死锂`gamma=gamma0*Lref/L_SEI`，续接不刷新Lref。`N_e=c_e V_e`，可访问域满液；局部润湿与面积比例不相乘。
- 共享条件为同相位完整微分物理场（按native scale/reference解码）、7D/参考量、边界/外账；代数场重算，cell/RPT仅分组来源，24D摘要不替代完整场。缩放仅训练cell等权fit后冻结，不用val/test/query拟合或clip；训练常量在新context改变须报告unsupported。分组/次数见[共享配置](configs/joule_mj1_endpoint_sbi_shared.json)，独立test不复用选模坐标/上下文；旧forward不冒充修复后证据。

### 5.3 后续学习控制

Stage B–F中，按原文献两段CCCV模式设计的控制引擎与四段MSCC控制引擎优先级平级，共用25°C P2D原生状态、边界外账与守恒口径，各自独立定义动作空间和周期终态。CCCV的RL动作、奖励与代理维度待实现并有相应证据后再正式登记。其余后续学习合同按局部规范，不阻塞基础引擎。现有P2D9D、belief10D+std9D、privileged6D、代理21D及父轨迹70/15/15、rollout 1/10/100/250步、真实锚点更新belief和500圈非EOL均属于已登记的MSCC路线；比较0.5C、1C、无约束SAC及三安全SAC，默认P2D Pareto膝点。

## 6. 文件与文档

- 唯一入口、lower_snake_case、Joule用joule_mj1前缀；禁止时间戳run目录及new/final/tmp副本，时间只记metadata；官方raw/既有稳定路径保留。
- src放实现、scripts薄CLI、tests正式测试；探针隔离template，active不引用。docs仅文献，.superpowers为本机忽略区，对外合同不得只放这里。
- results按11D/7D/MSCC/legacy保留索引及证据，默认忽略；权重唯一放model/11D或model/7D。大数组/raw/日志/环境/scratch不入Git，禁整目录force-add。
- 每个活跃工作树按用途最多保留一套 11D 和一套 7D 模型，模型归属与恢复入口见 [model/README.md](model/README.md)。
- **每阶段收尾及切换任务时整理清理Achieve.md、Workthrough.md，禁止冗余叙述和流水账。** Workthrough只留当前目标、待办/决策/阻塞；Achieve只留有效成果、入口、验证范围/限制。合并重复结论，删除过时计划与逐轮过程；作业、事故、逐曲线细节用results索引链接，不复制，不另建历史副本。
- AGENTS放稳定要求，README放概览/用法；不复制全局规范、数值表和历史，不另造平行合同。

### 6.4 兼容与退役

清理先核归属/依赖，只删确认范围；保留正式测试及科学证据，不凭test/tmp命名删除。退役代码恢复前重新核验，不作默认入口；恢复方式在results索引，逐文件历史用Git。

## 7. 执行

- 独立 Git worktree 放在项目根的 `worktrees/` 下（中立位置，不隶属任何智能体；分支名不带工具前缀）。科学输出统一写入主工作树的 `results/`，运行时通过项目路径参数或 `BETABATTERY_RESULTS_DIR` 指向该目录。

- 团队角色、档位与交接规则见仓库根 TEAM.md（Lead A/B、日常执行三方轮换、交接简报、审查规则）；本文件不再指定模型分工。子代理需明确授权。科学选择须确认，常规实现不反复审批；不自动复用已消耗预算或重试/补抽固定尝试。
- pp、`PYTHONPATH=src:.`；CPUcompute仿真/GPUcompute训练，禁登录节点耗时计算及rtk proxy。集群预检沿用全局，mem省略或0。
- 计算/数据按RED→GREEN→REFACTOR、保留traceback。src用相对路径或BETABATTERY_DATA_DIR/BETABATTERY_RESULTS_DIR，CLI拒绝覆盖科学输出。

## 8. 按需读取

| 文档 | 用途 | 链接 |
| --- | --- | --- |
| 配置 | 数值权威入口、运行合同 | [configs/AGENTS.md](configs/AGENTS.md) |
| 数据 | 来源、摄取与语义 | [data/AGENTS.md](data/AGENTS.md)、[Joule](data/LG_MJ1/AGENTS.md)、[VITO](data/VITO_MJ1/AGENTS.md) |
| 数据/辨识/仿真 | 核心四域与配置边界 | [configs/AGENTS.md](configs/AGENTS.md)、[data/AGENTS.md](data/AGENTS.md) |
| 后续学习 | belief/代理/安全/RL/RUL | [twin](src/twin/AGENTS.md)、[代理](src/transition_model/AGENTS.md)、[control](src/control/AGENTS.md)、[RL](src/rl/AGENTS.md)、[RUL](src/rul_prediction/AGENTS.md) |
| 结果 | 科学运行与复现证据 | [results/README.md](results/README.md) |
