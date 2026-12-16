# BetaBattery 项目约束

继承全局 AGENTS，仅列项目差异；数值引用配置，模块细节按需读取局部 AGENTS，不重复参数表或历史。概览见 [README](README.md)，成果见 [Achieve](Achieve.md)，当前任务/阶段状态见 [Workthrough](Workthrough.md)。

## 1. 范围与工程适度性

- 主线为 25°C Joule MJ1 原生 11D+7D P2D。Stage A（Issue #31 已关单，验收见 [Stage A CCCV 闭环](#stage-a-cccv-闭环)）与 Issue #33 Path 1 科学边界（已合入 `feat/digital-twin`，保持 `release_ready=false`，并非全精度通过）成果冻结保留。当前阶段任务与活动 Issue 见 [Workthrough](Workthrough.md)；MSCC 独立工程保持既有冻结基线，见分支 `mscc-simulation`（主树无 `src/mscc_simulation`，复现按分支检出），暂不切向；旧控制研究在 Issue #30 及 Git 历史中复现。
- 数字孪生模块与 API 说明见 [README](README.md)：观测/信念/动作合同、原生反事实前推、动作支持域与轨迹评分、早期 RUL/控制、cell-8 RPT400 投影/等时 sham 对照、可选负极 overhang（默认 `None`）。边界：7D-E v7 仅 `log10(D_SEI)` 单轴有效，其余六轴冻结且 `second_mechanism_supported=false`；K20/50 与真实观测只绑定同芯/同轨迹/已执行窗口的因果观测；Conformal 与 Mahalanobis OOD 仅在 dev57 纯开发特征支持域内探索性诊断与 fail-closed 保护；早期寿命使用 `SOH@500` 与 85%/90% 删失感知里程碑，不外推伪 80% EOL 标签。
- 分开记录 DFN 前向与原生续接能力、完整引擎验收和后续推广。前向可行性按实跑范围交付。Stage A 的完整引擎验收由同一条区间运行的 M1、M2、M3 联合决定。
- 最小修复、复用入口，不增未来框架、冗余审计、SHA/job 强绑定或手动放行字段。硬阻断限于必需输入/语义不兼容或求解/结果失效；研究指标及非必要 metadata 仅评价/诊断。验证与改动相称，通过即收尾；适用旧证据直接引用，不自动全量重跑。常规实现自主推进，只有新增科学取舍或已确认范围/资源约束变化再询问；失败不造值、不改标成功。

## 2. 数据与证据

- 主数据 Mendeley `10.17632/p5vbbytz3x.1`，discharge 分卷 Zenodo `10.5281/zenodo.17844207`/官方 v1.0.4；raw 只读。Joule/VITO 不混源，已用于开发称 Joule-adapted，不称外部盲验证。
- 405 条 Q–V 为 81 颗 × RPT100–500，无 fresh 完整 Q–V。放电 Q–V 源缺实测 I、时间和 Step，不重造时钟、寿命波形、首行 OCV 或未知静置。`cleaned` 非标准 SBI 入口，按[数据规范](data/LG_MJ1/AGENTS.md)保留。Stage A 已消耗的 `test48` 永久封存，不再用于新模型开发或选择；预登记六芯 `9, 13, 69, 80, 77, 21` 仅在用户明确授权下访问。
- 编码 `(100,2) float32`：Q 从 0 到源末端均匀 100 点、线性插值 V，通道 `[Q_Ah/3.5,(V-2.5)/1.7]`，展平 200D；不按自身容量归一化、clip、裁尾或加实验噪声。缺 LLI/LAM 不补零/插值/借用，异常及 excluded 保留在预期分母。
- 整 cell 切分，区间用本 cell/RPT 起点；电流对外充电正，PyBaMM 显式转换。脉冲 R 保留倍率/SOC/静置/来源，不混同 Joule 2C/10s 与 VITO 1C/30s。
- 拟合不证明参数真值/可辨识性，无真值评价保留 `parameter_truth_available:false, verdict_emitted:false`；隐态/储液假设不冒充辨识结果。

## 3. 11D与固定模型

- 固定物理以 [spec](configs/cell_specs/lg_mj1_spec.py) 为准：注册材料为 NMC811 / Gr–SiOx，3.5Ah、298.15K、2.5–4.2V，使用本地 Si–graphite / NMC811 OCP；材料身份与当前求解采用的单相有效石墨力学迁移假设分开表述，不推称纯石墨或零 SiOx。不换 OCP/加偏置，固定几何不冻结活性分数。
- 顺序/坐标/范围见 [11D prior](configs/sbi_0p1c_prior.json)，不覆盖作者 box 基线。物理 prior 为 box 在几何/OCV 域的联合条件化；不 clip、不逐 theta 条件均匀，不按 solver 成功定义 prior。
- D_s 乘固定 sto 函数，D_e/sigma_e 为缩放，R_f 为 5nm 参考界面比膜电阻。快照为恒定 5nm SEI/均匀有效 theta，无 7D 老化；不用 initial_soc 覆盖或补造准备史。
- 沿用 [simulation](configs/sbi_0p1c_simulation.json)、[posterior](configs/sbi_0p1c_posterior.json)、[split](configs/internal/sbi_0p1c_real_split.json)：固定尝试、全部终结后合并成功项，保留失败/选择效应。TARP 为 UNSUPPORTED，训练 loss 不代验证。

## 4. 7D与Joule协议

- [7D prior](configs/joule_mj1_7d_prior.json)/[边际](configs/internal/joule_mj1_7d_prior_margins.json)：七个 log10 三角参数，Li2025 best-fit 为众数，不改轴/单位/分布。LAM 用 [s-1] 比例项，kcr 显式温度函数、25°C 冻结既定活化能；不借其他电芯默认物理量。
- 观测顺序 `[SOH,R,LLI,LAM_NE,LAM_PE]`，逐通道 mask；特征/行映射见 interval_index。验证取实际 draw0，不取均值或按真实残差选优，验证候选不 collect 回训练。324 个预期间隔、excluded 及失败均保留。
- Joule 老化和 RPT 使用名义协议；M/D/H 与 S13 顺序见[配置规范](configs/AGENTS.md#joule老化与rpt语义)。整场 RPT 完成才续 M，单批/放电完成不升级资格。
- Stage A（7D 区间辨识与 Joule 实测验证，关联 #5/#15/#31）按各电芯实际历史名义 6 步两段 CCCV M/D/H 执行（RPT 及截止见[配置规范](configs/AGENTS.md#joule老化与rpt语义)），固定分母 324，缺失/失败均保留。
- 保持区间 IDAKLU/分量容差/物质体积孔隙率及项目内 corrected_spatial_averages；不改安装的 PyBaMM 或借重构改模型。Li2025 DOI `10.1038/s41467-025-57968-3`。

### Stage A CCCV 闭环

1. **M1 起点容量误差 <5 mAh**。用同芯起点 RPT 的实测 `0.1C Q–V` 辨识 11D 并热加载。独立回放 `0.1C` 放电，要求映射后的模拟容量与该 RPT **实测容量**之差的绝对值小于 5 mAh。通过后完成起点 RPT 剩余步骤。
2. **M2 容量逐圈严格下降**。从通过 M1 的状态加载 CCCV 专用 7D 辨识结果，按该芯名义 M/D/H 前推 100 圈。用同一测量协议在隔离分叉上记录第 0 至 100 圈容量，要求每一对相邻读数 `Q[k+1] < Q[k]`。
3. **M3 终点容量误差 <5 mAh**。完成终点名义 RPT，要求模拟 `0.1C` 放电容量与同芯同 RPT 实测容量之差的绝对值小于 5 mAh。留出区间的终点观测仅用于评分。

同一相邻 RPT 区间、同一运行链三项均通过才记为联合达标。报告逐区间误差、原始容量读数、失败与联合达标数。映射前的原生仿真容量、Q–V 曲线形状和 1C 衰减形状用于诊断。P1 的 `RPT100` 容量锚定、原生续接和 7D 搜索属于开发可行性证据。

## 5. 原生续接与端点映射

- 引擎实现位于 `src/cccv_simulation/`，主入口为 [CCCV 区间 CLI](scripts/joule_mj1_cccv_interval.py)。续接保留原生场、储液边界外账、机械 LAM、handoff 和累计时间。旧 CCCV 检查点的模块名在反序列化时映射，续接资格按名义 CCCV 来源检查。
- 11D 全部自由坐标进入请求。先 accepted handoff，再按 `eps_new=eps_native*eps_target/<eps_native>_V` 缩放；以新 eps 及体积权重算均值，`c_new=c_native+cmax*theta_target-<c_native>_(eps_new,V)`，保留梯度，越界拒绝不 clip。一次 DAE 一致化后用 target identity handoff；raw/H 基准/投影锂差额分账。
- 保留其他锂池物质量、7D、L_SEI,ref、几何/f；SEI 厚度、孔隙和电解液可按本构一致变化，不挪其他池配平。`rho_SEI=R_f/5nm`，膜项 `R_f*L_SEI/5nm`；死锂 `gamma=gamma0*Lref/L_SEI`，续接不刷新 Lref。`N_e=c_e V_e`，可访问域满液；局部润湿与面积比例不相乘。
- 共享条件为同相位完整微分物理场（按 native scale/reference 解码）、7D/参考量、边界/外账；代数场重算，cell/RPT 仅分组来源，24D 摘要不替代完整场。缩放仅训练 cell 等权 fit 后冻结，不用 val/test/query 拟合或 clip；训练常量在新 context 改变须报告 unsupported。分组/次数见[共享配置](configs/joule_mj1_endpoint_sbi_shared.json)，独立 test 不复用选模坐标/上下文；旧 forward 不冒充修复后证据。

## 6. 文件、工作树与文档

- 唯一入口、lower_snake_case、Joule 用 joule_mj1 前缀；禁止时间戳 run 目录及 new/final/tmp 副本，时间只记 metadata；官方 raw/既有稳定路径保留。src 放实现、scripts 薄 CLI、tests 正式测试；探针隔离 template，active 不引用。docs仅文献，.superpowers为本机忽略区，对外合同不得只放这里。
- 新 CCCV 结果写入 `results/CCCV/`，既有证据保留原路径，默认忽略；权重唯一放 model/11D 或 model/7D；每个活跃工作树按用途最多保留一套 11D 和一套 7D 模型，归属见 [model/README.md](model/README.md)。大数组/raw/日志/环境/scratch 不入 Git，禁整目录 force-add。结果按科学问题/用途命名，不再新增顶层 wave/stage/round 目录；正式结论索引入 [results/README.md](results/README.md)，原始工件与测试/调试/失败档案（如 `failed_runs/`、`scratch/`）分层保留，运行标签只作内部命名。
- **每阶段收尾及切换任务时整理清理 Achieve.md、Workthrough.md，禁止冗余叙述和流水账。** Workthrough 只留当前目标、待办/决策/阻塞；Achieve 只留有效成果、入口、验证范围/限制。合并重复结论，删除过时计划与逐轮过程；作业、事故、逐曲线细节用 results 索引链接，不复制，不另建历史副本。
- 工作树继承仓库根 AGENTS/TEAM/README 与嵌套局部 AGENTS；任务约束写 Issue/七字段简报/Workthrough，不为每个临时工作树另建专属 AGENTS/README（长期独立子工程除外）。清理工作树/分支前核查 clean、未归档 results/model/slurm_logs、祖先/patch 等价与授权；先归档必要产物，清理后同步文档引用；保留未合并分支与指定保护工作树。
- AGENTS 放稳定要求，README 放概览/用法，workflow 可执行策略放 workflows/README；不复制全局规范、数值表和历史，不另造平行合同。

### 6.4 兼容与退役

清理先核归属/依赖，只删确认范围；保留正式测试及科学证据，不凭 test/tmp 命名删除。退役代码恢复前重新核验，不作默认入口；恢复方式在 results 索引，逐文件历史用 Git。

## 7. 执行

- 手工 worktree 使用项目根的 `worktrees/<任务名>/`。T3 委派使用工具管理的隔离检出。每个检出同一时间只有一个写者。科学输出统一写入主工作树的 `results/`，运行时通过项目路径参数或 `BETABATTERY_RESULTS_DIR` 指向该目录。[Worktree 规则](TEAM.md#5-worktree-与输出规则)
- 委派须获用户明确授权。阶段团队授权覆盖该阶段内符合条件的后续切片和复核，直到阶段收口、授权撤回或范围改变。仅批准方案或仅授权一批 Worker 时，按该授权的实际范围执行。越界前须获新授权。团队协作沿用 [团队宪章](TEAM.md) 与 `betabattery-team-v25` 的 single-leader-subagent / `leader-ledger` 模式。
- 科学选择须确认，常规实现按既有授权推进。固定尝试的预算按原授权执行，禁止自动复用已消耗预算或重试、补抽。
- `pp`、`PYTHONPATH=src:.`；CPUcompute 仿真/GPUcompute 训练，禁登录节点耗时计算及 rtk proxy。集群预检沿用全局，mem 省略或 0；单个仿真实际仅占 1 核，Slurm 按 `--cpus-per-task=1` 申请，多分配核数无益；作业使用 `CPUcompute` 单核单线程（`OMP_NUM_THREADS=OPENBLAS_NUM_THREADS=MKL_NUM_THREADS=1`）、`--no-requeue`、省略 `--mem`。
- 计算/数据按 RED→GREEN→REFACTOR、保留 traceback。src 用相对路径或 BETABATTERY_DATA_DIR/BETABATTERY_RESULTS_DIR，CLI 拒绝覆盖科学输出。

## 8. 按需读取

| 文档 | 用途 | 链接 |
| --- | --- | --- |
| 配置 | 数值权威入口、运行合同 | [configs/AGENTS.md](configs/AGENTS.md) |
| 数据 | 来源、摄取与语义 | [data/AGENTS.md](data/AGENTS.md)、[Joule](data/LG_MJ1/AGENTS.md)、[VITO](data/VITO_MJ1/AGENTS.md) |
| 结果 | 科学运行与复现证据 | [results/CCCV/README.md](results/CCCV/README.md) |
| 团队与工作流 | 席位/派工/复核/等待与 T3 部署 | [TEAM.md](TEAM.md)、[workflows/README.md](workflows/README.md) |
