# BetaBattery 项目约定（给协作者和 AI）

只写稳定要求。概览见 [README](README.md)，当前进展见 [Workthrough](Workthrough.md)，成果见 [Achieve](Achieve.md)，协作流程见 [TEAM](TEAM.md)。

## 1. 项目与主线

- 主线：25°C Joule LG MJ1 电芯的 11D + 7D P2D 模型与 CCCV 数字孪生，代码在 `src/cccv_simulation/` 与 `src/identification_7d/`。
- 已收尾并合入 `feat/digital-twin`：Stage A CCCV 引擎（Issue #31）、数字孪生 Path 1 边界（Issue #33）、单核优化与多进程基准（Issue #36）。当前推进 Issue #38（非等温/可逆容量机制）和 Issue #39（非均质老化机制）。
- 做法：最小改动、复用已有入口，不新增多余框架或检查字段；通过就收尾，旧证据直接引用，不自动全量重跑。常规实现自己做主，遇到新的科学取舍或作业额度/范围变化先问用户。失败如实记录，不造假值。

## 2. 数据与证据

- 主数据：Mendeley `10.17632/p5vbbytz3x.1`，discharge 分卷 Zenodo `10.5281/zenodo.17844207`（官方 v1.0.4）；raw 不可修改。Joule/VITO 不混用，VITO 是开发适配，不称外部盲验证。
- 405 条 Q–V = 81 芯 × RPT100–500，没有新的完整 Q–V。放电 Q–V 缺实测 I、时间和 Step，不补造时钟、寿命波形、首行 OCV 或未知静置。`cleaned` 不是标准 SBI 入口（见 [data/LG_MJ1/AGENTS.md](data/LG_MJ1/AGENTS.md)）。
- **test48 已在 Stage A 一次性用完并封存，不再用于新模型开发、特征或选模**；事先登记六芯 `9, 13, 69, 80, 77, 21` 只在用户明确同意时访问。
- 编码 `(100,2) float32`：Q 从 0 到源末端均匀 100 点、线性插值 V，通道 `[Q_Ah/3.5, (V-2.5)/1.7]`，展平 200D；不按自身容量归一化、不裁剪、不加噪声。缺 LLI/LAM 不补零或插值，异常和 excluded 保留在总数中。
- 整芯切分；区间用本芯/RPT 起点；电流对外充电为正，PyBaMM 内部显式转换；脉冲 R 保留倍率/SOC/静置/来源，不混同 Joule 2C/10s 与 VITO 1C/30s。
- 拟合不证明参数真值；没有真值评价时保留 `parameter_truth_available:false, verdict_emitted:false`。

## 3. 11D 与固定模型

- 固定物理以 [configs/cell_specs/lg_mj1_spec.py](configs/cell_specs/lg_mj1_spec.py) 为准：NMC811 / Gr–SiOx，3.5Ah，298.15K，2.5–4.2V，本地 Si–graphite / NMC811 OCP；材料身份与求解用的单相有效石墨力学迁移假设分开表述，不称纯石墨或零 SiOx。不换 OCP、不加偏置，固定几何不固定活性分数。
- 顺序/坐标/范围见 [configs/sbi_0p1c_prior.json](configs/sbi_0p1c_prior.json)，不覆盖作者 box 基线；prior 不 clip、不按求解成功定义。
- D_s 乘固定 sto 函数，D_e/sigma_e 为缩放，R_f 为 5nm 参考界面比膜电阻。快照为恒定 5nm SEI / 均匀有效 theta，无 7D 老化；不用 initial_soc 覆盖或补造准备史。
- 配置：[simulation](configs/sbi_0p1c_simulation.json)、[posterior](configs/sbi_0p1c_posterior.json)、[split](configs/internal/sbi_0p1c_real_split.json)；固定尝试、全部终结后合并成功项，保留失败和选择效应。TARP 为 UNSUPPORTED，训练 loss 不代验证。

## 4. 7D 与 Joule 协议

- [7D prior](configs/joule_mj1_7d_prior.json) / [边际](configs/internal/joule_mj1_7d_prior_margins.json)：七个 log10 三角参数，Li2025 best-fit 为众数，不改轴/单位/分布。LAM 用 [s-1] 比例项；kcr 显式温度函数，25°C 既定活化能固定不变。
- 观测顺序 `[SOH,R,LLI,LAM_NE,LAM_PE]`，逐通道 mask；验证取实际 draw0，不按真实残差选优；324 个区间保留 excluded 与失败。
- Joule 老化和 RPT 使用名义协议；M/D/H 与 S13 顺序见 [配置规范](configs/AGENTS.md#joule老化与rpt语义)。整场 RPT 完成才续 M。
- 7D 区间辨识与 Joule 实测验证按各芯实际历史名义 6 步两段 CCCV 执行，固定总数 324，缺失/失败均保留。
- 保持区间 IDAKLU、分量容差、孔隙率及项目内 corrected_spatial_averages；不改安装的 PyBaMM。Li2025 DOI `10.1038/s41467-025-57968-3`。

### Stage A CCCV 闭环

1. **M1 起点容量误差 <5 mAh**。用同芯起点 RPT 的实测 `0.1C Q–V` 辨识 11D 并热加载。独立回放 `0.1C` 放电，要求映射后的模拟容量与该 RPT **实测容量**之差的绝对值小于 5 mAh。通过后完成起点 RPT 剩余步骤。
2. **M2 容量逐圈严格下降**。从通过 M1 的状态加载 CCCV 专用 7D 辨识结果，按该芯名义 M/D/H 前推 100 圈。用同一测量协议在隔离分叉上记录第 0 至 100 圈容量，要求每一对相邻读数 `Q[k+1] < Q[k]`。
3. **M3 终点容量误差 <5 mAh**。完成终点名义 RPT，要求模拟 `0.1C` 放电容量与同芯同 RPT 实测容量之差的绝对值小于 5 mAh。留出区间的终点观测仅用于评分。

同一相邻 RPT 区间、同一运行链三项均通过才记为联合达标。报告逐区间误差、原始容量读数、失败与联合达标数。映射前的原生仿真容量、Q–V 曲线形状和 1C 衰减形状用于诊断。P1 的 `RPT100` 容量锚定、原生续接和 7D 搜索属于开发可行性证据。

## 5. 原生续接与端点映射

- 引擎实现在 `src/cccv_simulation/`，主入口是 [CCCV 区间 CLI](scripts/joule_mj1_cccv_interval.py)。续接保留原生场、储液边界外账、机械 LAM、handoff 和累计时间。旧 CCCV 检查点的模块名在反序列化时映射，续接资格按名义 CCCV 来源检查。
- 11D 全部自由坐标进入请求。先 accepted handoff，再按 `eps_new=eps_native*eps_target/<eps_native>_V` 缩放；以新 eps 及体积权重算均值，`c_new=c_native+cmax*theta_target-<c_native>_(eps_new,V)`，保留梯度，越界拒绝不 clip。一次 DAE 一致化后用 target identity handoff；raw/H 基准/投影锂差额分账。
- 保留其他锂池物质量、7D、L_SEI,ref、几何/f；SEI 厚度、孔隙和电解液可按本构一致变化，不挪其他池配平。`rho_SEI=R_f/5nm`，膜项 `R_f*L_SEI/5nm`；死锂 `gamma=gamma0*Lref/L_SEI`，续接不刷新 Lref。`N_e=c_e V_e`，可访问域满液；局部润湿与面积比例不相乘。
- 共享条件为同相位完整微分物理场（按 native scale/reference 解码）、7D/参考量、边界/外账；代数场重算，cell/RPT 仅分组来源，24D 摘要不替代完整场。缩放仅训练 cell 等权 fit 后固定，不用 val/test/query 拟合或 clip；训练常量在新 context 改变须报告 unsupported。分组/次数见[共享配置](configs/joule_mj1_endpoint_sbi_shared.json)，独立 test 不复用选模坐标/上下文；旧 forward 不冒充修复后证据。

## 6. 文件、分支与文档

- 一个任务 = 一个 issue = 一个分支 = 一个工作树（`feat/issue-<N>`）；T3 工作树在 `~/.t3/worktrees/BetaBattery/`（项目 `worktrees` 为指向它的软链接）；主检出保持 `feat/digital-twin`，同一分支不能并行检出，多个 issue 用各自工作树并行，完成后一次一个合入 `feat/digital-twin` 并删分支与工作树。分支名由 T3 自动生成时在会话第一步改为 `feat/issue-<N>`。工作树根目录的 `TASK.md`、`开发分支.md` 是本机记录（`.git/info/exclude` 忽略，不提交），流程与模板见 [TEAM.md](TEAM.md)。
- 命名用 lower_snake_case，Joule 用 joule_mj1_ 前缀；不要时间戳 run 目录或 new/final/tmp 副本，时间记在 metadata。src 放实现、scripts 放薄 CLI、tests 放正式测试；docs仅文献，.superpowers为本机忽略区。
- 开发阶段的科学输出写本工作树自己的 `results/`（不软链接到主树，不直接写主树 results；该目录被 git 忽略，不提交），合并时再把该 issue 的最终结果复制到主树 `results/` 并更新索引。结果命名按前缀：有 issue 用 `results/issue-<N>-<用途>/`，模型层用 `results/11d-*` / `results/7d-*` / `results/mscc-*`，全部小写短横线；不再新增顶层 wave/stage/round 目录。结果索引入 [results/README.md](results/README.md)，失败/调试放 `failed_runs/` 或 `scratch/`。`results/` 下只放仿真结果、代表性图与 REPORT/README，不放代码文件（脚本放 `scratch/`（已纳入 Git）或 `scripts/`）。大数组/raw/日志/环境/scratch 不进 Git，不要整目录 force-add。权重放 `model/11D` 或 `model/7D`；`model/11D/` 只放当前唯一一个 11D 参数辨识模型，开发版本必须过 M1 门槛后在工作树合入时覆盖它（见 [model/README.md](model/README.md)）。
- 阶段收尾时更新 Workthrough.md（只留当前目标、下一步、阻塞）和 Achieve.md（只留有效成果、入口、验证范围与限制）；过程细节放结果索引链接，不在文档里堆流水账。
- 清理分支/工作树前先确认工作树干净、未归档的 results/model/slurm_logs 已保存、分支已合并（`merge-base --is-ancestor` 或 `git cherry`），本机未提交的结果已复制到主树 `results/`；`--force`、`-D`、删远端分支需用户同意。大文件数据与 11D 权重不进工作树，需要时在工作树内建指向主树的仅用于读取的软链接，不复制。

## 7. 运行环境与 Slurm

- 环境：Conda `pp`，`PYTHONPATH=src:.`，`BETABATTERY_DATA_DIR` / `BETABATTERY_RESULTS_DIR` 指向数据与结果目录。
- 仿真在 CPUcompute 分区提交 Slurm：`--cpus-per-task=1`、单线程序列环境变量 `OMP_NUM_THREADS=OPENBLAS_NUM_THREADS=MKL_NUM_THREADS=1`、`--no-requeue`、省略 `--mem`；不在登录节点跑耗时计算。
- 改代码先写失败测试再改；src 用相对路径或环境变量，CLI 拒绝覆盖已有科学输出。

## 8. 按需读取

| 文档 | 用途 | 链接 |
| --- | --- | --- |
| 配置 | 数值入口 | [configs/AGENTS.md](configs/AGENTS.md) |
| 数据 | 来源与语义 | [data/AGENTS.md](data/AGENTS.md)、[Joule](data/LG_MJ1/AGENTS.md)、[VITO](data/VITO_MJ1/AGENTS.md) |
| 结果 | 结果索引 | [results/README.md](results/README.md)、[results/issue-index.md](results/issue-index.md) |
| 协作约定 | 任务流程、issue 评论写法 | [TEAM.md](TEAM.md) |